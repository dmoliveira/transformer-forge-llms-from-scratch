//! Tied two-row readout for fixed-choice tasks. This is not a next-token probability.
use crate::{
    aligned_adam::AlignedAdam,
    model::{Config, Decoder},
    rate,
};
use anyhow::{ensure, Result};
use clap::Parser;
use serde_json::json;
use std::{path::PathBuf, time::Instant};
use tch::{nn, nn::OptimizerConfig, Device, Kind, Tensor};

#[derive(Clone, Copy, clap::ValueEnum)]
enum SingleTask {
    Ordering,
    Boolean,
    Addition,
    Ruletaker,
}

#[derive(Parser)]
pub struct Options {
    #[arg(long)]
    data: PathBuf,
    #[arg(long)]
    output: Option<PathBuf>,
    #[arg(long, default_value_t = 32)]
    batch: i64,
    #[arg(long, default_value_t = 150)]
    eval_every: usize,
    #[arg(long, default_value_t = 0)]
    steps: usize,
    #[arg(long)]
    alias: bool,
    /// Select just one training and evaluation task.
    #[arg(long, conflicts_with = "alias")]
    task: Option<SingleTask>,
    #[arg(long)]
    shortlist: bool,
    /// Apply the same FP32 Adam operations in the same order in both runtimes.
    #[arg(long)]
    aligned_adam: bool,
    /// Record process CPU time as well as wall time for each optimizer update.
    #[arg(long)]
    cpu_clock: bool,
    /// Update a remapped tied token table during shortlist training.
    #[arg(long)]
    pub active_rows: Option<i64>,
}

struct Task {
    name: &'static str,
    x: Tensor,
    y: Tensor,
    answers: Tensor,
}

impl Options {
    pub fn configure(&self, config: &mut Config) -> Result<()> {
        if let Some(n) = self.active_rows {
            ensure!(
                self.steps > 0 && self.shortlist && (2..=config.vocab_size).contains(&n),
                "Active rows require training, a shortlist and a valid vocabulary size"
            );
            config.vocab_size = n;
        }
        Ok(())
    }

    fn load(&self, split: &str, config: &Config) -> Result<Vec<Task>> {
        let mut tasks = Vec::new();
        let names: &[&'static str] = match self.task {
            Some(SingleTask::Ordering) => &["ordering"],
            Some(SingleTask::Boolean) => &["boolean"],
            Some(SingleTask::Addition) => &["addition"],
            Some(SingleTask::Ruletaker) => &["ruletaker"],
            None => &["ordering", "boolean", "addition", "reversed"],
        };
        for &name in names {
            if name == "reversed" && split != "test" {
                continue;
            }
            let key = match (self.alias, name) {
                (true, "ordering") => "aliased",
                (true, "reversed") => "aliased_reversed",
                _ => name,
            };
            let tensors =
                Tensor::read_safetensors(self.data.join(format!("{key}-{split}.safetensors")))?;
            ensure!(tensors.len() == 1 && tensors[0].0 == "ids", "Expected ids");
            let ids = &tensors[0].1;
            let (n, w) = ids.size2()?;
            ensure!(
                n >= 2
                    && w > 3
                    && w <= config.context + 3
                    && ids.kind() == Kind::Int64
                    && ids.min().int64_value(&[]) >= 0
                    && ids.max().int64_value(&[]) < config.vocab_size,
                "Invalid data"
            );
            let options = ids.narrow(1, w - 3, 2);
            let answers = options.get(0);
            let labels = ids.select(1, w - 1);
            ensure!(
                options.eq_tensor(&answers).all().int64_value(&[]) == 1
                    && answers.int64_value(&[0]) != answers.int64_value(&[1])
                    && labels.max().int64_value(&[]) <= 1,
                "Bad options or labels"
            );
            tasks.push(Task {
                name,
                x: ids.narrow(1, 0, w - 3),
                y: 1 - labels,
                answers,
            });
        }
        Ok(tasks)
    }

    fn scores(&self, model: &Decoder, x: &Tensor, answers: &Tensor, train: bool) -> Tensor {
        let scores = model
            .project(x, train, true, self.shortlist.then_some(answers))
            .squeeze_dim(1);
        if self.shortlist {
            scores
        } else {
            scores.index_select(1, answers)
        }
    }

    fn evaluate(&self, model: &Decoder, config: &Config) -> Result<()> {
        for Task {
            name,
            x,
            y,
            answers,
        } in self.load("test", config)?
        {
            for _ in 0..3 {
                let _ = self.scores(
                    model,
                    &x.narrow(0, 0, self.batch.min(x.size()[0])),
                    &answers,
                    false,
                );
            }
            for (i, inputs) in x.split(self.batch, 0).iter().enumerate() {
                let index = i as i64 * self.batch;
                let start = Instant::now();
                let cpu_start = self.cpu_clock.then(crate::bench::cpu_ms).transpose()?;
                let scores = self.scores(model, inputs, &answers, false);
                let ms = start.elapsed().as_secs_f64() * 1000.;
                let cpu = cpu_start
                    .map(|begin| crate::bench::cpu_ms().map(|end| end - begin))
                    .transpose()?;
                let margins = Vec::<f32>::try_from(scores.select(1, 0) - scores.select(1, 1))?;
                let loss = scores
                    .cross_entropy_for_logits(&y.narrow(0, index, inputs.size()[0]))
                    .double_value(&[]);
                let mut row =
                    json!({"task":name,"index":index,"ms":ms,"margins":margins,"loss":loss});
                if let Some(elapsed) = cpu {
                    row["cpu_ms"] = json!(elapsed);
                }
                println!("{}", row);
            }
        }
        Ok(())
    }
}

pub fn run(args: Options, model: &Decoder, store: &nn::VarStore, config: &Config) -> Result<()> {
    ensure!(
        args.batch > 0 && args.eval_every > 0 && (args.steps > 0) == args.output.is_some(),
        "Check batch, intervals and output"
    );
    let Some(ref output) = args.output else {
        return tch::no_grad(|| args.evaluate(model, config));
    };
    ensure!(
        !output.exists() && output.extension().and_then(|v| v.to_str()) == Some("safetensors"),
        "Use a new safetensors path"
    );
    let tasks = args.load("train", config)?;
    let validation = args.load("validation", config)?;
    let _ = store.variables()["tokens.weight"].set_requires_grad(args.active_rows.is_some());
    let mut optimizer = nn::Adam::default().build(store, config.peak_lr)?;
    let mut aligned = args
        .aligned_adam
        .then(|| AlignedAdam::new(store))
        .transpose()?;
    for step in 0..=args.steps {
        if step > 0 {
            let Task {
                name,
                x,
                y,
                answers,
            } = &tasks[(step - 1) % tasks.len()];
            let start = Instant::now();
            let cpu_start = args.cpu_clock.then(crate::bench::cpu_ms).transpose()?;
            let lr = rate(config, step, args.steps);
            if let Some(ref mut adam) = aligned {
                adam.zero_grad();
            } else {
                optimizer.set_lr(lr);
                optimizer.zero_grad();
            }
            let indices = Tensor::randint(x.size()[0], [args.batch], (Kind::Int64, Device::Cpu));
            let scores = args.scores(model, &x.index_select(0, &indices), answers, true);
            let loss = scores.cross_entropy_for_logits(&y.index_select(0, &indices));
            loss.backward();
            if let Some(ref mut adam) = aligned {
                adam.step(lr)?;
            } else {
                optimizer.clip_grad_norm(1.);
                optimizer.step();
            }
            let cpu = cpu_start
                .map(|begin| crate::bench::cpu_ms().map(|end| end - begin))
                .transpose()?;
            let ms = start.elapsed().as_secs_f64() * 1000.;
            let value = loss.double_value(&[]);
            ensure!(value.is_finite(), "Invalid loss");
            let mut row = json!({"step":step,"task":name,"train_ms":ms,"train_loss":value,"lr":lr});
            if let Some(ms) = cpu {
                row["cpu_ms"] = json!(ms);
            }
            println!("{}", row);
        }
        if step % args.eval_every == 0 || step == args.steps {
            tch::no_grad(|| {
                for Task {
                    name,
                    x,
                    y,
                    answers,
                } in &validation
                {
                    let start = Instant::now();
                    let parts = x
                        .split(args.batch, 0)
                        .iter()
                        .map(|b| args.scores(model, b, answers, false))
                        .collect::<Vec<_>>();
                    let scores = Tensor::cat(&parts, 0);
                    let loss = scores.cross_entropy_for_logits(y).double_value(&[]);
                    let ms = start.elapsed().as_secs_f64() * 1000.;
                    let correct = scores
                        .argmax(1, false)
                        .eq_tensor(y)
                        .sum(Kind::Int64)
                        .int64_value(&[]);
                    println!(
                        "{}",
                        json!({"step":step,"task":name,"validation_ms":ms,"val_loss":loss,"correct":correct,"n":y.size()[0]})
                    );
                }
            });
        }
    }
    store.save(output)?;
    Ok(())
}
