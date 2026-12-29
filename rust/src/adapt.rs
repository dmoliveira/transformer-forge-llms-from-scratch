//! Aligned CPU adaptation of the query and value slices. FP32 and scale one.
use crate::{
    aligned_adam::AlignedAdam,
    bench::cpu_ms,
    model::{Config, Decoder},
    rate,
};
use anyhow::{ensure, Context, Result};
use clap::{Args, ValueEnum};
use serde_json::json;
use std::{
    collections::HashMap,
    fs,
    path::{Path, PathBuf},
    time::Instant,
};
use tch::{nn, Device, Kind, Tensor};

const RANK: i64 = 4;
#[derive(Clone, Copy, PartialEq, ValueEnum)]
enum Arm {
    Body,
    Dense,
    Lora,
}

#[derive(Args)]
pub struct Options {
    #[arg(long)]
    input: PathBuf,
    #[arg(long)]
    initial: Option<PathBuf>,
    #[arg(long)]
    output: PathBuf,
    #[arg(long)]
    steps: usize,
    #[arg(long)]
    eval_every: usize,
    #[arg(long)]
    arm: Arm,
    #[arg(long)]
    preflight: bool,
}

enum Slice {
    Dense(Tensor),
    Low { a: Tensor, b: Tensor },
}
impl Slice {
    fn new(path: nn::Path, width: i64, low: bool) -> Self {
        if low {
            Self::Low {
                a: path.zeros("a", &[RANK, width]),
                b: path.zeros("b", &[width, RANK]),
            }
        } else {
            Self::Dense(path.zeros("delta", &[width, width]))
        }
    }
    fn project(&self, x: &Tensor) -> Tensor {
        match self {
            Self::Dense(d) => x.linear(d, None::<&Tensor>),
            Self::Low { a, b } => x.linear(a, None::<&Tensor>).linear(b, None::<&Tensor>),
        }
    }
    fn matrix(&self) -> Tensor {
        match self {
            Self::Dense(d) => d.shallow_clone(),
            Self::Low { a, b } => b.matmul(a),
        }
    }
}

pub(crate) struct Update {
    query: Slice,
    value: Slice,
}
impl Update {
    pub(crate) fn new(p: nn::Path, width: i64, low: bool) -> Self {
        Self {
            query: Slice::new(&p / "query", width, low),
            value: Slice::new(&p / "value", width, low),
        }
    }
    pub(crate) fn project(&self, x: &Tensor, packed: &Tensor) -> Tensor {
        let parts = packed.chunk(3, -1);
        let q = &parts[0] + self.query.project(x);
        let v = &parts[2] + self.value.project(x);
        Tensor::cat(&[&q, &parts[1], &v], -1)
    }
    pub(crate) fn merge(&self, weight: &mut Tensor) {
        let w = weight.size()[1];
        let _ = weight.narrow(0, 0, w).g_add_(&self.query.matrix());
        let _ = weight.narrow(0, 2 * w, w).g_add_(&self.value.matrix());
    }
}

fn read_plan(opts: &Options, cfg: &Config) -> Result<(Tensor, Tensor, Tensor)> {
    let mut items: HashMap<_, _> = Tensor::read_safetensors(&opts.input)?.into_iter().collect();
    let train = items.remove("train").context("Missing training rows")?;
    let valid = items
        .remove("validation")
        .context("Missing validation rows")?;
    let order = items.remove("order").context("Missing training order")?;
    ensure!(
        items.is_empty()
            && order.kind() == Kind::Int64
            && order.size() == [opts.steps as i64, cfg.batch_size as i64]
            && order.min().int64_value(&[]) >= 0
            && train.dim() == 2
            && train.size()[1] == 11
            && order.max().int64_value(&[]) < train.size()[0],
        "Invalid adaptation plan"
    );
    let classes = train.get(0).narrow(0, 8, 2);
    ensure!(
        classes.int64_value(&[0]) != classes.int64_value(&[1]),
        "Expected distinct classes"
    );
    for data in [&train, &valid] {
        ensure!(
            data.kind() == Kind::Int64
                && data.dim() == 2
                && data.size()[1] == 11
                && data.size()[0] > 0
                && data.size()[0] % 8 == 0
                && data.min().int64_value(&[]) >= 0
                && data.max().int64_value(&[]) < cfg.vocab_size
                && data.select(1, 10).max().int64_value(&[]) <= 1
                && data
                    .narrow(1, 8, 2)
                    .eq_tensor(&classes)
                    .all()
                    .int64_value(&[])
                    == 1,
            "Invalid adaptation rows"
        );
        let y = data.select(1, 10).view([-1, 2]);
        ensure!(
            (y.select(1, 0) + y.select(1, 1))
                .eq(1)
                .all()
                .int64_value(&[])
                == 1,
            "Unpaired labels"
        );
    }
    Ok((train, valid, order))
}

fn load_initial(store: &nn::VarStore, file: &Path) -> Result<()> {
    let tensors: HashMap<_, _> = Tensor::read_safetensors(file)?.into_iter().collect();
    let params = store.variables();
    ensure!(
        params.len() == tensors.len(),
        "Unexpected initialization keys"
    );
    tch::no_grad(|| {
        for (k, mut p) in params {
            let value = tensors.get(&k).context("Missing factor")?;
            ensure!(
                value.kind() == Kind::Float
                    && value.size() == p.size()
                    && value.isfinite().all().int64_value(&[]) == 1
                    && k.ends_with(".b") == (value.abs().max().double_value(&[]) == 0.),
                "Expected finite nonzero A and zero B"
            );
            p.copy_(value);
        }
        Ok(())
    })
}

fn parameters(store: &nn::VarStore) -> Vec<(String, Tensor)> {
    let mut pairs: Vec<_> = store
        .variables()
        .into_iter()
        .filter(|(_, p)| p.requires_grad())
        .collect();
    pairs.sort_by(|a, b| a.0.cmp(&b.0));
    pairs
}

fn predict(model: &Decoder, rows: &Tensor, train: bool) -> Tensor {
    let classes = rows.get(0).narrow(0, 8, 2);
    model
        .project(&rows.narrow(1, 0, 8), train, true, Some(&classes))
        .select(1, 0)
}

fn logits(model: &Decoder, rows: &Tensor) -> Tensor {
    tch::no_grad(|| {
        model
            .forward(&rows.narrow(1, 0, 8), false, true)
            .select(1, 0)
            .contiguous()
    })
}

fn validate(model: &Decoder, rows: &Tensor, batch: i64, step: usize) -> Result<()> {
    let _guard = tch::no_grad_guard();
    let wall = Instant::now();
    let cpu = cpu_ms()?;
    let predictions = rows
        .split(batch, 0)
        .iter()
        .map(|r| predict(model, r, false))
        .collect::<Vec<_>>();
    let logits = Tensor::cat(&predictions, 0);
    let y = rows.select(1, 10).neg() + 1;
    let loss = logits.cross_entropy_for_logits(&y).double_value(&[]);
    let ms = wall.elapsed().as_secs_f64() * 1000.;
    let cpu = cpu_ms()? - cpu;
    let hits = logits.argmax(-1, false).eq_tensor(&y);
    let groups = |n: i64| {
        hits.view([-1, n])
            .all_dim(1, false)
            .sum(Kind::Int64)
            .int64_value(&[])
    };
    let margins = Vec::<f32>::try_from(logits.select(1, 0) - logits.select(1, 1))?;
    println!(
        "{}",
        json!({"step":step,"val_loss":loss,"correct":groups(1),"pairs":groups(2),"groups":groups(8),"margins":margins,"ms":ms,"cpu_ms":cpu})
    );
    Ok(())
}

pub fn run(opts: Options, mut model: Decoder, mut base: nn::VarStore, cfg: &Config) -> Result<()> {
    ensure!(
        cfg.context >= 8
            && cfg.dropout == 0.
            && opts.steps >= 2
            && opts.eval_every > 0
            && tch::get_num_threads() == 1
            && (opts.arm == Arm::Lora) == opts.initial.is_some(),
        "Expected a valid plan, CPU thread and initial weights"
    );
    let (train, valid, order) = read_plan(&opts, cfg)?;
    let batch = cfg.batch_size as i64;
    let sample = valid.narrow(0, 0, batch.min(valid.size()[0]));
    let parent = logits(&model, &sample);
    let patch = nn::VarStore::new(Device::Cpu);
    let (target, arm) = if opts.arm == Arm::Body {
        for (k, v) in base.variables() {
            let _ = v.set_requires_grad(
                k != "tokens.weight" && (!cfg.rotary || k != "positions.weight"),
            );
        }
        (&base, "body")
    } else {
        base.freeze();
        let low = opts.arm == Arm::Lora;
        let updates = (0..cfg.layers)
            .map(|i| Update::new(patch.root() / "blocks" / i / "qv", cfg.width, low))
            .collect();
        model.attach_qv(updates)?;
        if let Some(ref path) = opts.initial {
            load_initial(&patch, path)?;
        }
        (&patch, if low { "lora" } else { "dense" })
    };
    ensure!(
        logits(&model, &sample).equal(&parent),
        "Initial logits changed"
    );
    let params = parameters(target);
    let n = params.iter().map(|(_, p)| p.numel()).sum::<usize>();
    println!(
        "{}",
        json!({"arm":arm,"active":n,"initial_values":parent.numel(),"initial_max":0.})
    );
    drop(parent);
    let mut optim = AlignedAdam::new(target)?;
    fs::create_dir(&opts.output)?;
    let last = if opts.preflight { 1 } else { opts.steps };
    for step in 0..=last {
        if step > 0 {
            let wall = Instant::now();
            let cpu = cpu_ms()?;
            let lr = rate(cfg, step, opts.steps);
            optim.zero_grad();
            let rows = train.index_select(0, &order.get(step as i64 - 1));
            let loss = predict(&model, &rows, true)
                .cross_entropy_for_logits(&(rows.select(1, 10).neg() + 1));
            loss.backward();
            optim.step(lr)?;
            let value = loss.double_value(&[]);
            let ms = wall.elapsed().as_secs_f64() * 1000.;
            let cpu = cpu_ms()? - cpu;
            let (state, _) = optim.state_bytes();
            ensure!(
                state == n * 8 && value.is_finite(),
                "Invalid Adam state or training loss"
            );
            println!(
                "{}",
                json!({"step":step,"train_loss":value,"lr":lr,"state_bytes":state,"ms":ms,"cpu_ms":cpu})
            );
            if step == 1 {
                Tensor::write_safetensors(&params, opts.output.join("first.safetensors"))?;
            }
        }
        if step % opts.eval_every == 0 || step == last {
            validate(&model, &valid, batch, step)?;
        }
    }
    Tensor::write_safetensors(&params, opts.output.join("patch.safetensors"))?;
    let original = logits(&model, &sample);
    if opts.arm != Arm::Body {
        model.merge_qv()?;
    }
    let plain = logits(&model, &sample);
    let delta = (&plain - &original).abs();
    let changed = |a: &Tensor, b: &Tensor| {
        a.argmax(1, false)
            .ne_tensor(&b.argmax(1, false))
            .sum(Kind::Int64)
            .int64_value(&[])
    };
    let labels = sample.get(0).narrow(0, 8, 2);
    for (name, v) in [("branch", &original), ("merged", &plain)] {
        Tensor::write_safetensors(
            &[("logits", v)],
            opts.output.join(format!("{name}.safetensors")),
        )?;
    }
    println!(
        "{}",
        json!({"merge_values":delta.numel(),"merge_max":delta.max().double_value(&[]),"merge_mean":delta.mean(Kind::Float).double_value(&[]),"merge_top1":changed(&plain,&original),"merge_yes_no":changed(&plain.index_select(1,&labels),&original.index_select(1,&labels))})
    );
    base.save(opts.output.join("weights.safetensors"))?;
    Ok(())
}
