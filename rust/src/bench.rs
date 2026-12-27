use crate::model::{Config, Decoder};
use anyhow::{ensure, Result};
use clap::Parser;
use serde_json::json;
use std::{path::PathBuf, time::Instant};
use tch::{Kind, Tensor};

#[derive(Parser)]
pub struct Options {
    #[arg(long)]
    ordering: bool,
    #[arg(long)]
    input: PathBuf,
    #[arg(long)]
    generate: Option<usize>,
    #[arg(long, default_value_t = 4)]
    batch: i64,
    #[arg(long)]
    greedy: bool,
    #[arg(long)]
    kv_cache: bool,
    /// Measure process CPU time around a complete greedy batch.
    #[arg(long, requires = "greedy")]
    cpu_clock: bool,
}

#[cfg(any(target_os = "linux", target_vendor = "apple"))]
pub(crate) fn cpu_ms() -> Result<f64> {
    use rustix::time::{clock_gettime, ClockId};
    let value = clock_gettime(ClockId::ProcessCPUTime);
    Ok(value.tv_sec as f64 * 1000. + value.tv_nsec as f64 * 1e-6)
}

#[cfg(not(any(target_os = "linux", target_vendor = "apple")))]
pub(crate) fn cpu_ms() -> Result<f64> {
    anyhow::bail!("This benchmark supports process CPU clocks on Linux and Apple platforms")
}

pub fn run(args: Options, model: &Decoder, config: &Config) -> Result<()> {
    let inputs = Tensor::read_safetensors(args.input)?;
    ensure!(inputs.len() == 1 && inputs[0].0 == "ids", "Expected ids");
    let ids = &inputs[0].1;
    let (rows, width) = ids.size2()?;
    ensure!(
        rows > 0 && width > 0 && args.batch > 0 && ids.kind() == Kind::Int64,
        "Bad inputs"
    );
    ensure!(
        ids.min().int64_value(&[]) >= 0 && ids.max().int64_value(&[]) < config.vocab_size,
        "Invalid ID"
    );
    ensure!(
        !args.kv_cache || args.greedy,
        "Use --kv-cache with --greedy"
    );
    if args.greedy {
        let count = args.generate.unwrap_or(0);
        ensure!(
            count > 0 && !args.ordering && width <= config.context && rows % args.batch == 0,
            "Invalid greedy batch"
        );
        for i in -3..rows / args.batch {
            let index = i.max(0) * args.batch;
            let mut state = ids.narrow(0, index, args.batch);
            let cpu_start = args.cpu_clock.then(cpu_ms).transpose()?;
            let start = Instant::now();
            let mut cache = args.kv_cache.then(Vec::new);
            let mut first_ms = 0.;
            for step in 0..count {
                let token = model.next_logits(&state, cache.as_mut()).argmax(1, true);
                state = Tensor::cat(&[state, token], 1);
                if step == 0 {
                    first_ms = start.elapsed().as_secs_f64() * 1000.;
                }
            }
            let ms = start.elapsed().as_secs_f64() * 1000.;
            let cpu_elapsed = match cpu_start {
                Some(start) => Some(cpu_ms()? - start),
                None => None,
            };
            if i >= 0 {
                let tokens = Vec::<Vec<i64>>::try_from(state.narrow(1, width, count as i64))?;
                let mut row = json!({"ms":ms,"first_ms":first_ms,"index":index,"tokens":tokens});
                if let Some(elapsed) = cpu_elapsed {
                    row["cpu_ms"] = json!(elapsed);
                }
                println!("{row}");
            }
        }
    } else if args.ordering {
        ensure!(
            width > 3 && width - 3 <= config.context,
            "Invalid ordering prompt"
        );
        for batch in ids.split(args.batch, 0) {
            let scores = model
                .forward(&batch.narrow(1, 0, width - 3), false, true)
                .squeeze_dim(1);
            let choices = scores.gather(1, &batch.narrow(1, width - 3, 2), false);
            let margins = choices.select(1, 0) - choices.select(1, 1);
            for row in 0..batch.size()[0] {
                println!(
                    "{}",
                    json!({"margin":margins.double_value(&[row]),"answer":batch.int64_value(&[row,width-1])})
                );
            }
        }
    } else if let Some(count) = args.generate {
        ensure!(
            count > 0 && width <= config.context,
            "Invalid generation settings"
        );
        for i in -3..rows {
            let prompt = ids.narrow(0, i.max(0), 1);
            let start = Instant::now();
            let output = model.sample(prompt, count, 0.8, 40);
            let ms = start.elapsed().as_secs_f64() * 1000.;
            if i >= 0 {
                let tokens =
                    Vec::<i64>::try_from(output.narrow(1, width, count as i64).view([-1]))?;
                println!("{}", json!({"ms": ms, "tokens": tokens}));
            }
        }
    } else {
        ensure!(
            width >= 2 && width - 1 <= config.context,
            "Expected one or more next-token targets within the model context"
        );
        for window in ids.split(args.batch, 0) {
            let x = window.narrow(1, 0, width - 1);
            let target = window.narrow(1, 1, width - 1).reshape([-1]);
            let start = Instant::now();
            let logits = model.forward(&x, false, false).flatten(0, 1);
            let loss = logits.cross_entropy_for_logits(&target).double_value(&[]);
            let ms = start.elapsed().as_secs_f64() * 1000.;
            let hits = logits
                .topk(5, -1, true, true)
                .1
                .eq_tensor(&target.unsqueeze(1));
            let top1 = hits.select(1, 0).sum(Kind::Int64).int64_value(&[]);
            let top5 = hits.sum(Kind::Int64).int64_value(&[]);
            println!(
                "{}",
                json!({"ms": ms, "loss": loss, "top1": top1, "top5": top5, "tokens": target.numel()})
            );
        }
    }
    Ok(())
}
