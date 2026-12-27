//! Profile complete next-token scores. The raw rankings stay in the private run folder.
use crate::{
    bench::cpu_ms,
    model::{Config, Decoder},
};
use anyhow::{ensure, Result};
use clap::Parser;
use serde_json::json;
use std::{path::PathBuf, time::Instant};
use tch::{Device, Kind, Tensor};

#[derive(Parser)]
pub struct Options {
    #[arg(long)]
    input: PathBuf,
    #[arg(long, default_value_t = 1)]
    batch: i64,
    #[arg(long, default_value_t = 0)]
    warmup_rows: i64,
}

pub fn run(args: Options, model: &Decoder, config: &Config, device: Device) -> Result<()> {
    let inputs = Tensor::read_safetensors(args.input)?;
    ensure!(
        inputs.len() == 1 && inputs[0].0 == "ids",
        "Expected the ids tensor only"
    );
    let ids = &inputs[0].1;
    let (n, width) = ids.size2()?;
    ensure!(
        n > 0
            && ids.kind() == Kind::Int64
            && width >= 2
            && width - 1 <= config.context
            && (1..=n).contains(&args.batch)
            && (0..=n).contains(&args.warmup_rows)
            && args.warmup_rows % args.batch == 0
            && ids.min().int64_value(&[]) >= 0
            && ids.max().int64_value(&[]) < config.vocab_size,
        "Check the row shape, token range, batch and warmup"
    );
    for (warmup, rows) in [(true, args.warmup_rows), (false, n)] {
        if rows == 0 {
            continue;
        }
        for part in ids.narrow(0, 0, rows).split(args.batch, 0) {
            let cpu = cpu_ms()?;
            let start = Instant::now();
            let batch = part.to_device(device);
            let targets = batch.narrow(1, 1, width - 1).reshape([-1, 1]);
            let logits = model
                .forward(&batch.narrow(1, 0, width - 1), false, false)
                .flatten(0, 1);
            let losses = -logits
                .log_softmax(-1, Kind::Float)
                .gather(1, &targets, false);
            let order = logits.topk(5, -1, true, true).1;
            // Time both blocking transfers, leaving conversion and JSON outside the clock.
            let values = losses.reshape([-1]).to_device(Device::Cpu);
            let ranks = order.reshape([-1]).to_device(Device::Cpu);
            let ms = start.elapsed().as_secs_f64() * 1000.;
            let process = cpu_ms()? - cpu;
            println!(
                "{}",
                json!({
                    "warmup":warmup,"rows":part.size()[0],"ms":ms,"cpu_ms":process,
                    "losses":Vec::<f32>::try_from(values)?,
                    "ranks":Vec::<i64>::try_from(ranks)?
                })
            );
        }
    }
    Ok(())
}
