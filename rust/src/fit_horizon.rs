//! Same inputs and clock boundaries as gpt/fit_horizon.py.
use crate::{
    bench::cpu_ms,
    horizon::{Horizon, Method},
    loss_on_batch,
    model::{Config, Decoder},
    plan,
};
use anyhow::{ensure, Result};
use clap::Args;
use serde_json::json;
use std::{path::PathBuf, time::Instant};
use tch::{nn, Kind, Tensor};

#[derive(Args)]
pub struct Options {
    #[arg(long)]
    input: PathBuf,
    #[arg(long)]
    output: PathBuf,
    #[arg(long)]
    method: Method,
    #[arg(long)]
    steps: usize,
    #[arg(long)]
    eval_windows: usize,
    #[arg(long)]
    restart: Option<PathBuf>,
    #[arg(long)]
    save_restart: bool,
    #[arg(long)]
    preflight: bool,
}

fn validation(
    model: &Decoder,
    opt: &mut Horizon<'_>,
    valid: &Tensor,
    batch: usize,
    step: usize,
) -> Result<()> {
    let start = Instant::now();
    let cpu = cpu_ms()?;
    let mut rows = Vec::new();
    let value = opt.evaluate(|| {
        let losses: Vec<_> = valid
            .split(batch as i64, 0)
            .into_iter()
            .map(|b| loss_on_batch(model, &b, false, None, Some(&mut rows)))
            .collect();
        Ok(Tensor::stack(&losses, 0)
            .mean(Kind::Float)
            .double_value(&[]))
    })?;
    let ms = start.elapsed().as_secs_f64() * 1e3;
    let cpu = cpu_ms()? - cpu;
    let windows = Vec::<f64>::try_from(Tensor::cat(&rows, 0).to_kind(Kind::Double))?;
    println!(
        "{}",
        json!({"step":step,"val_loss":value,"window_losses":windows,"ms":ms,"cpu_ms":cpu})
    );
    Ok(())
}
pub fn run(args: Options, model: &Decoder, store: &nn::VarStore, cfg: &Config) -> Result<()> {
    let n = args.steps;
    ensure!(
        n >= 6
            && n % 6 == 0
            && args.eval_windows >= cfg.batch_size
            && args.eval_windows % cfg.batch_size == 0
            && !args.output.exists()
            && (args.preflight as usize
                + args.restart.is_some() as usize
                + args.save_restart as usize)
                <= 1,
        "Invalid output or restart protocol"
    );
    let (data, valid) = plan::load(&args.input, cfg, Some(n), args.eval_windows)?;
    let mut opt = Horizon::new(store, cfg, args.method, n)?;
    let start = if let Some(path) = &args.restart {
        opt.restore(store, path, n / 2)?;
        n / 2
    } else {
        0
    };
    let stop = if args.preflight { 1 } else { n };
    std::fs::create_dir(&args.output)?;
    if !args.preflight && start == 0 {
        validation(model, &mut opt, &valid, cfg.batch_size, 0)?;
    }
    for i in start + 1..=stop {
        let wall = Instant::now();
        let cpu = cpu_ms()?;
        opt.zero_grad();
        let mut rows = Vec::new();
        let loss = loss_on_batch(
            model,
            &data.get((i - 1) as i64),
            true,
            None,
            Some(&mut rows),
        );
        loss.backward();
        let tick = Instant::now();
        let before = cpu_ms()?;
        let (lr, c, weight, bytes) = opt.update()?;
        let optimizer_ms = tick.elapsed().as_secs_f64() * 1e3;
        let optimizer_cpu = cpu_ms()? - before;
        let value = loss.double_value(&[]);
        let ms = wall.elapsed().as_secs_f64() * 1e3;
        let cpu = cpu_ms()? - cpu;
        let windows = Vec::<f64>::try_from(rows[0].to_kind(Kind::Double))?;
        println!(
            "{}",
            json!({"step":i,"train_loss":value,"window_losses":windows,"ms":ms,"cpu_ms":cpu,
            "optimizer_ms":optimizer_ms,"optimizer_cpu_ms":optimizer_cpu,"lr":lr,"average_fraction":c,
            "average_weight":weight,"state_bytes":bytes})
        );
        if args.save_restart && i == n / 2 {
            opt.save(store, &args.output.join("restart.safetensors"))?;
        }
        if args.save_restart || args.restart.is_some() {
            if i == n / 2 + 1 {
                opt.save(store, &args.output.join("next.safetensors"))?;
            }
            if i == n {
                opt.save(store, &args.output.join("last.safetensors"))?;
            }
        }
        if i % (n / 3) == 0 {
            validation(model, &mut opt, &valid, cfg.batch_size, i)?;
        }
    }
    opt.evaluate(|| {
        store.save(args.output.join("weights.safetensors"))?;
        Ok(())
    })
}
