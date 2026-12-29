//! Replay one table update with an externally supplied basis, then recompute the SVD.
#[path = "../src/optim/process_time.rs"]
mod bench;
#[path = "../src/optim/table_projection.rs"]
mod table_projection;
use anyhow::{ensure, Context, Result};
use clap::Parser;
use std::{collections::HashMap, path::PathBuf};
use table_projection::{ProjectedTable, INTERVAL, RANK};
use tch::Tensor;

#[derive(Parser)]
struct Args {
    #[arg(long)]
    input: PathBuf,
    #[arg(long)]
    output: PathBuf,
    #[arg(long)]
    lr: f64,
}
fn main() -> Result<()> {
    let args = Args::parse();
    ensure!(
        args.lr.is_finite() && args.lr > 0. && !args.output.exists(),
        "Choose a positive rate and a new output"
    );
    tch::set_num_threads(1);
    tch::no_grad(|| {
        let inputs: HashMap<_, _> = Tensor::read_safetensors(args.input)?.into_iter().collect();
        let param = inputs.get("weight").context("Need weight")?;
        let g = inputs.get("gradient").context("Need clipped gradient")?;
        let basis = inputs.get("basis").context("Need reference basis")?;
        let mut values = Vec::new();
        for (name, shared) in [("shared", Some(basis)), ("native", None)] {
            let mut p = param.copy();
            let mut state = ProjectedTable::new(&p, RANK, INTERVAL)?;
            state.step(
                &mut p,
                g,
                args.lr / (1. - 0.9),
                (1f64 - 0.999).sqrt(),
                shared,
            )?;
            let (first, second, projector) = state.sizes();
            let m = state.metrics;
            println!(
                "{}",
                serde_json::json!({"mode":name,"refresh":m.refresh,
              "first_bytes":first,"table_second_bytes":second,"basis_bytes":projector,
              "decomposition_ms":m.decomposition_ms,"decomposition_cpu_ms":m.decomposition_cpu_ms,
              "captured":m.captured})
            );
            values.push((name, p));
        }
        Tensor::write_safetensors(&values, args.output)?;
        Ok(())
    })
}
