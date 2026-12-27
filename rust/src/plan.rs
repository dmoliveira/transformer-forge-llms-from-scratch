//! Preselected token windows shared by both trainers.
use crate::model::Config;
use anyhow::{ensure, Context, Result};
use std::{collections::HashMap, path::Path};
use tch::{Kind, Tensor};

pub fn load(
    path: &Path,
    config: &Config,
    steps: Option<usize>,
    eval: usize,
) -> Result<(Tensor, Tensor)> {
    let steps = steps.context("Provide --steps for a fixed batch plan")?;
    ensure!(steps > 0 && eval > 0, "Invalid batch plan length");
    let mut data: HashMap<_, _> = Tensor::read_safetensors(path)?.into_iter().collect();
    ensure!(
        data.len() == 2,
        "A batch plan requires only train and validation tensors"
    );
    let mut get = |key: &str, dims: &[i64]| -> Result<Tensor> {
        let x = data.remove(key).context("Missing batch plan tensor")?;
        ensure!(
            x.kind() == Kind::Int64
                && x.size() == dims
                && x.min().int64_value(&[]) >= 0
                && x.max().int64_value(&[]) < config.vocab_size,
            "Invalid batch plan for {key}"
        );
        Ok(x)
    };
    let train = get(
        "train",
        &[steps as i64, config.batch_size as i64, config.context + 1],
    )?;
    let validation = get("validation", &[eval as i64, config.context + 1])?;
    Ok((train, validation))
}
