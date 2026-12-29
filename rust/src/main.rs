mod adapt;
mod aligned_adam;
mod bench;
mod data;
mod decide;
mod fit_horizon;
mod horizon;
mod model;
mod plan;
mod score;
#[cfg(test)]
mod tests;

use anyhow::{ensure, Result};
use clap::{Parser, Subcommand, ValueEnum};
use data::Windows;
use model::{Config, Decoder};
use std::{
    fs,
    io::{BufWriter, Write},
    path::PathBuf,
    time::Instant,
};
use tch::{nn, nn::OptimizerConfig, Device, Tensor};

#[derive(Clone, ValueEnum)]
enum Backend {
    Cpu,
    Mps,
    Cuda,
}

#[derive(Parser)]
struct Args {
    #[arg(long, default_value = "configs/gpt1-smoke.json")]
    config: PathBuf,
    #[arg(long, value_enum, default_value = "cpu")]
    device: Backend,
    #[arg(long, default_value_t = 4)]
    threads: i32,
    #[arg(long, default_value_t = 42)]
    seed: i64,
    #[arg(long)]
    weights: Option<PathBuf>,
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    Train(Train),
    Bench(bench::Options),
    /// Measure full-vocabulary test batches and write private per-token results.
    Score(score::Options),
    /// Train or score binary decisions with a tied output table.
    Decide(decide::Options),
    /// Adapt on a saved, shared binary training plan.
    Adapt(adapt::Options),
    Horizon(fit_horizon::Options),
    /// Produce token IDs from a comma-separated prompt.
    Sample {
        /// Emit each generated ID on its own line as soon as it is sampled.
        #[arg(long)]
        stream: bool,
        /// Reuse cached keys and values until the context slides.
        #[arg(long)]
        kv_cache: bool,
        #[arg(long, value_delimiter = ',', required = true)]
        ids: Vec<i64>,
        #[arg(long, default_value_t = 48)]
        length: usize,
        #[arg(long, default_value_t = 0.8)]
        temperature: f64,
        #[arg(long, default_value_t = 40)]
        top_k: i64,
    },
    /// Export logits for a cross-backend check.
    Logits {
        #[arg(long, value_delimiter = ',', required = true)]
        ids: Vec<i64>,
        #[arg(long)]
        output: PathBuf,
    },
}

#[derive(Clone, Copy, ValueEnum)]
enum Optimizer {
    Adam,
    Dense,
    Factored,
    Projected,
}

enum Trainer {
    Adam(nn::Optimizer),
    Aligned(aligned_adam::AlignedAdam),
}

#[derive(Parser)]
struct Train {
    /// Adam or an aligned CPU diagnostic with dense, factored or rank-eight projected table state.
    #[arg(long, value_enum, default_value = "adam")]
    optimizer: Optimizer,
    /// Keep a separate checkpoint after the first update.
    #[arg(long)]
    save_first: bool,
    /// Use fixed train and validation windows instead of sampling a corpus.
    #[arg(long)]
    batch_plan: Option<PathBuf>,
    #[arg(long)]
    step_seed: Option<i64>,
    #[arg(long)]
    metrics: bool,
    /// Train only the token at this zero-based window position.
    #[arg(long)]
    target_position: Option<usize>,
    #[arg(long, default_value = "datasets")]
    root: PathBuf,
    #[arg(long, num_args = 1.., default_value = "tinystories")]
    sources: Vec<String>,
    #[arg(long)]
    output: PathBuf,
    #[arg(long)]
    steps: Option<usize>,
    #[arg(long)]
    micro_batch: Option<usize>,
    #[arg(long, default_value_t = 100)]
    eval_every: usize,
    #[arg(long, default_value_t = 32)]
    eval_windows: usize,
    #[arg(long, default_value_t = 1000)]
    save_every: usize,
}

fn rate(config: &Config, step: usize, total: usize) -> f64 {
    let warmup = config.warmup.min(total / 2);
    if step <= warmup {
        return config.peak_lr * step as f64 / warmup as f64;
    }
    let fraction = (step - warmup - 1) as f64 / (total - warmup) as f64;
    config.peak_lr * (1. + (std::f64::consts::PI * fraction).cos()) / 2.
}

fn loss_on_batch(
    model: &Decoder,
    window: &Tensor,
    train: bool,
    position: Option<usize>,
    rows: Option<&mut Vec<Tensor>>,
) -> Tensor {
    match position {
        None => {
            if let Some(values) = rows {
                let length = window.size()[1] - 1;
                let targets = window.narrow(1, 1, length).reshape([-1]);
                let logp = model
                    .forward(&window.narrow(1, 0, length), train, false)
                    .flatten(0, 1)
                    .log_softmax(-1, tch::Kind::Float);
                let losses = -logp.detach().gather(1, &targets.unsqueeze(1), false);
                values.push(losses.view([-1, length]).mean_dim(
                    [1i64].as_slice(),
                    false,
                    tch::Kind::Float,
                ));
                logp.nll_loss(&targets)
            } else {
                model.loss(window, train)
            }
        }
        Some(position) => model
            .forward(&window.narrow(1, 0, position as i64), train, true)
            .squeeze_dim(1)
            .cross_entropy_for_logits(&window.select(1, position as i64)),
    }
}

fn train(
    args: Train,
    model: &Decoder,
    store: &nn::VarStore,
    config: &Config,
    json: &str,
) -> Result<()> {
    let device = store.device();
    let context = config.context as usize;
    if let Some(position) = args.target_position {
        ensure!(
            position > 0 && position <= context,
            "Target position must fit the model context"
        );
    }
    let micro = args.micro_batch.unwrap_or(config.batch_size.min(4));
    ensure!(
        micro > 0 && config.batch_size.is_multiple_of(micro),
        "Microbatch must divide batch size"
    );
    ensure!(
        args.eval_every > 0 && args.eval_windows > 0 && args.save_every > 0,
        "Invalid intervals"
    );
    let accumulation = config.batch_size / micro;
    let tokens = config.batch_size * context;
    enum Input {
        Sample(Windows),
        Fixed(Tensor),
    }
    let (train, held_out, total) = if let Some(path) = &args.batch_plan {
        let (rows, valid) = plan::load(path, config, args.steps, args.eval_windows)?;
        let total = rows.size()[0] as usize;
        (Input::Fixed(rows), valid.to_device(device), total)
    } else {
        let train = Windows::open(&args.root, &args.sources, "train", context)?;
        let valid = Windows::open(&args.root, &args.sources, "validation", context)?;
        let total = args
            .steps
            .unwrap_or((train.size * config.epochs).div_ceil(tokens));
        (
            Input::Sample(train),
            valid.batch(args.eval_windows, device, true)?,
            total,
        )
    };
    ensure!(total > 0, "Steps must be positive");
    let mut optimizer = match args.optimizer {
        Optimizer::Adam => Trainer::Adam(nn::Adam::default().build(store, config.peak_lr)?),
        Optimizer::Projected => Trainer::Aligned(aligned_adam::AlignedAdam::projected(store)?),
        mode => Trainer::Aligned(aligned_adam::AlignedAdam::with_table(
            store,
            matches!(mode, Optimizer::Factored),
        )?),
    };
    if let Some(parent) = args.output.parent() {
        fs::create_dir_all(parent)?;
    }
    fs::create_dir(&args.output)?;
    fs::write(args.output.join("config.json"), json)?;
    let parameters: usize = store.trainable_variables().iter().map(Tensor::numel).sum();
    let measured_targets = if args.target_position.is_some() {
        config.batch_size
    } else {
        tokens
    };
    println!("parameters={parameters} steps={total} targets/update={measured_targets}");
    let mut trace = if args.metrics {
        Some(BufWriter::new(fs::File::create(
            args.output.join("metrics.jsonl"),
        )?))
    } else {
        None
    };
    let start = Instant::now();
    let by_window = args.metrics
        && args.target_position.is_none()
        && !matches!(args.optimizer, Optimizer::Adam);
    for step in 0..=total {
        if step > 0 {
            let tick = Instant::now();
            let step_cpu = if trace.is_some() && matches!(&optimizer, Trainer::Aligned(_)) {
                bench::cpu_ms()?
            } else {
                0.
            };
            if let Some(seed) = args.step_seed {
                tch::manual_seed(seed + step as i64);
            }
            let lr = rate(config, step, total);
            match &mut optimizer {
                Trainer::Adam(opt) => {
                    opt.set_lr(lr);
                    opt.zero_grad();
                }
                Trainer::Aligned(opt) => opt.zero_grad(),
            }
            let mut losses = Vec::new();
            let mut windows = by_window.then(Vec::new);
            for part in 0..accumulation {
                let window = match &train {
                    Input::Sample(data) => data.batch(micro, device, false)?,
                    Input::Fixed(data) => data
                        .get((step - 1) as i64)
                        .narrow(0, (part * micro) as i64, micro as i64)
                        .to_device(device),
                };
                let loss =
                    loss_on_batch(model, &window, true, args.target_position, windows.as_mut());
                (&loss / accumulation as f64).backward();
                if trace.is_some() {
                    losses.push(loss.detach());
                }
            }
            let update_clock = match &mut optimizer {
                Trainer::Adam(opt) => {
                    opt.clip_grad_norm(1.);
                    opt.step();
                    None
                }
                Trainer::Aligned(opt) if trace.is_some() => {
                    let begin = Instant::now();
                    let cpu = bench::cpu_ms()?;
                    opt.step(lr)?;
                    let cpu_ms = bench::cpu_ms()? - cpu;
                    Some((begin.elapsed().as_secs_f64() * 1000., cpu_ms))
                }
                Trainer::Aligned(opt) => {
                    opt.step(lr)?;
                    None
                }
            };
            if let Some(log) = &mut trace {
                if device == Device::Mps {
                    // Read a value after the update to synchronize the Metal command stream.
                    let value = store.trainable_variables()[0].view([-1]).double_value(&[0]);
                    ensure!(value.is_finite(), "Non-finite update");
                }
                let train_ms = tick.elapsed().as_secs_f64() * 1000.;
                let train_cpu_ms = if update_clock.is_some() {
                    bench::cpu_ms()? - step_cpu
                } else {
                    0.
                };
                let train_loss = Tensor::stack(&losses, 0)
                    .mean(tch::Kind::Float)
                    .double_value(&[]);
                let mut record = serde_json::json!({
                    "step": step, "lr": lr, "train_loss": train_loss, "train_ms": train_ms
                });
                if let (Trainer::Aligned(opt), Some((wall, cpu))) = (&optimizer, update_clock) {
                    let (total, table) = opt.state_bytes();
                    record["optimizer_ms"] = wall.into();
                    record["optimizer_cpu_ms"] = cpu.into();
                    record["state_bytes"] = total.into();
                    record["table_second_bytes"] = table.into();
                    record["train_cpu_ms"] = train_cpu_ms.into();
                    if let Some((first, basis, m)) = opt.projection_metrics() {
                        record["table_first_bytes"] = first.into();
                        record["basis_bytes"] = basis.into();
                        record["refresh"] = m.refresh.into();
                        record["decomposition_ms"] = m.decomposition_ms.into();
                        record["decomposition_cpu_ms"] = m.decomposition_cpu_ms.into();
                        record["captured"] = serde_json::json!(m.captured);
                    }
                }
                if let Some(rows) = windows {
                    let means = Vec::<f32>::try_from(Tensor::cat(&rows, 0))?;
                    record["window_losses"] = serde_json::json!(means);
                }
                writeln!(log, "{record}")?;
            }
            if step == 1 && args.save_first {
                store.save(args.output.join("first.safetensors"))?;
            }
        }
        if step == total || step % args.eval_every == 0 {
            let tick = Instant::now();
            let mut windows = by_window.then(Vec::new);
            let value = tch::no_grad(|| {
                held_out
                    .split(micro as i64, 0)
                    .iter()
                    .map(|batch| {
                        loss_on_batch(model, batch, false, args.target_position, windows.as_mut())
                            .double_value(&[])
                            * batch.size()[0] as f64
                    })
                    .sum::<f64>()
                    / args.eval_windows as f64
            });
            ensure!(value.is_finite(), "Non-finite validation loss");
            if let Some(log) = &mut trace {
                let validation_ms = tick.elapsed().as_secs_f64() * 1000.;
                let mut record =
                    serde_json::json!({"step":step,"val_loss":value,"validation_ms":validation_ms});
                if let Some(rows) = windows {
                    let means = Vec::<f32>::try_from(Tensor::cat(&rows, 0))?;
                    record["window_losses"] = serde_json::json!(means);
                }
                writeln!(log, "{record}")?;
                log.flush()?;
            }
            let speed = (step * measured_targets) as f64 / start.elapsed().as_secs_f64();
            println!(
                "step={step} val_loss={value:.6} ppl={:.2} targets/s={speed:.0}",
                value.exp()
            );
        }
        if step > 0 && (step == total || step % args.save_every == 0) {
            let temp = args.output.join("temporary.safetensors");
            store.save(&temp)?;
            fs::rename(temp, args.output.join("weights.safetensors"))?;
        }
    }
    Ok(())
}

fn main() -> Result<()> {
    let args = Args::parse();
    ensure!(args.threads > 0, "Threads must be positive");
    tch::set_num_threads(args.threads);
    tch::manual_seed(args.seed);
    let json = fs::read_to_string(args.config)?;
    let mut config: Config = serde_json::from_str(&json)?;
    config.validate()?;
    if let Command::Decide(options) = &args.command {
        options.configure(&mut config)?;
    }
    let device = match args.device {
        Backend::Cpu => Device::Cpu,
        Backend::Cuda if tch::Cuda::is_available() => Device::Cuda(0),
        Backend::Mps if tch::utils::has_mps() => Device::Mps,
        _ => anyhow::bail!("Requested device is unavailable"),
    };
    let mut store = nn::VarStore::new(device);
    let model = Decoder::new(store.root(), &config);
    if let Some(ref path) = args.weights {
        store.load(path)?;
    }
    let prompt = |ids: &[i64]| -> Result<Tensor> {
        ensure!(args.weights.is_some(), "Specify --weights for inference");
        ensure!(
            ids.iter().all(|id| (0..config.vocab_size).contains(id)),
            "Invalid token ID"
        );
        Ok(Tensor::from_slice(ids).unsqueeze(0).to_device(device))
    };
    match args.command {
        Command::Train(options) => {
            if options.metrics {
                ensure!(
                    matches!(device, Device::Cpu | Device::Mps),
                    "Benchmark timings require CPU or MPS"
                );
                tch::manual_seed(args.seed);
            }
            train(options, &model, &store, &config, &json)
        }
        Command::Horizon(options) => {
            ensure!(
                device == Device::Cpu && args.weights.is_some() && args.threads == 1,
                "Horizon requires weights and one CPU thread"
            );
            fit_horizon::run(options, &model, &store, &config)
        }
        Command::Adapt(options) => {
            ensure!(
                device == Device::Cpu && args.weights.is_some(),
                "Adapt needs CPU and weights"
            );
            adapt::run(options, model, store, &config)
        }
        Command::Decide(options) => {
            ensure!(
                device == Device::Cpu && args.weights.is_some(),
                "Decide needs CPU and weights"
            );
            tch::manual_seed(args.seed);
            decide::run(options, &model, &store, &config)
        }
        Command::Score(options) => {
            ensure!(
                matches!(device, Device::Cpu | Device::Mps) && args.weights.is_some(),
                "Score requires weights and CPU or MPS"
            );
            tch::no_grad(|| score::run(options, &model, &config, device))
        }
        Command::Bench(options) => {
            ensure!(
                device == Device::Cpu && args.weights.is_some(),
                "Bench requires CPU and weights"
            );
            tch::manual_seed(args.seed);
            tch::no_grad(|| bench::run(options, &model, &config))
        }
        Command::Sample {
            stream,
            kv_cache,
            ids,
            length,
            temperature,
            top_k,
        } => {
            ensure!(
                length > 0 && temperature > 0. && (1..=config.vocab_size).contains(&top_k),
                "Invalid sampling options"
            );
            let input = prompt(&ids)?;
            tch::manual_seed(args.seed);
            let mut cache = kv_cache.then(Vec::new);
            if stream {
                let mut output = std::io::stdout().lock();
                writeln!(output, "ready")?;
                output.flush()?;
                let mut state = input;
                for _ in 0..length {
                    state = tch::no_grad(|| {
                        model.sample_with_cache(state, 1, temperature, top_k, cache.as_mut())
                    });
                    writeln!(output, "{}", state.int64_value(&[0, state.size()[1] - 1]))?;
                    output.flush()?;
                }
                return Ok(());
            }
            let tokens = tch::no_grad(|| {
                model.sample_with_cache(input, length, temperature, top_k, cache.as_mut())
            });
            println!(
                "{}",
                serde_json::to_string(&Vec::<i64>::try_from(tokens.squeeze_dim(0))?)?
            );
            Ok(())
        }
        Command::Logits { ids, output } => {
            ensure!(
                ids.len() <= config.context as usize,
                "Input exceeds context"
            );
            let input = prompt(&ids)?;
            let logits = tch::no_grad(|| model.forward(&input, false, false));
            Tensor::write_safetensors(&[("logits", logits.to_device(Device::Cpu))], output)?;
            Ok(())
        }
    }
}
