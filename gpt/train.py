"""Pretrain a GPT decoder on one or more prepared corpora."""

import argparse
import json
import math
import os
import time
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file
from torch.nn import functional as F

from .aligned_adam import AlignedAdam
from .data import Windows
from .model import Config, build_model
from .plan import load_plan


def rate(config, step, total):
    warmup = min(config.warmup, total // 2)
    if step <= warmup:
        return config.peak_lr * step / warmup
    fraction = (step - warmup - 1) / max(1, total - warmup)
    return config.peak_lr * (1 + math.cos(math.pi * fraction)) / 2


def loss_on_batch(model, batch, target_position=None, window_losses=None):
    """Optionally train only the next token after a fixed-length prompt."""
    if target_position is None:
        if window_losses is None:
            return model.loss(batch)
        # Share the log probabilities with the gradient computation.
        logp = model(batch[:, :-1]).flatten(0, 1).log_softmax(-1)
        targets = batch[:, 1:].reshape(-1)
        by_token = -logp.detach().gather(1, targets[:, None])
        window_losses.append(by_token.view(batch.size(0), -1).mean(1))
        return F.nll_loss(logp, targets)
    if not 1 <= target_position < batch.size(1):
        raise ValueError("The target position must follow a nonempty prompt")
    logits = model(batch[:, :target_position], last_only=True)[:, 0]
    return F.cross_entropy(logits, batch[:, target_position])


def train(args):
    config = Config.load(args.config)
    if args.target_position is not None and not 1 <= args.target_position <= config.context:
        raise ValueError("The target position must fit within the model context")
    torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads)
    device = torch.device(args.device)
    model = build_model(config).to(device)
    if args.weights:
        model.load_state_dict(load_file(args.weights))
    if args.metrics:
        torch.manual_seed(args.seed)
    micro = args.micro_batch or min(config.batch_size, 4)
    if micro < 1 or config.batch_size % micro:
        raise ValueError("Microbatch must divide the effective batch size")
    accumulation = config.batch_size // micro
    tokens = config.batch_size * config.context
    plan = None
    if args.batch_plan:
        plan, validation = load_plan(args.batch_plan, config, args.steps, args.eval_windows)
        total = args.steps
        held_out = validation.to(device)
    else:
        train_data = Windows(args.root, args.sources, "train", config.context)
        valid_data = Windows(args.root, args.sources, "validation", config.context)
        total = args.steps or math.ceil(train_data.size * config.epochs / tokens)
        held_out = valid_data.batch(args.eval_windows, device, fixed=True)
    aligned = args.optimizer != "adam"
    optimizer = (
        AlignedAdam(model, table_mode=args.optimizer)
        if aligned
        else torch.optim.Adam(model.parameters(), lr=config.peak_lr)
    )
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "config.json").write_text(args.config.read_text())
    (args.output / "run.json").write_text(json.dumps(vars(args), default=str, indent=2))
    measured_targets = config.batch_size if args.target_position is not None else tokens
    print(f"parameters={sum(p.numel() for p in model.parameters()):,} steps={total} "
          f"targets/update={measured_targets}", flush=True)
    start = time.perf_counter()
    trace = (args.output / "metrics.jsonl").open("w") if args.metrics else None
    by_window = aligned and args.metrics and args.target_position is None
    for step in range(total + 1):
        if step:
            tick = time.perf_counter()
            if aligned and trace:
                step_cpu = time.process_time()
            if args.step_seed is not None:
                torch.manual_seed(args.step_seed + step)
            model.train()
            lr = rate(config, step, total)
            if aligned:
                optimizer.zero_grad()
            else:
                optimizer.param_groups[0]["lr"] = lr
                optimizer.zero_grad(set_to_none=True)
            losses = []
            windows = [] if by_window else None
            for part in range(accumulation):
                batch = (train_data.batch(micro, device) if plan is None
                         else plan[step-1, part*micro:(part+1)*micro].to(device))
                loss = loss_on_batch(model, batch, args.target_position, windows)
                (loss / accumulation).backward()
                if trace:
                    losses.append(loss.detach())
            if aligned:
                if trace:
                    optim_tick = time.perf_counter()
                    optim_cpu = time.process_time()
                optimizer.step(lr)
                if trace:
                    cpu_ms = (time.process_time() - optim_cpu) * 1000
                    optim_ms = (time.perf_counter() - optim_tick) * 1000
            else:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
                optimizer.step()
            if trace:
                if device.type == "mps":
                    # Wait for all updates before stopping the clock on an asynchronous device.
                    torch.mps.synchronize()
                elapsed = (time.perf_counter() - tick) * 1000
                if aligned:
                    train_cpu_ms = (time.process_time() - step_cpu) * 1000
                record = dict(step=step, train_loss=torch.stack(losses).mean().item(),
                              lr=lr, train_ms=elapsed)
                if aligned:
                    size, table = optimizer.state_bytes()
                    record.update(optimizer_ms=optim_ms, optimizer_cpu_ms=cpu_ms,
                                  state_bytes=size, table_second_bytes=table,
                                  train_cpu_ms=train_cpu_ms, **optimizer.projection_metrics())
                if windows:
                    record["window_losses"] = torch.cat(windows).tolist()
                print(json.dumps(record), file=trace)
            if step == 1 and args.save_first:
                save_file(model.state_dict(), args.output / "first.safetensors")
        if step == total or step % args.eval_every == 0:
            tick = time.perf_counter()
            model.eval()
            windows = [] if by_window else None
            with torch.inference_mode():
                losses = [loss_on_batch(model, batch, args.target_position, windows) * batch.size(0) for batch in held_out.split(micro)]
                value = torch.stack(losses).sum().item() / len(held_out)
            if trace:
                record = dict(step=step, val_loss=value, validation_ms=(time.perf_counter()-tick)*1000)
                if windows:
                    record["window_losses"] = torch.cat(windows).tolist()
                print(json.dumps(record), file=trace, flush=True)
            elapsed = time.perf_counter() - start
            print(f"step={step} val_loss={value:.6f} ppl={math.exp(value):.2f} "
                  f"targets/s={step * measured_targets / elapsed:.0f}", flush=True)
        if step and (step == total or step % args.save_every == 0):
            path = args.output / "weights.safetensors"
            temporary = path.with_suffix(".tmp")
            save_file(model.state_dict(), temporary)
            temporary.replace(path)
    if trace:
        trace.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/gpt1-smoke.json"))
    parser.add_argument("--root", type=Path, default=Path(os.getenv("FORGE_DATA", "datasets")))
    parser.add_argument("--sources", nargs="+", default=["tinystories"])
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--weights", type=Path, help="initialize from a previous checkpoint")
    parser.add_argument("--device", choices=["cpu", "mps", "cuda"], default="cpu")
    parser.add_argument("--batch-plan", type=Path, help="Use fixed train and validation windows instead of sampling a corpus")
    parser.add_argument("--step-seed", type=int)
    parser.add_argument("--steps", type=int)
    parser.add_argument("--metrics", action="store_true", help="record CPU or synchronized MPS step timings and losses")
    parser.add_argument("--optimizer", choices=["adam", "dense", "factored", "projected"], default="adam",
                        help="Adam or an aligned CPU diagnostic with dense, factored or rank-eight projected token-table state")
    parser.add_argument("--save-first", action="store_true", help="Keep a separate checkpoint after the first update")
    parser.add_argument("--target-position", type=int, help="train only the token at this zero-based window position")
    parser.add_argument("--micro-batch", type=int)
    parser.add_argument("--eval-every", type=int, default=100)
    parser.add_argument("--eval-windows", type=int, default=32)
    parser.add_argument("--save-every", type=int, default=1000)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    for key in ("steps", "micro_batch", "eval_every", "eval_windows", "save_every", "threads"):
        value = getattr(args, key)
        if value is not None and value < 1:
            parser.error(f"--{key.replace('_', '-')} must be positive")
    if args.metrics and args.device not in ("cpu", "mps"):
        parser.error("Benchmark timings require CPU or MPS")
    train(args)


if __name__ == "__main__":
    main()
