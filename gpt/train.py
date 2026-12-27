"""Pretrain a GPT decoder on one or more prepared corpora."""

import argparse
import json
import math
import os
from pathlib import Path
import time

import torch
from safetensors.torch import load_file, save_file

from .data import Windows
from .model import Config, build_model


def rate(config, step, total):
    warmup = min(config.warmup, total // 2)
    if step <= warmup:
        return config.peak_lr * step / warmup
    fraction = (step - warmup - 1) / max(1, total - warmup)
    return config.peak_lr * (1 + math.cos(math.pi * fraction)) / 2


def train(args):
    config = Config.load(args.config)
    torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads)
    device = torch.device(args.device)
    model = build_model(config).to(device)
    if args.weights:
        model.load_state_dict(load_file(args.weights))
    train_data = Windows(args.root, args.sources, "train", config.context)
    valid_data = Windows(args.root, args.sources, "validation", config.context)
    micro = args.micro_batch or min(config.batch_size, 4)
    if micro < 1 or config.batch_size % micro:
        raise ValueError("Microbatch must divide the effective batch size")
    accumulation = config.batch_size // micro
    tokens = config.batch_size * config.context
    total = args.steps or math.ceil(train_data.size * config.epochs / tokens)
    held_out = valid_data.batch(args.eval_windows, device, fixed=True)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.peak_lr)
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "config.json").write_text(args.config.read_text())
    (args.output / "run.json").write_text(json.dumps(vars(args), default=str, indent=2))
    print(f"parameters={sum(p.numel() for p in model.parameters()):,} steps={total} "
          f"tokens/update={tokens}", flush=True)
    start = time.perf_counter()
    for step in range(total + 1):
        if step:
            model.train()
            optimizer.param_groups[0]["lr"] = rate(config, step, total)
            optimizer.zero_grad(set_to_none=True)
            for _ in range(accumulation):
                loss = model.loss(train_data.batch(micro, device))
                (loss / accumulation).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
        if step == total or step % args.eval_every == 0:
            model.eval()
            with torch.inference_mode():
                losses = [model.loss(batch) * batch.size(0) for batch in held_out.split(micro)]
                value = torch.stack(losses).sum().item() / len(held_out)
            elapsed = time.perf_counter() - start
            print(f"step={step} val_loss={value:.6f} ppl={math.exp(value):.2f} "
                  f"tokens/s={step * tokens / elapsed:.0f}", flush=True)
        if step and (step == total or step % args.save_every == 0):
            path = args.output / "weights.safetensors"
            temporary = path.with_suffix(".tmp")
            save_file(model.state_dict(), temporary)
            temporary.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/gpt1-smoke.json"))
    parser.add_argument("--root", type=Path, default=Path(os.getenv("FORGE_DATA", "datasets")))
    parser.add_argument("--sources", nargs="+", default=["tinystories"])
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--weights", type=Path, help="initialize from a previous checkpoint")
    parser.add_argument("--device", choices=["cpu", "mps", "cuda"], default="cpu")
    parser.add_argument("--steps", type=int)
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
    train(args)


if __name__ == "__main__":
    main()
