"""Fit one measured schedule-free or cosine trajectory. No held-out test inputs."""

import argparse
import json
import time
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

from .horizon import ARMS, Horizon
from .model import Config, build_model
from .plan import load_plan
from .train import loss_on_batch


def clocks():
    return time.perf_counter_ns(), time.process_time_ns()


def elapsed(start):
    end = clocks()
    return ((end[0] - start[0]) / 1e6, (end[1] - start[1]) / 1e6)


def emit(**entry):
    print(json.dumps(entry, allow_nan=False))


def validation(model, opt, valid, step):
    start = clocks()
    windows = []
    with opt.evaluation():
        losses = [
            loss_on_batch(model, batch, None, windows)
            for batch in valid.split(model.config.batch_size)
        ]
        value = torch.stack(losses).mean().item()
    ms, cpu = elapsed(start)
    emit(
        step=step,
        val_loss=value,
        window_losses=torch.cat(windows).tolist(),
        ms=ms,
        cpu_ms=cpu,
    )


def train(config, model, args):
    n = args.steps
    if (
        n < 6
        or n % 6
        or args.eval_windows % config.batch_size
        or args.eval_windows < config.batch_size
        or args.output.exists()
        or sum([args.preflight, args.restart is not None, args.save_restart]) > 1
    ):
        raise ValueError(
            "Choose a fresh output and a valid training or restart protocol"
        )
    opt = Horizon(model, config, args.method, n)
    batches, valid = load_plan(args.input, config, n, args.eval_windows)
    start = n // 2 if args.restart else 0
    stop = 1 if args.preflight else n
    if args.restart:
        opt.restore(args.restart, start)
    args.output.mkdir()
    if not args.preflight and not start:
        validation(model, opt, valid, 0)
    model.train()
    for i in range(start + 1, stop + 1):
        tick = clocks()
        opt.zero_grad()
        windows = []
        loss = loss_on_batch(model, batches[i - 1], None, windows)
        loss.backward()
        before = clocks()
        metrics = opt.update()
        optimizer_ms, optimizer_cpu_ms = elapsed(before)
        value = loss.item()
        ms, cpu_ms = elapsed(tick)
        emit(
            step=i,
            train_loss=value,
            window_losses=windows[0].tolist(),
            ms=ms,
            cpu_ms=cpu_ms,
            optimizer_ms=optimizer_ms,
            optimizer_cpu_ms=optimizer_cpu_ms,
            **metrics,
        )
        if args.save_restart and i == n // 2:
            opt.save(args.output / "restart.safetensors")
        if args.save_restart or args.restart:
            if i == n // 2 + 1:
                opt.save(args.output / "next.safetensors")
            if i == n:
                opt.save(args.output / "last.safetensors")
        if i % (n // 3) == 0:
            validation(model, opt, valid, i)
    with opt.evaluation():
        save_file(model.state_dict(), args.output / "weights.safetensors")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("config", "weights", "input", "output"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--method", choices=ARMS, required=True)
    p.add_argument("--steps", type=int, required=True)
    p.add_argument("--eval-windows", type=int, required=True)
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--restart", type=Path)
    p.add_argument("--save-restart", action="store_true")
    p.add_argument("--preflight", action="store_true")
    args = p.parse_args()
    if args.threads != 1:
        p.error("Use one CPU thread")
    torch.set_num_threads(args.threads)
    cfg = Config.load(args.config)
    model = build_model(cfg)
    model.load_state_dict(load_file(args.weights))
    train(cfg, model, args)


if __name__ == "__main__":
    main()
