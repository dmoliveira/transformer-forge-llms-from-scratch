"""Fit one query/value or transformer-body update using a saved order of binary tasks."""

import argparse
import json
import time
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file
from torch.nn import functional as F

from .aligned_adam import AlignedAdam
from .model import Config, build_model
from .qv import active, attach, merge
from .train import rate


def log(**row):
    print(json.dumps(row, allow_nan=False, separators=(",", ":")))


def timer():
    return time.perf_counter_ns(), time.process_time_ns()


def elapsed(clock):
    wall, cpu = timer()
    return {"ms": (wall - clock[0]) * 1e-6, "cpu_ms": (cpu - clock[1]) * 1e-6}


def plan(path, config, steps):
    tensors = load_file(path)
    if set(tensors) != {"train", "validation", "order"}:
        raise ValueError("Unexpected adaptation inputs")
    train, valid, order = [tensors[k] for k in ("train", "validation", "order")]
    if (
        steps < 2
        or order.dtype != torch.long
        or order.shape != (steps, config.batch_size)
        or order.min() < 0
        or order.max() >= len(train)
    ):
        raise ValueError("Invalid adaptation order")
    answers = train[0, -3:-1]
    if answers[0] == answers[1]:
        raise ValueError("Expected distinct classes")
    for data in (train, valid):
        if (
            data.dtype != torch.long
            or data.ndim != 2
            or data.size(1) != 11
            or not len(data)
            or len(data) % 8
            or data.min() < 0
            or data.max() >= config.vocab_size
            or data[:, -1].max() > 1
            or not (data[:, -3:-1] == answers).all()
            or not (data[::2, -1] + data[1::2, -1] == 1).all()
        ):
            raise ValueError("Invalid adaptation data")
    return train, valid, order


def predict(model, batch):
    return model(batch[:, :-3], last_only=True, candidates=batch[0, -3:-1])[:, 0]


@torch.no_grad()
def validate(model, valid, step):
    model.eval()
    clock = timer()
    x = torch.cat([predict(model, b) for b in valid.split(model.config.batch_size)])
    targets = 1 - valid[:, -1]
    loss = F.cross_entropy(x, targets).item()
    timings = elapsed(clock)
    hits = x.argmax(1) == targets
    log(
        step=step,
        val_loss=loss,
        correct=hits.sum().item(),
        pairs=hits.view(-1, 2).all(1).sum().item(),
        groups=hits.view(-1, 8).all(1).sum().item(),
        margins=(x[:, 0] - x[:, 1]).tolist(),
        **timings,
    )


@torch.no_grad()
def logits(model, sample):
    return model.eval()(sample[:, :-3], last_only=True)[:, 0].contiguous()


def run(args):
    cfg = Config.load(args.config)
    if cfg.dropout != 0 or cfg.context < 8 or args.eval_every <= 0 or args.threads != 1:
        raise ValueError(
            "Use one CPU thread and dropout-free contexts of eight or more"
        )
    torch.set_num_threads(args.threads)
    model = build_model(cfg)
    model.load_state_dict(load_file(args.weights))
    train, valid, order = plan(args.input, cfg, args.steps)
    sample = valid[: cfg.batch_size]
    parent = logits(model, sample)
    attach(model, args.arm, load_file(args.initial) if args.initial else None)
    if not torch.equal(logits(model, sample), parent):
        raise ValueError("Initial update changed the base logits")
    params = active(model)
    size = sum(p.numel() for p in params.values())
    log(arm=args.arm, active=size, initial_values=parent.numel(), initial_max=0.0)
    del parent
    optimizer = AlignedAdam(model)
    args.output.mkdir()
    last = 1 if args.preflight else args.steps
    for step in range(last + 1):
        if step:
            model.train()
            clock = timer()
            lr = rate(cfg, step, args.steps)
            optimizer.zero_grad()
            batch = train.index_select(0, order[step - 1])
            loss = F.cross_entropy(predict(model, batch), 1 - batch[:, -1])
            loss.backward()
            optimizer.step(lr)
            value = loss.item()
            timing = elapsed(clock)
            state, _ = optimizer.state_bytes()
            if state != 8 * size:
                raise ValueError("Expected two FP32 moments per active parameter")
            log(step=step, train_loss=value, lr=lr, state_bytes=state, **timing)
            if step == 1:
                save_file(params, args.output / "first.safetensors")
        if step % args.eval_every == 0 or step == last:
            validate(model, valid, step)
    save_file(params, args.output / "patch.safetensors")
    unmerged = logits(model, sample)
    if args.arm != "body":
        merge(model)
    plain = logits(model, sample)
    delta = (plain - unmerged).abs()
    changed = lambda a, b: int((a.argmax(1) != b.argmax(1)).sum())
    labels = sample[0, -3:-1]
    for name, tensor in [("branch", unmerged), ("merged", plain)]:
        save_file({"logits": tensor}, args.output / (name + ".safetensors"))
    log(
        merge_values=delta.numel(),
        merge_max=delta.max().item(),
        merge_mean=delta.mean().item(),
        merge_top1=changed(plain, unmerged),
        merge_yes_no=changed(plain[:, labels], unmerged[:, labels]),
    )
    save_file(model.state_dict(), args.output / "weights.safetensors")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("config", "weights", "input", "initial", "output"):
        p.add_argument("--" + key, type=Path, required=key != "initial")
    for k in ("steps", "eval-every", "threads"):
        p.add_argument("--" + k, required=True, type=int)
    p.add_argument("--arm", choices=("body", "dense", "lora"), required=True)
    p.add_argument("--preflight", action="store_true")
    run(p.parse_args())
