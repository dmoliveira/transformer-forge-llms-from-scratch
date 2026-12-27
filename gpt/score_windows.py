"""Time complete next-token scores, keeping per-token losses and raw rankings local."""

import argparse
import json
import time
from pathlib import Path

import torch
from safetensors.torch import load_file

from .model import Config, build_model


def windows(ids, config, batch, warmup):
    if (
        ids.ndim != 2
        or ids.dtype != torch.int64
        or not 0 < ids.size(0)
        or not 1 <= ids.size(1) - 1 <= config.context
        or not 1 <= batch <= ids.size(0)
        or not 0 <= warmup <= ids.size(0)
        or warmup % batch
        or ids.min() < 0
        or ids.max() >= config.vocab_size
    ):
        raise ValueError("Check the row shape, token range, batch and warmup")
    if warmup:
        for part in ids[:warmup].split(batch):
            yield True, part
    for part in ids.split(batch):
        yield False, part


@torch.no_grad()
def score(model, sample, device):
    """Include input transfer, full-vocabulary prediction, loss, top five and return to CPU."""
    cpu = time.process_time_ns()
    wall = time.perf_counter_ns()
    batch = sample.to(device)
    targets = batch[:, 1:].reshape(-1, 1)
    logits = model(batch[:, :-1]).flatten(0, 1)
    losses = -logits.log_softmax(-1).gather(1, targets)
    order = logits.topk(5).indices
    # Both reads block until the corresponding device work finishes.
    values, ranks = losses.reshape(-1).cpu(), order.reshape(-1).cpu()
    elapsed = time.perf_counter_ns() - wall
    cpu = time.process_time_ns() - cpu
    return dict(ms=elapsed / 1e6, cpu_ms=cpu / 1e6, losses=values.tolist(), ranks=ranks.tolist())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--weights", type=Path, required=True)
    p.add_argument("--input", type=Path, required=True)
    p.add_argument("--device", choices=("cpu", "mps"), default="cpu")
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--batch", type=int, default=1)
    p.add_argument("--warmup-rows", type=int, default=0)
    args = p.parse_args()
    if args.threads < 1:
        p.error("Threads must be positive")
    torch.set_num_threads(args.threads)
    cfg = Config.load(args.config)
    inputs = load_file(args.input)
    if set(inputs) != {"ids"}:
        p.error("Expected the ids tensor only")
    model = build_model(cfg)
    model.load_state_dict(load_file(args.weights))
    model.to(args.device).eval()
    for warmup, sample in windows(inputs["ids"], cfg, args.batch, args.warmup_rows):
        result = score(model, sample, args.device)
        result.update(rows=len(sample), warmup=warmup)
        print(json.dumps(result, allow_nan=False, separators=(",", ":")))


if __name__ == "__main__":
    main()
