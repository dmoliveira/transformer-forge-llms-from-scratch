"""Train or time a closed-set classifier using a Forge decoder's tied output rows."""
import argparse
from dataclasses import replace
import json
from pathlib import Path
import time

import torch
from safetensors.torch import load_file, save_file
from torch.nn import functional as F

from .aligned_adam import AlignedAdam
from .model import build_model, Config
from .tasks import TASKS
from .train import rate


def choices(model, inputs, answers, shortlist):
    logits = model(inputs, last_only=True, candidates=answers if shortlist else None)[:, 0]
    return logits if shortlist else logits.index_select(1, answers)


def load(root, split, alias, config, task=None):
    result = {}
    names = (task,) if task else (*TASKS, *(("reversed",) if split == "test" else ()))
    for name in names:
        key = {"ordering": "aliased", "reversed": "aliased_reversed"}.get(name, name) if alias else name
        rows = load_file(root / f"{key}-{split}.safetensors")["ids"]
        if (rows.dtype != torch.int64 or rows.ndim != 2 or rows.size(0) < 2
                or not 3 < rows.size(1) <= config.context + 3
                or rows.min().item() < 0 or rows.max().item() >= config.vocab_size
                or (rows[:, -1] > 1).any() or (rows[:, -3:-1] != rows[0, -3:-1]).any()
                or rows[0, -3] == rows[0, -2]):
            raise ValueError("Invalid choice data")
        result[name] = (rows[:, :-3], rows[0, -3:-1], 1 - rows[:, -1])
    return result


def log(**entry):
    print(json.dumps(entry, allow_nan=False))


def train(model, args):
    data = load(args.data, "train", args.alias, model.config, args.task)
    validation = load(args.data, "validation", args.alias, model.config, args.task)
    cycle = tuple(data)
    # A fixed table is the default. Active training can use an explicitly remapped vocabulary.
    model.tokens.weight.requires_grad_(args.active_rows is not None)
    optimizer = AlignedAdam(model) if args.aligned_adam else torch.optim.Adam(model.parameters(), lr=model.config.peak_lr)
    for step in range(args.steps + 1):
        if step:
            name = cycle[(step-1) % len(cycle)]
            x, answers, y = data[name]
            model.train()
            start = time.perf_counter()
            cpu_start = time.process_time_ns() if args.cpu_clock else None
            lr = rate(model.config, step, args.steps)
            if not args.aligned_adam:
                optimizer.param_groups[0]["lr"] = lr
            optimizer.zero_grad()
            indices = torch.randint(len(x), (args.batch,))
            scores = choices(model, x.index_select(0, indices), answers, args.shortlist)
            loss = F.cross_entropy(scores, y.index_select(0, indices))
            loss.backward()
            if args.aligned_adam:
                optimizer.step(lr)
            else:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
                optimizer.step()
            cpu = {} if cpu_start is None else {"cpu_ms": (time.process_time_ns() - cpu_start) / 1e6}
            ms = (time.perf_counter() - start) * 1000
            log(step=step, task=name, train_ms=ms, train_loss=loss.item(), lr=lr, **cpu)
        if step % args.eval_every == 0 or step == args.steps:
            model.eval()
            with torch.inference_mode():
                for name, (x, answers, y) in validation.items():
                    start = time.perf_counter()
                    scores = torch.cat([choices(model, b, answers, args.shortlist) for b in x.split(args.batch)])
                    loss = F.cross_entropy(scores, y).item()
                    ms = (time.perf_counter() - start) * 1000
                    log(step=step, task=name, validation_ms=ms, val_loss=loss,
                        correct=(scores.argmax(1) == y).sum().item(), n=len(y))
    save_file(model.state_dict(), args.output)


@torch.inference_mode()
def evaluate(model, args):
    model.eval()
    for name, (x, answers, y) in load(args.data, "test", args.alias, model.config, args.task).items():
        for _ in range(3):
            choices(model, x[:args.batch], answers, args.shortlist)
        for i in range(0, len(x), args.batch):
            inputs = x[i:i+args.batch]
            start = time.perf_counter()
            cpu_start = time.process_time_ns() if args.cpu_clock else None
            scores = choices(model, inputs, answers, args.shortlist)
            ms = (time.perf_counter() - start) * 1000
            cpu = {} if cpu_start is None else {"cpu_ms": (time.process_time_ns() - cpu_start) / 1e6}
            margins = (scores[:, 0] - scores[:, 1]).tolist()
            log(task=name, index=i, ms=ms, margins=margins, **cpu,
                loss=F.cross_entropy(scores, y[i:i+args.batch]).item())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--eval-every", type=int, default=150)
    parser.add_argument("--steps", type=int, default=0)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--seed", type=int, default=73)
    parser.add_argument("--alias", action="store_true")
    parser.add_argument("--task", choices=(*TASKS, "ruletaker"), help="Use one task in isolation")
    parser.add_argument("--cpu-clock", action="store_true", help="Measure process CPU time per update")
    parser.add_argument("--aligned-adam", action="store_true", help="Use matching FP32 Adam operations")
    parser.add_argument("--shortlist", action="store_true")
    parser.add_argument("--active-rows", type=int,
                        help="Train the tied table of this size on already remapped IDs")
    args = parser.parse_args()
    if args.task and args.alias:
        parser.error("Aliases apply to the multi-task study only")
    if (min(args.eval_every, args.batch, args.threads) < 1 or args.steps < 0
            or bool(args.steps) != bool(args.output) or (args.output and args.output.exists())):
        parser.error("Use positive batch size, threads and interval, and a fresh training output.")
    torch.set_num_threads(args.threads)
    config = Config.load(args.config)
    if args.active_rows is not None:
        if not (args.steps and args.shortlist and 2 <= args.active_rows <= config.vocab_size):
            parser.error("Active rows require training, a shortlist and a valid vocabulary size")
        config = replace(config, vocab_size=args.active_rows)
    model = build_model(config)
    model.load_state_dict(load_file(args.weights))
    torch.manual_seed(args.seed)
    (train if args.steps else evaluate)(model, args)


if __name__ == "__main__":
    main()
