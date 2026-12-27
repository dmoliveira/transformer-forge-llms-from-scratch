"""Isolate numerical input representation and threshold diversity for bounded sum comparisons."""

import argparse
import platform
import random
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

from .adapt import KEY
from .benchmark import digest, launch, write
from .choice_study import order
from .download import resolve_run
from .model import Config
from .report import read
from .tasks import encode
from .tokenizer import SHA256, load_tokenizer

METHODS = ("direct", "normalize", "magnitude", "wider")
SPLITS = ("train", "validation", "test")


def outside(seed):
    """Reserve larger addends entirely for evaluation. Keep all values in the encoding range."""
    rng = random.Random(seed)
    pool = [(a, b) for a in range(24, 40) for b in range(1, 8)]
    for a, b in rng.sample(pool, 32):
        if rng.randrange(2):
            a, b = b, a
        for diff in (-2, -1, 1, 2):
            for word, truth in (("more", diff < 0), ("less", diff > 0)):
                yield f"is {a} plus {b} {word} than {a + b + diff}?", "yes" if truth else "no"


def number_ids(tokenizer):
    values = [tokenizer.encode(str(n)).ids for n in range(49)]
    if any(len(v) != 1 for v in values) or len(set(v[0] for v in values)) != 49:
        raise ValueError("Integers 0 to 48 must have distinct single-token encodings")
    return torch.tensor(values).flatten()


def mark_numbers(weight, ids, reserved):
    """Put addends and thresholds on separate fixed axes. Never form a sum in the input encoder."""
    modified = weight.clone()
    q = torch.linalg.qr(weight[ids[:4]].T)[0].T
    magnitude = torch.arange(len(ids)).float().view(-1, 1) / 24 - 1
    scale = weight[ids].norm(dim=1).mean()
    modified[ids] = scale * (q[0] + (magnitude + 0.5) * q[1])
    modified[reserved] = scale * (q[2] + magnitude * q[3])
    return modified


def wider_training(rows, ids):
    """Generate extra thresholds 4 or 8 units away for training pairs only."""
    lut = torch.full((int(ids.max()) + 1,), -1, dtype=torch.long)
    lut[ids] = torch.arange(len(ids))
    total = lut[rows[:, 1]] + lut[rows[:, 3]]
    gap = lut[rows[:, 6]] - total
    if not ((gap.abs() == 1) | (gap.abs() == 2)).all():
        raise ValueError("Expected non-tied near thresholds")
    new = total + 4 * gap
    keep = (new >= 0) & (new < len(ids))
    extra = rows[keep].clone()
    extra[:, 6] = ids[new[keep]]
    return torch.cat([rows, extra])


def transform(rows, method, ids, reserved, train=False):
    """Rows contain paired more/less questions. Keep labels out of the encoder."""
    if method not in METHODS:
        raise ValueError("Unknown arithmetic method")
    if method == "direct":
        return rows
    result = rows[::2].clone()
    if method == "wider" and train:
        result = wider_training(result, ids)
    if method in ("magnitude", "wider"):
        lut = torch.arange(int(ids.max()) + 1)
        lut[ids] = reserved
        result[:, 6] = lut[result[:, 6]]
    return result


def validate(rows, tokenizer, ids, reserved):
    if rows.ndim != 2 or rows.size(1) != 11 or rows.size(0) % 2 or rows.dtype != torch.long:
        raise ValueError("Expected pairs of eight-token questions")
    if torch.isin(rows, reserved).any() or not torch.isin(rows[:, [1, 3, 6]], ids).all():
        raise ValueError("Unsupported or conflicting numeric IDs")
    if not torch.equal(rows[::2, :4], rows[1::2, :4]) or not torch.equal(
        rows[::2, 5:-1], rows[1::2, 5:-1]
    ):
        raise ValueError("Each pair must compare the same quantities")
    for side, word in enumerate(("more", "less")):
        if not (rows[side::2, 4] == tokenizer.encode(word).ids[0]).all():
            raise ValueError("Unexpected comparison direction")
    if not (rows[::2, -1] + rows[1::2, -1] == 1).all():
        raise ValueError("This shortcut requires non-tied thresholds")
    return {tuple(sorted(pair)) for pair in rows[:, [1, 3]].tolist()}


def initialize(args, cfg):
    root = args.output
    parent = resolve_run(cfg["initial"])
    config = replace(
        Config.load(parent / "config.json"),
        dropout=cfg["dropout"],
        warmup=cfg["warmup"],
        peak_lr=cfg["peak_lr"],
        batch_size=cfg["batch"],
    )
    tokenizer = load_tokenizer(args.data.parent)
    ids = number_ids(tokenizer)
    reserved = torch.arange(cfg["threshold_row"], cfg["threshold_row"] + len(ids))
    if min(reserved) < 0 or max(reserved) >= config.vocab_size or torch.isin(reserved, ids).any():
        raise ValueError("Invalid threshold rows")
    spec = read(args.data / "manifest.json")
    if spec["tokenizer_sha256"] != SHA256:
        raise ValueError("Wrong tokenizer")
    inputs, original, pairs, seen = {}, {}, {}, set()
    for split in SPLITS:
        path = args.data / f"addition-{split}.safetensors"
        if digest(path) != spec["splits"][split]["addition"]["sha256"]:
            raise ValueError("Arithmetic data changed")
        original[split] = load_file(path)["ids"]
    original["larger"] = encode(list(outside(cfg["stress_seed"])), tokenizer)
    for split, rows in original.items():
        groups = validate(rows, tokenizer, ids, reserved)
        if groups & seen or len(groups) * 8 != len(rows):
            raise ValueError("Operand pair overlap or incomplete group")
        seen.update(groups)
        pairs[split] = len(groups)
    if pairs != dict(train=212, validation=32, test=32, larger=32):
        raise ValueError("Wrong task split")
    root.mkdir(parents=True)
    write(root / "config.json", vars(config))
    hashes = {}
    for split, rows in original.items():
        path = root / (split + ".safetensors")
        save_file({"ids": rows.contiguous()}, path)
        hashes[split] = digest(path)
    original["test"] = torch.cat([original["test"], original["larger"]])
    for method in METHODS:
        path = root / method
        path.mkdir()
        inputs[method] = {}
        for split in SPLITS:
            rows = transform(original[split], method, ids, reserved, train=split == "train")
            file = path / f"addition-{split}.safetensors"
            save_file({"ids": rows.contiguous()}, file)
            inputs[method][split] = dict(
                rows=len(rows), prompt_tokens=rows.size(1) - 3, sha256=digest(file)
            )
    state = load_file(parent / "weights.safetensors")
    state[KEY] = mark_numbers(state[KEY], ids, reserved)
    save_file(state, root / "magnitude.safetensors")
    code = [
        "gpt/arithmetic_study.py",
        "gpt/aligned_adam.py",
        "rust/src/aligned_adam.rs",
        "gpt/decide.py",
        "gpt/model.py",
        "gpt/train.py",
        "gpt/tasks.py",
        "gpt/choice_study.py",
        "rust/src/decide.rs",
        "rust/src/main.rs",
        "rust/src/model.rs",
        "rust/Cargo.lock",
    ]
    meta = dict(
        settings=cfg,
        config=vars(config),
        initial=digest(parent / "weights.safetensors"),
        numeric=digest(root / "magnitude.safetensors"),
        inputs=inputs,
        original=hashes,
        pairs=pairs,
        tokenizer_sha256=SHA256,
        optimizer="Aligned Adam" if cfg.get("aligned_adam") else "Adam",
        betas=[0.9, 0.999],
        epsilon=1e-8,
        grad_clip=1.0,
        schedule="linear warmup, cosine decay",
        warmup_batches=3,
        rss_interval_ms=10,
        frozen=[KEY],
        device="cpu",
        dtype="float32",
        torch=torch.__version__,
        python=platform.python_version(),
        machine=platform.machine(),
        system=platform.system(),
        binary=digest(args.binary),
        rust=subprocess.check_output(["rustc", "--version"], text=True).strip(),
        sources={p: digest(Path(p)) for p in code},
    )
    write(root / "metadata.json", meta)
    return meta


def experiment(args):
    cfg = read(args.config)
    if (
        tuple(cfg["methods"]) != METHODS
        or min(cfg[k] for k in ("steps", "batch", "threads", "eval_every")) < 1
        or 128 % cfg["batch"]
        or len(set(cfg["seeds"])) != len(cfg["seeds"])
    ):
        raise ValueError("Use the matched arithmetic recipe")
    torch.set_num_threads(cfg["threads"])
    root = args.output
    meta = initialize(args, cfg)
    parent = resolve_run(cfg["initial"]) / "weights.safetensors"
    for i, seed in enumerate(cfg["seeds"]):
        for j, method in enumerate(METHODS):
            numeric = method in ("magnitude", "wider")
            start = root / "magnitude.safetensors" if numeric else parent
            if digest(start) != meta["numeric" if numeric else "initial"]:
                raise ValueError("Changed starting weights")
            for engine in order(i + j):
                key = f"{method}-{seed}-{engine}"
                print(key, flush=True)
                final = root / (key + ".safetensors")
                for phase in ("train", "test"):
                    cmd = [sys.executable, "-m", "gpt.decide"] if engine == "python" else [args.binary]
                    weights = start if phase == "train" else final
                    cmd.extend(
                        [
                            "--config",
                            root / "config.json",
                            "--threads",
                            str(cfg["threads"]),
                            "--seed",
                            str(seed),
                            "--weights",
                            weights,
                        ]
                    )
                    if engine == "rust":
                        cmd.append("decide")
                    cmd.extend(
                        [
                            "--task",
                            "addition",
                            "--shortlist",
                            "--data",
                            root / method,
                            "--batch",
                            str(cfg["batch"]),
                        ]
                    )
                    if phase == "train":
                        if cfg.get("aligned_adam"):
                            cmd.append("--aligned-adam")
                        cmd.extend(
                            [
                                "--output",
                                final,
                                "--steps",
                                str(cfg["steps"]),
                                "--eval-every",
                                str(cfg["eval_every"]),
                            ]
                        )
                    name = f"{phase}-{key}"
                    log = root / (name + ".jsonl")
                    info = launch(cmd, log)
                    info.update(weights=digest(weights), log=digest(log))
                    write(root / (name + ".json"), info)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=Path("configs/arithmetic.json"))
    parser.add_argument("--data", type=Path, default=Path("datasets/extended/tasks"))
    parser.add_argument("--binary", type=Path, default=Path("rust/target/debug/transformer-forge"))
    experiment(parser.parse_args())
