"""Seal contextual corrections before evaluating a fresh matched RuleTaker bank."""

import argparse
import hashlib
import math
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import psutil
from safetensors.numpy import load_file

from .calibration_data import PREVIOUS, REPORT, checked, read, sha
from .calibration_study import (
    MODEL,
    SOURCES,
    extract,
    model_info,
    run_worker,
    seal,
    sealed,
)
from .contextual import apply, offset
from .contextual_data import CONFIG, PRIOR, PROMPTS, build

BINARY = Path("runs/contextual-001-tools/contextual")
PINS = [
    *(p for p in SOURCES if p.suffix != ".md" and p.name != "calibration.rs"),
    CONFIG,
    Path("CONTEXTUAL_PLAN.md"),
    Path("rust/src/bin/contextual.rs"),
    *(
        Path("gpt") / (name + ".py")
        for name in ("contextual", "contextual_data", "contextual_study")
    ),
]


def settings(cfg, test=False):
    for i, name in enumerate(PROMPTS):
        for j, trainer in enumerate(cfg["models"]):
            for engine in cfg["engines"][:: (-1 if (i + j + test) % 2 else 1)]:
                yield name, trainer, engine, f"{name}-{trainer}-{engine}"


def prepare(root, source, binary):
    if (
        root.exists()
        or root.is_symlink()
        or not root.resolve().is_relative_to(Path("runs").resolve())
    ):
        raise ValueError("Use a fresh directory in private runs")
    before, cpu = time.perf_counter(), time.process_time()
    cfg = read(CONFIG)
    previous = read(PRIOR)
    rev = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    hashes = {}
    for path in PINS:
        digest = hashlib.sha256(
            subprocess.check_output(["git", "show", f"{rev}:{path}"])
        ).hexdigest()
        checked(path, digest)
        hashes[str(path)] = digest
    models = model_info(cfg)
    if (
        cfg["model_warmup"] != 3
        or cfg["batch"] != 8
        or any(v != previous["metadata"]["models"][k] for k, v in models.items())
    ):
        raise ValueError("Models or timing settings differ")
    root.mkdir(mode=0o700)
    metadata = {
        "settings": cfg,
        "git_revision": rev,
        "sources": hashes,
        "previous_sha256": sha(PRIOR),
        "original_sha256": sha(REPORT),
        "previous_training": previous["metadata"]["previous_training"],
        "corpus": previous["metadata"]["corpus"],
        "models": models,
        "temperatures": {k: previous["temperatures"][k]["inverse"] for k in models},
        "binaries": {"model": sha(MODEL), "contextual": sha(binary)},
        "inputs": build(source, cfg, root),
        "environment": {
            "os": platform.system(),
            "machine": platform.machine(),
            "python": platform.python_version(),
            "numpy": np.__version__,
            "psutil": psutil.__version__,
            "torch": subprocess.check_output(
                [sys.executable, "-c", "import torch; print(torch.__version__)"],
                text=True,
            ).strip(),
            "rust": subprocess.check_output(["rustc", "--version"], text=True).strip(),
            "cpu": subprocess.check_output(
                ["sysctl", "-n", "machdep.cpu.brand_string"], text=True
            ).strip()
            if sys.platform == "darwin"
            else platform.processor(),
            "device": "cpu",
            "model_dtype": "float32",
            "correction_dtype": "float64",
            "rss_interval_ms": 10,
            "shared_host": True,
            "controller_nice": os.getpriority(os.PRIO_PROCESS, 0),
        },
    }
    metadata["preparation"] = {
        "wall_s": time.perf_counter() - before,
        "cpu_s": time.process_time() - cpu,
    }
    seal(root, "metadata", metadata)
    print("Locked all five templates on a common set of paired questions", flush=True)


def verify(root, binary):
    meta = sealed(root, "metadata")
    checked(PRIOR, meta["previous_sha256"])
    checked(REPORT, meta["original_sha256"])
    for name, digest in meta["sources"].items():
        checked(Path(name), digest)
    checked(MODEL, meta["binaries"]["model"])
    checked(binary, meta["binaries"]["contextual"])
    if model_info(meta["settings"]) != meta["models"]:
        raise ValueError("Checkpoint changed")
    return meta


def score(root, meta, split, run):
    name, trainer, engine, label = run
    cfg = meta["settings"]
    key = f"{split}-{label}"
    batch = len(cfg["placeholders"]) if split == "neutral" else cfg["batch"]
    inputs = f"{split}-{name}"
    pin = meta["inputs"]["splits"][inputs]
    path = checked(root / inputs / "ruletaker-test.safetensors", pin["sha256"])
    data = load_file(path)["ids"]
    if data.shape != (pin["rows"], 259) or len(data) % batch:
        raise ValueError("Malformed test data")
    folder = PREVIOUS / "256"
    weights = checked(
        folder / f"{trainer}.safetensors",
        meta["models"]["256-" + trainer]["weights_sha256"],
    )
    cmd = [sys.executable, "-m", "gpt.decide"] if engine == "python" else [MODEL]
    cmd += [
        "--threads",
        str(cfg["threads"]),
        "--config",
        folder / "config.json",
        "--weights",
        weights,
        "--seed",
        str(cfg["seed"]),
    ]
    if engine == "rust":
        cmd += ["--device", "cpu", "decide"]
    cmd += [
        "--task",
        "ruletaker",
        "--shortlist",
        "--data",
        path.parent,
        "--batch",
        str(batch),
    ]
    log = run_worker(
        root, key, cmd, {"inputs_sha256": sha(path), "weights_sha256": sha(weights)}
    )
    rows, _ = extract(log, data[:, -1], batch)
    return [m for m, _ in rows]


def calibrate(root, binary):
    meta = verify(root, binary)
    if (root / "offsets.json").exists() or any(root.glob("test-*.jsonl")):
        raise ValueError("Cannot change a locked experiment")
    shifts = {}
    for run in settings(meta["settings"]):
        values = score(root, meta, "neutral", run)
        shifts[run[-1]] = {
            "margins": values,
            "offset": offset(values),
            "log_sha256": sha(root / ("neutral-" + run[-1] + ".jsonl")),
        }
    seal(root, "offsets", shifts)
    print("Locked", len(shifts), "neutral offsets", flush=True)


def correction(root, binary, run, cfg, neutral, margins, index):
    name, _, _, label = run
    swap = PROMPTS[name][1]
    data = root / (label + ".txt")
    expected = "".join(f"{v!r}\n" for v in neutral + margins)
    if not data.exists():
        with data.open("x") as out:
            out.write(expected)
    if data.read_text() != expected:
        raise ValueError("Correction inputs changed")
    shift = offset(neutral)
    values = apply(margins, shift, swap)
    for implementation in cfg["engines"][:: (-1 if index % 2 else 1)]:
        args = [int(swap), cfg["correction_warmup"], cfg["correction_repetitions"]]
        prefix = (
            [sys.executable, "-S", "-m", "gpt.contextual"]
            if implementation == "python"
            else [binary]
        )
        log = run_worker(
            root,
            f"apply-{label}-{implementation}",
            [*prefix, data, *map(str, args)],
            {"inputs_sha256": sha(data), "arguments": args},
        )
        pred = read(log)
        for a, b in zip(
            [shift] + values, [pred["offset"]] + pred["corrected"], strict=True
        ):
            if not math.isclose(a, b, abs_tol=1e-12, rel_tol=1e-12) or (a >= 0) != (
                b >= 0
            ):
                raise ValueError("Independent probability corrections diverged")
        if len(pred["ms"]) != args[-1]:
            raise ValueError("Missing correction timings")


def test(root, binary):
    meta = verify(root, binary)
    cfg = meta["settings"]
    shifts = sealed(root, "offsets")
    if set(shifts) != {row[-1] for row in settings(cfg)}:
        raise ValueError("Missing neutral input")
    for label, stats in shifts.items():
        checked(root / f"neutral-{label}.jsonl", stats["log_sha256"])
        if stats["offset"] != offset(stats["margins"]):
            raise ValueError("Changed neutral preference")
    for i, run in enumerate(settings(cfg, True)):
        values = score(root, meta, "test", run)
        correction(root, binary, run, cfg, shifts[run[-1]]["margins"], values, i)
    print("Completed each inference and both corrections", flush=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--mode", choices=("prepare", "calibrate", "test"), required=True)
    cli.add_argument("--source", type=Path, default=Path("runs/rules-stage"))
    cli.add_argument("--output", type=Path, default=Path("runs/contextual-001"))
    cli.add_argument("--binary", type=Path, default=BINARY)
    opt = cli.parse_args()
    if opt.mode == "prepare":
        prepare(opt.output, opt.source, opt.binary)
    elif opt.mode == "calibrate":
        calibrate(opt.output, opt.binary)
    else:
        test(opt.output, opt.binary)


if __name__ == "__main__":
    main()
