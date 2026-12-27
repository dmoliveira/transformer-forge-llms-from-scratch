"""Time one-window CPU, batched CPU and batched Apple GPU scoring on frozen released checkpoints."""

import argparse
import json
import platform
import random
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
from safetensors.numpy import load_file, save_file

from .benchmark import digest, launch, write
from .download import HASHES, download
from .review_holdouts import load_screen, read

CONFIG = Path("configs/scoring.json")
SOURCES = (
    "gpt/scoring_study.py",
    "gpt/score_windows.py",
    "gpt/review_holdouts.py",
    "gpt/benchmark.py",
    "gpt/download.py",
    "gpt/model.py",
    "rust/src/main.rs",
    "rust/src/bench.rs",
    "rust/src/model.rs",
    "rust/src/score.rs",
    "rust/Cargo.lock",
)


def schedule(count, families, policies):
    """Reverse runtime order and alternate the ordering of methods across repeats."""
    if count < 2 or count % 2 or not policies:
        raise ValueError("Use an even number of repeats")
    for i in range(count):
        for model in families if i % 2 == 0 else families[::-1]:
            # Reverse each two-repeat block and rotate the next starting method.
            start = (i // 2) % len(policies)
            order = policies[start:] + policies[:start]
            for name in order if i % 2 == 0 else order[::-1]:
                languages = ["python", "rust"]
                if (i + families.index(model) + policies.index(name)) % 2:
                    languages.reverse()
                for engine in languages:
                    yield f"{model}-{i + 1}-{name}-{engine}"


def select(folder, spec, dest):
    root = Path("docs/studies")
    keep = load_screen(root, spec)
    audit = read(root / spec["screen"] / "report.json")
    generator = random.Random(spec["seed"])
    windows, positions = [], {}
    for k, expected in audit["test_hashes"].items():
        path = folder / f"{k}.safetensors"
        if path.is_symlink() or digest(path) != expected:
            raise ValueError(f"Test inputs changed for {k}")
        values = load_file(path)["ids"]
        if values.shape != (128, 33) or values.dtype != np.int64:
            raise ValueError("Expected 128 short test windows")
        selected = generator.sample(keep[k], spec["rows_per_source"])
        if spec.get("all_windows"):
            # Start each source with the same eight rows as in the short test.
            prefix = set(selected)
            selected += [v for v in keep[k] if v not in prefix]
        positions[k] = selected
        windows.extend(values[selected])
    if len(windows) != len({row.tobytes() for row in windows}):
        raise ValueError("Repeated window")
    save_file({"ids": np.stack(windows)}, dest)
    return positions


def study(args):
    spec = read(CONFIG)
    if not args.cpu_only and not torch.backends.mps.is_available():
        raise ValueError("Apple GPU unavailable. Use --cpu-only for the batching comparison.")
    if args.output.exists() or args.output.is_symlink():
        raise FileExistsError("Preserve old runs. Select a fresh folder.")
    if not args.output.resolve().is_relative_to(Path("runs").resolve()):
        raise ValueError("Keep raw predictions and held-out windows in runs/")
    if args.cpu_only:
        spec["policies"].pop("metal")
    if args.all_windows:
        spec["all_windows"] = True
    out = args.output
    out.mkdir(mode=0o700, parents=True)
    sample = out / "selected.safetensors"
    weights = {k: download(v, args.cache) for k, v in spec["checkpoints"].items()}
    meta = dict(
        settings=spec,
        machine=platform.machine(),
        system=platform.system(),
        python=platform.python_version(),
        torch=str(torch.__version__),
        numpy=np.__version__,
        dtype="float32",
        rust=subprocess.check_output(["rustc", "--version"], text=True).strip(),
        rust_binary=digest(args.binary),
        sources={p: digest(Path(p)) for p in SOURCES},
        selected=select(args.reference, spec, sample),
        selected_sha256=digest(sample),
        models={
            k: dict(
                checkpoint=v,
                sha256=HASHES[v + ".safetensors"],
                config_sha256=digest(weights[k] / "config.json"),
                config=read(weights[k] / "config.json"),
            )
            for k, v in spec["checkpoints"].items()
        },
        rss_interval_ms=10,
        order=list(schedule(spec["trials"], list(spec["checkpoints"]), list(spec["policies"]))),
    )
    write(out / "metadata.json", meta)
    n = sum(map(len, meta["selected"].values()))
    print(
        f"Selected {n} windows, {len(meta['order'])} workers",
        flush=True,
    )
    for i, key in enumerate(meta["order"], 1):
        arch, _, policy, engine = key.split("-")
        folder = weights[arch]
        config, model = folder / "config.json", folder / "weights.safetensors"
        device, batch = spec["policies"][policy]
        inputs = {
            args.binary: meta["rust_binary"],
            sample: meta["selected_sha256"],
            config: meta["models"][arch]["config_sha256"],
            model: meta["models"][arch]["sha256"],
        }
        if any(digest(k) != v for k, v in inputs.items()):
            raise ValueError("Runtime or measurement inputs changed")
        cmd = [sys.executable, "-m", "gpt.score_windows"] if engine == "python" else [args.binary]
        cmd += [
            "--config",
            config,
            "--weights",
            model,
            "--threads",
            str(spec["threads"]),
            "--device",
            device,
        ]
        if engine == "rust":
            cmd += ["score"]
        cmd += ["--input", sample, "--batch", str(batch), "--warmup-rows", str(spec["warmup_rows"])]
        path = out / (key + ".jsonl")
        started = time.monotonic()
        r = launch(cmd, path)
        counts = [batch] * (spec["warmup_rows"] // batch + n // batch)
        if n % batch:
            counts.append(n % batch)
        with path.open() as f:
            if [json.loads(line)["rows"] for line in f] != counts:
                raise ValueError("Incomplete measurements")
        write(out / (key + ".json"), dict(**r, sha256=digest(path)))
        print(i, key, round(time.monotonic() - started, 2), "worker seconds", flush=True)
    if any(digest(Path(p)) != v for p, v in meta["sources"].items()):
        raise ValueError("Scoring source changed during measurements")
    print("Complete", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, default=Path("runs/paired-006"))
    parser.add_argument("--binary", type=Path, default=Path("rust/target/debug/transformer-forge"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cache", type=Path, default=Path("runs/hub"))
    parser.add_argument("--cpu-only", action="store_true")
    parser.add_argument(
        "--all-windows", action="store_true", help="Include all screened rows, retaining the same warmup"
    )
    study(parser.parse_args())
