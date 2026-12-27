"""Benchmark synchronized training on CPU and Apple Silicon using a common batch plan."""

import argparse
from dataclasses import asdict, replace
import platform
from pathlib import Path
import subprocess
import sys

import numpy as np
from safetensors.numpy import save_file
import torch

from .benchmark import digest, launch, write
from .download import resolve_run
from .model import Config
from .report import read
from .tokenizer import SHA256


BACKENDS = ("python", "rust")
CONDITIONS = {"cpu4": ("cpu", 4), "cpu16": ("cpu", 16), "mps4": ("mps", 4), "mps16": ("mps", 16)}


def schedule(settings):
    """Rotate the conditions and alternate which language runs first."""
    variants = list(CONDITIONS)
    for trial in range(settings["trials"]):
        for index, name in enumerate(settings["models"]):
            start = (trial + 2 * index) % len(variants)
            for offset, variant in enumerate(variants[start:] + variants[:start]):
                for engine in BACKENDS[:: 1 if (trial + index + offset) % 2 == 0 else -1]:
                    yield name, trial, variant, engine


def make_plan(root, settings, path):
    """Keep original train/validation partitions. Use equally many windows per stream."""
    inventory = read(root / "inventory.json")["sources"]
    sources = settings["sources"]
    if len(set(sources)) != len(sources) or not sources:
        raise ValueError("Choose distinct input streams")
    rng = np.random.default_rng(settings["seed"])
    width = settings["context"] + 1
    batch = settings["batch_size"]
    steps = settings["steps"]
    arrays = {}
    for split, size in (("train", steps * batch), ("validation", settings["eval_windows"])):
        if size < len(sources) or size % len(sources):
            raise ValueError("Use equally many windows per stream")
        pieces = []
        for name in sources:
            info = inventory[name]
            if info["tokenizer_sha256"] != SHA256:
                raise ValueError("Incompatible tokenizer")
            file = root / "packed" / name / "v1" / (split + ".bin")
            if digest(file) != info["checksums"][split]:
                raise ValueError(f"Changed input file for {name}")
            buf = np.memmap(file, dtype="<u2", mode="r")
            if len(buf) != info["tokens"][split] or len(buf) < width:
                raise ValueError("Wrong stream length")
            offsets = rng.choice(len(buf) - width + 1, size // len(sources), replace=False)
            pieces.extend(buf[i : i + width].copy() for i in offsets)
            del buf
        data = np.array(pieces, dtype=np.int64)
        if split == "train":
            rng.shuffle(data)
            data = data.reshape(steps, batch, width)
        arrays[split] = data
    save_file(arrays, path)
    return {name: inventory[name]["checksums"] for name in sources}


def prepare(settings, args):
    root = args.output
    root.mkdir(parents=True, exist_ok=False)
    file = root / "plan.safetensors"
    hashes = make_plan(args.data, settings, file)
    models = {}
    for name, parent in settings["models"].items():
        origin = resolve_run(parent)
        model = Config.load(origin / "config.json")
        if model.context != settings["context"] or model.architecture != name:
            raise ValueError("Parent does not match the requested training plan")
        config = replace(
            model, **{k: settings[k] for k in ("warmup", "batch_size", "peak_lr", "dropout")}
        )
        write(root / f"{name}.json", asdict(config))
        models[name] = dict(config=asdict(config), initial=digest(origin / "weights.safetensors"))
    files = [
        "gpt/device_study.py",
        "gpt/benchmark.py",
        "gpt/model.py",
        "gpt/train.py",
        "gpt/plan.py",
        "rust/src/main.rs",
        "rust/src/model.rs",
        "rust/src/plan.rs",
        "rust/Cargo.lock",
    ]
    meta = dict(
        settings=settings,
        conditions=CONDITIONS,
        models=models,
        tokenizer_sha256=SHA256,
        inputs=hashes,
        plan=digest(file),
        system=platform.system(),
        machine=platform.machine(),
        chip=subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip(),
        torch=torch.__version__,
        python=platform.python_version(),
        numpy=np.__version__,
        rust=subprocess.check_output(["rustc", "--version"], text=True).strip(),
        rust_binary=digest(args.binary),
        sources={f: digest(Path(f)) for f in files},
        dtype="float32",
        optimizer="Adam",
        betas=[0.9, 0.999],
        epsilon=1e-8,
        grad_clip=1.0,
        schedule="linear warmup, cosine decay",
        rss_interval_ms=10,
        clock="wall time with device synchronization",
        order=list(schedule(settings)),
    )
    write(root / "metadata.json", meta)
    return meta


def run(args):
    settings = read(args.config)
    if not (
        torch.backends.mps.is_available()
        and 0 < settings["exclude_first"] < settings["steps"]
        and settings["batch_size"] == 16
        and settings["dropout"] == 0
    ):
        raise ValueError("Expected MPS, a 16-window batch, zero dropout and a warmup interval")
    root = args.output
    meta = prepare(settings, args)
    for name, trial, variant, engine in schedule(settings):
        key = f"{name}-{trial}-{variant}-{engine}"
        print(key, flush=True)
        parent = resolve_run(settings["models"][name]) / "weights.safetensors"
        if (
            digest(parent) != meta["models"][name]["initial"]
            or digest(root / "plan.safetensors") != meta["plan"]
            or read(root / f"{name}.json") != meta["models"][name]["config"]
        ):
            raise ValueError("Input changed between runs")
        device, micro = CONDITIONS[variant]
        cmd = [sys.executable, "-m", "gpt.train"] if engine == "python" else [args.binary]
        cmd.extend(
            [
                "--config",
                root / f"{name}.json",
                "--weights",
                parent,
                "--device",
                device,
                "--threads",
                str(settings["threads"]),
                "--seed",
                str(settings["seed"]),
            ]
        )
        if engine == "rust":
            cmd.append("train")
        cmd.extend(
            [
                "--batch-plan",
                root / "plan.safetensors",
                "--output",
                root / key,
                "--micro-batch",
                str(micro),
                "--metrics",
            ]
        )
        for arg in ("steps", "eval_every", "eval_windows"):
            cmd.extend(["--" + arg.replace("_", "-"), str(settings[arg])])
        details = launch(cmd, root / f"{key}.log")
        details.update(
            log=digest(root / key / "metrics.jsonl"),
            final=digest(root / key / "weights.safetensors"),
            plan=meta["plan"],
            initial=meta["models"][name]["initial"],
        )
        write(root / f"{key}.json", details)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("datasets/with-proofs"))
    parser.add_argument("--binary", type=Path, default=Path("rust/target/debug/transformer-forge"))
    parser.add_argument("--config", type=Path, default=Path("configs/devices.json"))
    parser.add_argument("--output", type=Path, required=True)
    run(parser.parse_args())
