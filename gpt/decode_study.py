"""Compare ordinary and KV-cached greedy decoding on matched fixed-length requests."""

import argparse
import hashlib
import json
import platform
import subprocess
import sys
from pathlib import Path
from statistics import median

import numpy as np
import torch
from safetensors.torch import load_file, save_file

from .benchmark import digest, launch, write
from .download import resolve_run
from .report import read, rows, timing

METHODS = ("plain", "cache", "batch", "both")
ENGINES = ("python", "rust")


def analyze(records, settings, batch, vocabulary, cpu=False):
    observations = []
    outputs = []
    for r in records:
        ids = np.array(r["tokens"])
        if (
            r["index"] != len(outputs)
            or ids.shape != (batch, settings["generate"])
            or ids.dtype.kind != "i"
            or ids.min() < 0
            or ids.max() >= vocabulary
            or not 0 < r["first_ms"] <= r["ms"]
        ):
            raise ValueError("Bad batch result")
        outputs.extend(ids)
        observations.append(
            dict(
                index=r["index"],
                batch=batch,
                first_ms=r["first_ms"],
                ms=r["ms"],
                output_sha256=hashlib.sha256(ids.astype("<u2").tobytes()).hexdigest(),
            )
        )
        if cpu:
            observations[-1]["cpu_ms"] = r["cpu_ms"]
    if len(outputs) != settings["requests"]:
        raise ValueError("Unexpected output count")
    latency = timing([r["ms"] for r in records])
    first = timing([r["first_ms"] for r in records])
    ids = np.array(outputs)
    extra = {}
    if cpu:
        cost = timing([r["cpu_ms"] for r in records])
        extra = dict(cpu=cost, cpu_us_per_token=cost["total_ms"] * 1000 / ids.size)
    return (
        dict(
            batch=batch,
            latency=latency,
            **extra,
            first=first,
            tokens_per_s=ids.size * 1000 / latency["total_ms"],
            output_sha256=hashlib.sha256(ids.astype("<u2").tobytes()).hexdigest(),
        ),
        ids,
        observations,
    )


def measurements(root, site):
    meta = read(root / "metadata.json")
    settings = meta["settings"]
    results, summaries = {}, {}
    cpu = meta.get("process_cpu", False)
    folder = site / root.name
    folder.mkdir(exist_ok=True, parents=True)
    for name, config in meta["models"].items():
        summaries[name] = {}
        reference = None
        for backend in ENGINES:
            summaries[name][backend] = {}
            for method in METHODS:
                batch = settings["batch"] if method in ("batch", "both") else 1
                samples = []
                for trial in range(settings["trials"]):
                    key = f"{name}-{trial}-{method}-{backend}"
                    report, outputs, observations = analyze(
                        rows(root / (key + ".jsonl")),
                        settings,
                        batch,
                        config["config"]["vocab_size"],
                        cpu,
                    )
                    if reference is None:
                        reference = outputs
                    report.update(read(root / (key + ".json")))
                    report["changed_sequences"] = int((reference != outputs).any(1).sum())
                    report["changed_tokens"] = int((reference != outputs).sum())
                    results[key] = report
                    samples.append(report)
                    (folder / (key + ".jsonl")).write_text(
                        "".join(json.dumps(r, allow_nan=False) + "\n" for r in observations)
                    )
                tps = median(r["tokens_per_s"] for r in samples)
                base = summaries[name][backend].get("plain", {}).get("tokens_per_s", tps)
                summaries[name][backend][method] = dict(
                    tokens_per_s=tps,
                    relative=tps / base,
                    batch=batch,
                    min_rate=min(r["tokens_per_s"] for r in samples),
                    max_rate=max(r["tokens_per_s"] for r in samples),
                    changed_sequences=sum(r["changed_sequences"] for r in samples),
                    changed_tokens=sum(r["changed_tokens"] for r in samples),
                    max_rss_mib=max(r["peak_rss_mib"] for r in samples),
                    first_ms=median(r["first"]["p50"] for r in samples),
                    **{p: median(r["latency"][p] for r in samples) for p in ("p50", "p95", "p99")},
                )
                if cpu:
                    costs = [r["cpu_us_per_token"] for r in samples]
                    cost = median(costs)
                    previous = summaries[name][backend]["plain"].get("cpu_us_per_token", cost)
                    summaries[name][backend][method].update(
                        cpu_us_per_token=cost,
                        cpu_factor=previous / cost,
                        cpu_min_us=min(costs),
                        cpu_max_us=max(costs),
                    )
    write(
        folder / "report.json",
        dict(
            metadata=meta,
            runs=results,
            summary=summaries,
            total_s=sum(r["wall_s"] for r in results.values()),
        ),
    )
    for name, item in summaries.items():
        print(
            name,
            {
                b: [(m, round(r["relative"], 2), r["changed_sequences"]) for m, r in v.items()]
                for b, v in item.items()
            },
        )


def run(args):
    root, source, binary = args.output, args.source, args.binary
    cfg = read(args.config)
    origin = read(source / "metadata.json")
    prompts = source / "prompts.safetensors"
    if origin["prompts_sha256"] != digest(prompts):
        raise ValueError("Changed prompt inputs")
    ids = load_file(prompts)["ids"]
    count = cfg["requests"]
    if (
        not 0 < count <= len(ids)
        or count % cfg["batch"]
        or count % len(origin["settings"]["sources"])
        or min(cfg["generate"], cfg["threads"], cfg["batch"], cfg["trials"]) < 1
    ):
        raise ValueError("Use positive settings and equal source and batch counts")
    root.mkdir(parents=True)
    save_file({"ids": ids[:count].clone()}, root / "prompts.safetensors")
    parents = {name: resolve_run(parent) for name, parent in cfg["models"].items()}
    sources = [
        Path(p)
        for p in (
            "gpt/model.py",
            "gpt/measure.py",
            "gpt/decode_study.py",
            "gpt/benchmark.py",
            "rust/src/main.rs",
            "rust/src/model.rs",
            "rust/src/bench.rs",
            "rust/Cargo.lock",
        )
    ]
    metadata = dict(
        settings=cfg,
        source=source.name,
        datasets=origin["settings"]["sources"],
        upstream_prompts_sha256=digest(prompts),
        prompts_sha256=digest(root / "prompts.safetensors"),
        input_tokens=ids.size(1),
        models={
            k: dict(config=read(v / "config.json"), weights_sha256=digest(v / "weights.safetensors"))
            for k, v in parents.items()
        },
        process_cpu=args.cpu_clock,
        warmup_batches=3,
        device="cpu",
        dtype="float32",
        selection="greedy argmax",
        rss_interval_ms=10,
        torch=torch.__version__,
        python=platform.python_version(),
        system=platform.system(),
        machine=platform.machine(),
        rust=subprocess.check_output(["rustc", "--version"], text=True).strip(),
        binary=digest(binary),
        sources={str(p): digest(p) for p in sources},
    )
    write(root / "metadata.json", metadata)
    # Latin rotation over methods. Each configuration runs first on both backends twice.
    for i in range(cfg["trials"]):
        for name, path in parents.items():
            for j, method in enumerate(METHODS[i % 4 :] + METHODS[: i % 4]):
                for backend in ENGINES if (i + METHODS.index(method)) % 2 == 0 else ENGINES[::-1]:
                    key = f"{name}-{i}-{method}-{backend}"
                    print(key, flush=True)
                    command = [sys.executable, "-m", "gpt.measure"] if backend == "python" else [binary]
                    command.extend(
                        [
                            "--config",
                            path / "config.json",
                            "--weights",
                            path / "weights.safetensors",
                            "--threads",
                            str(cfg["threads"]),
                            "--seed",
                            str(cfg["seed"]),
                        ]
                    )
                    if backend == "rust":
                        command.append("bench")
                    batch = cfg["batch"] if method in ("batch", "both") else 1
                    command.extend(
                        [
                            "--greedy",
                            "--input",
                            root / "prompts.safetensors",
                            "--generate",
                            str(cfg["generate"]),
                            "--batch",
                            str(batch),
                        ]
                    )
                    if args.cpu_clock:
                        command.append("--cpu-clock")
                    if method in ("cache", "both"):
                        command.append("--kv-cache")
                    write(root / (key + ".json"), launch(command, root / (key + ".jsonl")))
    measurements(root, args.site)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, default=Path("rust/target/debug/transformer-forge"))
    parser.add_argument("--source", type=Path, default=Path("runs/paired-005"))
    parser.add_argument("--config", type=Path, default=Path("configs/decode.json"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--site", type=Path, default=Path("docs/studies"))
    parser.add_argument("--report-only", action="store_true")
    parser.add_argument("--cpu-clock", action="store_true")
    args = parser.parse_args()
    if args.report_only:
        measurements(args.output, args.site)
    else:
        run(args)
