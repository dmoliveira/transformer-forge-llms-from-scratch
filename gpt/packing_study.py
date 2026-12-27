"""Measure the cost of extracting six matched training plans together or separately."""

import argparse
import hashlib
import json
import platform
import statistics
import threading
import time
from pathlib import Path

import numpy as np
import psutil
import torch
from safetensors.numpy import save

from .benchmark import digest, write
from .report import read, timing
from .sampling_study import POLICIES, STREAMS, sweep

METHODS = ("separate", "combined")
SOURCES = (
    "gpt/packing_study.py",
    "gpt/sampling_study.py",
    "gpt/pack_windows.py",
    "gpt/link_data.py",
    "gpt/benchmark.py",
    "gpt/report.py",
)


def work(counts, sizes):
    """A source is scanned and verified once per group that requests any row from it."""
    reads = [s for plan in counts for s, n in plan.items() if n]
    return {"train_reads": len(reads), "train_bytes": sum(2 * sizes[s] for s in reads)}


def observe(root, records, plans, cfg, validation, method):
    """Only the training sweep changes. Both paths serialize all six two-split plans."""
    if method not in METHODS:
        raise ValueError("Unknown method")
    groups = [plans] if method == "combined" else [[p] for p in plans]
    process = psutil.Process()
    rss = []
    stop = threading.Event()

    def sample():
        while True:
            rss.append(process.memory_info().rss)
            if stop.wait(0.010):
                break

    monitor = threading.Thread(target=sample, daemon=True)
    monitor.start()
    read_sets = []
    hashes = {}
    shape = [cfg["steps"], 1, 257]
    try:
        begin, cpu = time.perf_counter_ns(), time.process_time_ns()
        for group in groups:
            train, counts = sweep(root, STREAMS, records, "train", shape, group)
            read_sets.append({s: sum(counts[p][s] for p in group) for s in STREAMS})
            for i, (seed, policy) in enumerate(group):
                raw = save({"train": train[i], "validation": validation})
                hashes[f"{policy}-{seed}"] = hashlib.sha256(raw).hexdigest()
        cpu_ms = (time.process_time_ns() - cpu) / 1e6
        ms = (time.perf_counter_ns() - begin) / 1e6
    finally:
        stop.set()
        monitor.join()
    sizes = {s: r["tokens"]["train"] for s, r in zip(STREAMS, records, strict=True)}
    return dict(
        method=method,
        ms=ms,
        cpu_ms=cpu_ms,
        peak_rss_mib=max(rss) / 2**20,
        rss_samples=len(rss),
        **work(read_sets, sizes),
        hashes=hashes,
    )


def summarize(trials, expected):
    pairs = [METHODS, METHODS[::-1], METHODS[::-1], METHODS]
    if [r["method"] for r in trials] != [k for pair in pairs for k in pair]:
        raise ValueError("Missing trial or unexpected order")
    result = {}
    for method in METHODS:
        group = [r for r in trials if r["method"] == method]
        if any(r["hashes"] != expected for r in group):
            raise ValueError("Different training plans")
        res = {}
        for k in ("train_bytes", "train_reads"):
            if len({r[k] for r in group}) != 1:
                raise ValueError("Variable stream reads")
            res[k] = group[0][k]
        for k in ("ms", "cpu_ms", "peak_rss_mib"):
            times = [r[k] for r in group]
            res[k] = {"median": statistics.median(times), "min": min(times), "max": max(times)}
            if k != "peak_rss_mib":
                res[k]["timing"] = timing(times)
        result[method] = res
    a, b = [result[m] for m in METHODS]
    ratios = {k: a[k] / b[k] for k in ("train_bytes", "train_reads")}
    ratios.update({k: a[k]["median"] / b[k]["median"] for k in ("ms", "cpu_ms")})
    return result, ratios


def run(root, reference, output):
    """Reference may point to the corresponding sampling run or published report."""
    torch.set_num_threads(1)
    data = read(reference)
    meta = data.get("metadata", data)
    cfg = meta["settings"]
    inventory = read(root / "inventory.json")["sources"]
    records = [inventory[s] for s in STREAMS]
    for s, r in zip(STREAMS, records, strict=True):
        if r["checksums"] != meta["hashes"][s]:
            raise ValueError("The current training library differs from the run")
    plans = [(s, p) for s in cfg["seeds"] for p in POLICIES]
    if len(plans) != 6 or cfg["steps"] != 56 or cfg["eval_windows"] != len(STREAMS):
        raise ValueError("Use the original 56-update lesson")
    output.mkdir(parents=True, exist_ok=False)
    expected = {k: r["sha256"] for k, r in meta["plans"].items()}
    valid, _ = sweep(
        root, STREAMS, records, "validation", [cfg["eval_windows"], 257], [(73, "balanced")]
    )
    warm = observe(root, records, plans, cfg, valid[0], "combined")
    if warm["hashes"] != expected:
        raise ValueError("Initial reference check failed")
    trials = []
    for pair in (METHODS, METHODS[::-1], METHODS[::-1], METHODS):
        for method in pair:
            q = observe(root, records, plans, cfg, valid[0], method)
            if q["hashes"] != expected:
                raise ValueError("Byte mismatch during measurement")
            trials.append(q)
            print(method, q["train_bytes"], round(q["ms"]), round(q["cpu_ms"]), flush=True)
            with (output / "observations.jsonl").open("a") as f:
                f.write(json.dumps(q, allow_nan=False) + "\n")
    result, ratios = summarize(trials, expected)
    runtime = dict(
        machine=platform.machine(),
        system=platform.system(),
        python=platform.python_version(),
        numpy=np.__version__,
        torch=str(torch.__version__),
        psutil=psutil.__version__,
        threads=1,
        rss_interval_ms=10,
        warmups=1,
        settings=cfg,
        hashes=meta["hashes"],
        stream_tokens=meta["stream_tokens"],
        reference_plans=expected,
        sources={s: digest(Path(s)) for s in SOURCES},
    )
    write(
        output / "report.json",
        dict(
            metadata=runtime,
            summary=result,
            ratios=ratios,
            warmup=warm,
            observations=trials,
            total_s=sum(r["ms"] for r in trials) / 1000,
        ),
    )
    print(ratios)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=Path("datasets/with-proofs"))
    p.add_argument("--reference", type=Path, default=Path("docs/studies/sampling-001/report.json"))
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    run(args.data, args.reference, args.output)
