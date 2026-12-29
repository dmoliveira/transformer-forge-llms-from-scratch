"""Run the fixed budget, rate search, restart and held-out phases separately."""

import argparse
import json
import platform
import shutil
import subprocess
import sys
import time
from itertools import product
from pathlib import Path

import numpy as np
import psutil
import torch
from safetensors.torch import load_file

from .adapter_study import EXTRA as ADAPTER_FILES
from .benchmark import digest, write
from .dsir_data import check, read
from .dsir_study import BINARY, SOURCES, checked_metadata, collect, timed, workers
from .horizon_design import (
    ARMS,
    ENGINES,
    inspect,
    protocol,
    require,
    search_jobs,
    select_rates,
    select_seeds,
)
from .moment_study import seal, sealed
from .source_pins import pin_sources

ROOT = Path("runs/horizon-001")
CONFIG = Path("configs/horizon-001.json")
PREVIOUS = Path("docs/studies/projection-001/report.json")
EXTRA = [
    CONFIG,
    Path("HORIZON_PLAN.md"),
    *(
        Path("gpt") / (x + ".py")
        for x in (
            "horizon",
            "fit_horizon",
            "horizon_design",
            "horizon_study",
            "adapter_stats",
            "adapter_study",
        )
    ),
]


def prepare(root, base):
    require(
        not root.exists()
        and not root.is_symlink()
        and root.resolve().is_relative_to(Path("runs").resolve()),
        "Choose a new local study directory",
    )
    cfg = read(CONFIG)
    prior = read(PREVIOUS)["metadata"]
    protocol(cfg, prior["settings"])
    require(read(base / "metadata.json") == prior, "Wrong reference inputs")
    before = time.perf_counter(), time.process_time()
    rev, sources = pin_sources(
        SOURCES + ADAPTER_FILES + EXTRA + [Path("gpt/source_pins.py")]
    )
    root.mkdir(mode=0o700, parents=True)
    for k in ("preflight", "search", "restart"):
        (root / k).mkdir()
    copies = {
        "test": prior["evaluation"]["test"]["sha256"],
        "validation": prior["evaluation"]["validation"]["sha256"],
        "prompts": prior["prompts_sha256"],
        **{"plan-" + s: v["sha256"] for s, v in prior["plans"].items()},
    }
    for name, sha in copies.items():
        file = name + ".safetensors"
        shutil.copyfile(check(base / file, sha), root / file)
        check(root / file, sha)
    models = {}
    rates = {}
    for f, v in prior["models"].items():
        check(Path("runs") / v["parent"] / "weights.safetensors", v["parent_sha256"])
        models[f] = dict(v)
        for tag, lr in cfg["rates"].items():
            path = root / f"{f}-{tag}.json"
            config = dict(v["config"], peak_lr=lr, warmup=cfg["warmup"])
            write(path, config)
            rates[f + "-" + tag] = {"config": config, "config_sha256": digest(path)}
    meta = dict(
        settings=cfg,
        models=models,
        rates=rates,
        git_revision=rev,
        sources=sources,
        rust_binary=digest(BINARY),
        prior_report_sha256=digest(PREVIOUS),
        **{
            k: prior[k]
            for k in (
                "plans",
                "evaluation",
                "prompts_sha256",
                "datasets",
                "tokenizer",
                "screen",
            )
        },
        system=platform.system(),
        machine=platform.machine(),
        processor=(
            subprocess.check_output(
                ["sysctl", "-n", "machdep.cpu.brand_string"], text=True
            ).strip()
            if sys.platform == "darwin"
            else platform.processor()
        ),
        os_version=platform.mac_ver()[0] or platform.release(),
        python=platform.python_version(),
        torch=str(torch.__version__),
        numpy=np.__version__,
        psutil=psutil.__version__,
        rust=subprocess.check_output(["rustc", "--version"], text=True).strip(),
        preparation={
            "wall_s": time.perf_counter() - before[0],
            "cpu_s": time.process_time() - before[1],
        },
        timing={
            "rss_interval_ms": 10,
            "updates": "Zeroing through clipping, update and loss retrieval. Includes first allocation.",
            "validation": "Full 192 windows with the evaluation weights. Includes averaging and exact restoration.",
            "worker": "Child process wall with setup and serialization. Process CPU is user plus system.",
            "threshold": "Update plus validation windows through first crossing. Excludes startup, state dumps and I/O.",
        },
    )
    seal(root, "design", meta)
    print("Sealed prior inputs and two-rate design at", rev, flush=True)


def design(root):
    meta = sealed(root, "design")
    check(BINARY, meta["rust_binary"])
    for file, pin in meta["sources"].items():
        check(Path(file), pin)
    return meta


def distances(a, b):
    left, right = load_file(a), load_file(b)
    require(set(left) == set(right) and left, "Different checkpoint keys")
    maximum = count = changed = 0
    for k, x in left.items():
        y = right[k]
        require(x.dtype == y.dtype and x.shape == y.shape, "Checkpoint shape differs")
        delta = (x - y).abs()
        largest = delta.max().item()
        require(np.isfinite(largest), "Invalid checkpoint")
        maximum = max(maximum, largest)
        count += x.numel()
        changed += delta.count_nonzero().item()
    return {"values": count, "values_changed": changed, "max_abs": maximum}


def measure(root, meta, stage, key, f, s, arm, tag, engine, restart=None):
    cfg = meta["settings"]
    base = root if stage == "training" else root / stage
    mode = "restart" if restart else "preflight" if stage == "preflight" else "full"
    capture = stage == "search" and tag == "low"
    dest = base / key
    plan = meta["plans"][str(s)]
    batch = check(root / f"plan-{s}.safetensors", plan["sha256"])
    model = meta["models"][f]
    parent = check(
        Path("runs") / model["parent"] / "weights.safetensors", model["parent_sha256"]
    )
    rate = meta["rates"][f + "-" + tag]
    config = check(root / f"{f}-{tag}.json", rate["config_sha256"])
    receipt, log = base / (key + "-train.json"), base / (key + "-train.jsonl")
    if receipt.exists():
        run = read(receipt)
        check(log, run["log_sha256"])
    else:
        require(not dest.exists(), "Preserve partial worker result")
        cmd = (
            [sys.executable, "-m", "gpt.fit_horizon"]
            if engine == "python"
            else [str(BINARY)]
        )
        cmd += ["--config", str(config), "--weights", str(parent), "--threads", "1"]
        if engine == "rust":
            cmd.append("horizon")
        cmd += [
            "--method",
            arm,
            "--input",
            str(batch),
            "--output",
            str(dest),
            "--steps",
            str(cfg["steps"]),
            "--eval-windows",
            str(len(cfg["sources"]) * cfg["validation_per_source"]),
        ]
        if restart:
            cmd += ["--restart", str(restart)]
        if capture:
            cmd.append("--save-restart")
        if mode == "preflight":
            cmd.append("--preflight")
        print(stage, key, flush=True)
        run = timed(cmd, log)
    rows = [json.loads(x) for x in log.read_text().splitlines()]
    result = inspect(cfg, model, plan, arm, rate["config"]["peak_lr"], rows, mode)
    weights = dest / "weights.safetensors"
    state_files = (["restart"] if capture else []) + (
        ["next", "last"] if capture or restart else []
    )
    result.update(
        {
            field: run[field]
            for field in (
                "wall_s",
                "cpu_s",
                "peak_rss_mib",
                "user_s",
                "system_s",
                "rss_samples",
                "log_sha256",
            )
        }
    )
    result.update(
        plan_sha256=plan["sha256"],
        parent_sha256=digest(parent),
        config_sha256=digest(config),
        trainer=engine,
        family=f,
        seed=s,
        mode=mode,
        weights_sha256=digest(weights),
        weight_bytes=weights.stat().st_size,
        snapshots={
            k: {
                "sha256": digest(dest / (k + ".safetensors")),
                "bytes": (dest / (k + ".safetensors")).stat().st_size,
            }
            for k in state_files
        },
        restart_sha256=digest(restart) if restart else None,
    )
    require(
        result["weight_bytes"] == model["weight_bytes"], "Unexpected checkpoint size"
    )
    if receipt.exists():
        require(result == run, "Changed training result")
    else:
        write(receipt, result)
    return result, rows


def preflight(root):
    meta = design(root)
    cfg = meta["settings"]
    results = {}
    for key, f, a, r, t in search_jobs(cfg):
        if r != "low":
            continue
        results[key] = measure(
            root, meta, "preflight", key, f, cfg["search_seed"], a, r, t
        )[0]
    parity = {}
    for f, a in product(cfg["families"], ARMS):
        k = f"{f}-low-{a}"
        names = [k + "-" + t for t in ENGINES]
        diff = distances(
            *(root / "preflight" / name / "weights.safetensors" for name in names)
        )
        gap = abs(results[names[0]]["first_loss"] - results[names[1]]["first_loss"])
        require(
            gap <= 1e-6 and diff["max_abs"] <= 1e-6, "First update outside tolerance"
        )
        parity[k] = dict(**diff, loss_gap=gap)
    seal(root, "preflight", {"workers": results, "parity": parity})
    print("All first updates checked", flush=True)


def search(root):
    meta = design(root)
    pre = sealed(root, "preflight")
    cfg = meta["settings"]
    records = {}
    for key, f, a, r, t in search_jobs(cfg):
        row, _ = measure(root, meta, "search", key, f, cfg["search_seed"], a, r, t)
        if key in pre["workers"]:
            require(
                pre["workers"][key]["first_loss"] == row["first_loss"],
                "Different first loss",
            )
        records[key] = row
    selected = select_rates(cfg, {k: v["validation_loss"] for k, v in records.items()})
    seal(
        root,
        "rate-choice",
        {
            "rates": selected,
            "workers": records,
            "design_sha256": digest(root / "design.json"),
            "preflight_sha256": digest(root / "preflight.json"),
        },
    )
    print("Rates locked", selected, flush=True)
    for f in cfg["families"]:
        tag = selected[f + "-free"]["key"]
        meta["models"][f].update(meta["rates"][f + "-" + tag])
        shutil.copyfile(root / f"{f}-{tag}.json", root / f"{f}-config.json")
    meta["rate_choice_sha256"] = digest(root / "rate-choice.json")
    seal(root, "metadata", meta)


def replay(root):
    meta = checked_metadata(root)
    cfg = meta["settings"]
    choice = sealed(root, "rate-choice")
    check(root / "rate-choice.json", meta["rate_choice_sha256"])
    records = {}
    for key, f, a, r, t in search_jobs(cfg):
        if r != "low":
            continue
        original = choice["workers"][key]
        directory = root / "search" / key
        state = check(
            directory / "restart.safetensors",
            original["snapshots"]["restart"]["sha256"],
        )
        path = check(root / "search" / (key + "-train.jsonl"), original["log_sha256"])
        full = [json.loads(x) for x in path.read_text().splitlines()]
        for e in ENGINES:
            name = key + "-to-" + e
            result, rows = measure(
                root, meta, "restart", name, f, cfg["search_seed"], a, r, e, state
            )
            after = [v for v in full if v["step"] > cfg["restart_step"]]
            gaps = {}
            for field in ("train_loss", "val_loss"):
                gaps[field] = max(
                    abs(x[field] - y[field])
                    for x, y in zip(after, rows, strict=True)
                    if field in x
                )
            gaps["windows"] = max(
                abs(u - v)
                for x, y in zip(after, rows, strict=True)
                for u, v in zip(x["window_losses"], y["window_losses"], strict=True)
            )
            tensors = {}
            for file in ("weights", "next", "last"):
                pin = (
                    original["weights_sha256"]
                    if file == "weights"
                    else original["snapshots"][file]["sha256"]
                )
                expected = check(directory / (file + ".safetensors"), pin)
                tensors[file] = distances(
                    expected, root / "restart" / name / expected.name
                )
            records[name] = {
                "worker": result,
                "reference": key,
                "errors": gaps,
                "tensors": tensors,
                "exact": max(gaps.values()) == 0
                and all(r["values_changed"] == 0 for r in tensors.values()),
            }
    seal(root, "restart-checks", records)
    print(
        "Exact restarts",
        sum(r["exact"] for r in records.values()),
        "of",
        len(records),
        flush=True,
    )


def train(root):
    meta = checked_metadata(root)
    cfg = meta["settings"]
    choice = sealed(root, "rate-choice")
    check(root / "rate-choice.json", meta["rate_choice_sha256"])
    sealed(root, "restart-checks")
    losses = {}
    reused = {}
    receipts = {}
    for key, f, s, a, t in workers(cfg):
        tag = choice["rates"][f + "-" + a]["key"]
        if s == cfg["search_seed"]:
            name = f"{f}-{tag}-{a}-{t}"
            original = choice["workers"][name]
            source = root / "search"
            folder = root / key
            folder.mkdir(exist_ok=True)
            for path, dst, sha in (
                (
                    source / name / "weights.safetensors",
                    folder / "weights.safetensors",
                    original["weights_sha256"],
                ),
                (
                    source / (name + "-train.jsonl"),
                    root / (key + "-train.jsonl"),
                    original["log_sha256"],
                ),
                (
                    source / (name + "-train.json"),
                    root / (key + "-train.json"),
                    digest(source / (name + "-train.json")),
                ),
            ):
                if not dst.exists():
                    shutil.copyfile(check(path, sha), dst)
                check(dst, sha)
            row = read(root / (key + "-train.json"))
            require(row == original, "Copied search result changed")
            reused[key] = name
        else:
            row = measure(root, meta, "training", key, f, s, a, tag, t)[0]
        config = root / key / "config.json"
        if not config.exists():
            shutil.copyfile(
                check(root / f"{f}-{tag}.json", row["config_sha256"]), config
            )
        check(config, row["config_sha256"])
        losses[key] = row["validation_loss"]
        receipts[key] = digest(root / (key + "-train.json"))
    verdict = select_seeds(cfg, losses)
    seal(
        root,
        "validation-summary",
        dict(
            **verdict,
            validation_loss=losses,
            reused=reused,
            receipts=receipts,
            metadata_sha256=digest(root / "metadata.json"),
            restart_sha256=digest(root / "restart-checks.json"),
        ),
    )
    print("Order choices locked", verdict, flush=True)


def evaluate(root):
    meta = checked_metadata(root)
    selected = sealed(root, "validation-summary")
    check(root / "metadata.json", selected["metadata_sha256"])
    check(root / "restart-checks.json", selected["restart_sha256"])
    for name, pin in selected["receipts"].items():
        check(root / (name + "-train.json"), pin)
    collect(root, meta, list(selected["receipts"]), ("score", "generate"))
    print("Finished scoring every selected-rate model under both engines", flush=True)


if __name__ == "__main__":
    modes = {f.__name__: f for f in (preflight, search, replay, train, evaluate)}
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, default=ROOT)
    p.add_argument("--base", type=Path, default=Path("runs/projection-001"))
    p.add_argument("--mode", choices=["prepare", *modes], required=True)
    args = p.parse_args()
    torch.set_num_threads(1)
    if args.mode == "prepare":
        prepare(args.output, args.base)
    else:
        modes[args.mode](args.output)
