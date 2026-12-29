"""Coordinate the three matched adaptation arms and the frozen reference.

Each training worker sees only train/validation rows. The sealed selection lists
all trainer files, including coincident ones. Evaluate once per byte identity and
engine. Training receipts and timing always remain separate.
"""

import argparse
import json
import math
import platform
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import psutil
import torch
from safetensors.torch import load_file

from .adapter_data import CONFIG, make_inputs
from .adapter_design import (
    ENGINES,
    bank_metrics,
    choose,
    distinct,
    expected_parameters,
    require,
)
from .benchmark import digest, write
from .dsir_data import check, read
from .dsir_study import (
    BINARY,
    SOURCES,
    checked_metadata,
    checkpoint,
    collect,
    timed,
    workers,
)
from .model import Config, build_model
from .moment_study import seal, sealed
from .qv import restore
from .source_pins import pin_sources
from .train import rate

ROOT = Path("runs/adapter-001")
FILES = ("first", "patch", "merged", "branch", "weights")
EXTRA = [
    CONFIG,
    Path("ADAPTER_PLAN.md"),
    *sorted(Path("rust/src/optim").glob("*.rs")),
    *(
        Path("gpt") / (s + ".py")
        for s in (
            "adapter_data",
            "adapter_design",
            "adapter_study",
            "fit_adapter",
            "qv",
            "decide",
            "adapt",
            "tasks",
            "arithmetic_study",
            "choice_study",
            "aligned_adam",
            "table_projection",
            "projection_design",
            "table_moment",
            "moment_study",
            "moment_design",
            "report",
            "download",
        )
    ),
    Path("gpt/SHA256SUMS"),
]


def prepare(root, base):
    require(
        not root.exists()
        and not root.is_symlink()
        and root.resolve().is_relative_to(Path("runs").resolve()),
        "Choose a new local run folder",
    )
    torch.set_num_threads(1)
    start = time.perf_counter(), time.process_time()
    revision, sources = pin_sources(SOURCES + EXTRA + [Path("gpt/source_pins.py")])
    cfg = read(CONFIG)
    root.mkdir(mode=0o700, parents=True)
    inputs = make_inputs(root, base, cfg)
    meta = dict(
        settings=cfg,
        **inputs,
        git_revision=revision,
        sources=sources,
        rust_binary=digest(BINARY),
        system=platform.system(),
        processor=(
            subprocess.check_output(
                ["sysctl", "-n", "machdep.cpu.brand_string"], text=True
            ).strip()
            if sys.platform == "darwin"
            else platform.processor()
        ),
        os_version=platform.mac_ver()[0] or platform.release(),
        machine=platform.machine(),
        python=platform.python_version(),
        torch=str(torch.__version__),
        numpy=np.__version__,
        psutil=psutil.__version__,
        rust=subprocess.check_output(["rustc", "--version"], text=True).strip(),
        timing=dict(
            rss_interval_ms=10,
            clock="Child wall with setup, I/O and writes, user and system CPU, sampled peak RSS",
            updates="Index through clipped Adam update, including allocation on step 1. Excludes validation and checkpoint writes.",
            task_warmup_batches=3,
            scoring_warmup_batches=1,
            generation_warmup_batches=3,
            validation="All 256 rows at step zero, every 100 steps and the final step",
            lr_schedule="Shared 50-update warmup, then cosine decay",
        ),
        preparation={
            "wall_s": time.perf_counter() - start[0],
            "cpu_s": time.process_time() - start[1],
        },
    )
    seal(root, "metadata", meta)
    print("Sealed three training plans and all parent and holdout hashes")


def runtime(engine, program, cfg, root, family, path):
    cmd = (
        [sys.executable, "-m", "gpt." + program]
        if engine == "python"
        else [str(BINARY)]
    )
    cmd.extend(
        [
            "--config",
            str(root / f"{family}-config.json"),
            "--weights",
            str(path),
            "--threads",
            str(cfg["threads"]),
        ]
    )
    if engine == "rust":
        cmd.append({"fit_adapter": "adapt", "decide": "decide"}[program])
    return cmd


def ts(path, name):
    return path / (name + ".safetensors")


def tcompare(left, right):
    require(set(left) == set(right) and left, "Different tensor names")
    count = changed = 0
    maximum = 0.0
    for k, a in left.items():
        b = right[k]
        require(
            a.shape == b.shape and a.dtype == b.dtype == torch.float32,
            "Mismatched tensors",
        )
        delta = (a - b).abs()
        gap = float(delta.max())
        require(math.isfinite(gap), "Invalid result")
        count += a.numel()
        changed += int(delta.count_nonzero())
        maximum = max(maximum, gap)
    return {"values": count, "values_changed": changed, "max_abs": maximum}


@torch.no_grad()
def verify_patch(parent, config, dest, arm, merged):
    base = load_file(parent)
    trained = load_file(ts(dest, "weights"))
    patch = load_file(ts(dest, "patch"))
    net = build_model(config)
    net.load_state_dict(base)
    restore(net, arm, patch)
    require(
        tcompare(net.state_dict(), trained)["values_changed"] == 0,
        "Standalone patch failed reconstruction",
    )
    frozen = 0
    keys = 0
    for k, v in base.items():
        if arm == "body" and k in patch:
            continue
        if arm != "body" and k.endswith("qkv.weight"):
            v = v.chunk(3)[1]
            after = trained[k].chunk(3)[1]
            keys += v.numel()
        else:
            after = trained[k]
        require(torch.equal(v, after), "Frozen weights changed")
        frozen += v.numel()
    require(
        arm == "body" or keys == config.layers * config.width**2,
        "Missing key verification",
    )
    require(
        merged["merge_max"] < 1e-4 and merged["merge_yes_no"] == 0,
        "Merge changed the binary probe",
    )
    branch = load_file(ts(dest, "branch"))["logits"]
    plain = load_file(ts(dest, "merged"))["logits"]
    require(
        branch.shape == plain.shape == (config.batch_size, config.vocab_size)
        and torch.isfinite(plain).all()
        and torch.isfinite(branch).all(),
        "Invalid probe logits",
    )
    d = (branch - plain).abs()
    require(
        merged["merge_values"] == d.numel()
        and abs(d.max().item() - merged["merge_max"]) < 1e-10
        and abs(d.mean().item() - merged["merge_mean"]) < 1e-10
        and merged["merge_top1"] == int((plain.argmax(1) != branch.argmax(1)).sum()),
        "Merge receipt differs",
    )
    return {
        "verified_elements": frozen,
        "verified_keys": keys,
        "restored": True,
        "patch_tensors": len(patch),
        "patch_payload_bytes": sum(v.numel() * 4 for v in patch.values()),
    }


def inspect_training(log, meta, arm, model, valid, config, last):
    header, *records, merged = [json.loads(row) for row in log.read_text().splitlines()]
    cfg = meta["settings"]
    steps = [row for row in records if "train_loss" in row]
    vals = [row for row in records if "val_loss" in row]
    active = expected_parameters(model, arm)
    require(
        header
        == {
            "arm": arm,
            "active": active,
            "initial_values": config.batch_size * config.vocab_size,
            "initial_max": 0.0,
        },
        "Wrong trainable parameters or initial predictions",
    )
    require(
        len(steps) == last
        and len(records) == last + len(vals)
        and [r["step"] for r in vals]
        == sorted(set([*range(0, last + 1, cfg["eval_every"]), last])),
        "Missing updates or validation",
    )
    require(
        all(
            r[field] > 0 and math.isfinite(r[field])
            for r in records
            for field in ["ms", "cpu_ms"]
        ),
        "Invalid clock",
    )
    for i, s in enumerate(steps, 1):
        require(
            s["step"] == i
            and abs(s["lr"] - rate(config, i, cfg["steps"])) < 1e-12
            and 0 <= s["train_loss"] < 100
            and s["state_bytes"] == 8 * active,
            "Invalid training step",
        )
    for row in vals:
        metrics = bank_metrics(row["margins"], valid)
        require(
            abs(metrics["loss"] - row["val_loss"]) < 2e-6
            and all(row[k] == metrics[k] for k in ("correct", "pairs", "groups")),
            "Wrong validation receipt",
        )
    return header, steps, vals, merged


def measure(root, meta, job, probe=False):
    label, f, seed, arm, engine = job
    dst = root / "preflight" if probe else root
    cfg = meta["settings"]
    model = meta["models"][f]
    config = Config.load(root / f"{f}-config.json")
    spec = meta["plans"][str(seed)]
    plan = check(ts(root, "plan-" + str(seed)), spec["sha256"])
    valid = load_file(plan)["validation"][:, -1].tolist()
    parent = checkpoint(root, f + "-parent", meta)
    folder = dst / label
    log, receipt = dst / (label + "-train.jsonl"), dst / (label + "-train.json")
    if receipt.exists():
        info = read(receipt)
        check(log, info["log_sha256"])
    else:
        cmd = runtime(engine, "fit_adapter", cfg, root, f, parent)
        cmd += [
            "--arm",
            arm,
            "--input",
            str(plan),
            "--output",
            str(folder),
            "--steps",
            str(cfg["steps"]),
            "--eval-every",
            str(cfg["eval_every"]),
        ]
        if arm == "lora":
            cmd += [
                "--initial",
                str(check(ts(root, "initial-" + str(seed)), spec["initial_sha256"])),
            ]
        if probe:
            cmd.append("--preflight")
        require(not folder.exists(), "Do not overwrite a partial training run")
        print("Preflight" if probe else "Training", label, flush=True)
        info = timed(cmd, log)
    header, steps, vals, merged = inspect_training(
        log, meta, arm, model, valid, config, 1 if probe else cfg["steps"]
    )
    checks = verify_patch(parent, config, folder, arm, merged)
    require(
        checks["patch_payload_bytes"] == 4 * header["active"], "Patch storage mismatch"
    )
    row = dict(
        **{
            k: info[k]
            for k in (
                "wall_s",
                "peak_rss_mib",
                "rss_samples",
                "user_s",
                "system_s",
                "cpu_s",
                "log_sha256",
            )
        },
        **header,
        **merged,
        **checks,
        plan_sha256=digest(plan),
        parent_sha256=digest(parent),
        **{k + "_sha256": digest(ts(folder, k)) for k in FILES},
        patch_bytes=ts(folder, "patch").stat().st_size,
        weight_bytes=ts(folder, "weights").stat().st_size,
        first_loss=steps[0]["train_loss"],
        final_loss=steps[-1]["train_loss"],
        validation_loss=vals[-1]["val_loss"],
    )
    if receipt.exists():
        require(row == info, "Changed training record")
    else:
        write(receipt, row)
    return row


def compare_runs(parent, group):
    out = {}
    for file in FILES:
        py, rs = [
            load_file(ts(parent / (group + "-" + engine), file)) for engine in ENGINES
        ]
        out[file] = tcompare(py, rs)
    return out


def preflight(root):
    meta = checked_metadata(root)
    cfg = meta["settings"]
    start = time.perf_counter()
    folder = root / "preflight"
    folder.mkdir(exist_ok=True)
    runs = {
        job[0]: measure(root, meta, job, True)
        for job in workers(cfg)
        if job[2] == cfg["selection_seeds"][0]
    }
    checks = {}
    for name in sorted({k.rsplit("-", 1)[0] for k in runs}):
        comparison = compare_runs(folder, name)
        losses = [runs[name + "-" + t]["first_loss"] for t in ENGINES]
        gap = abs(losses[0] - losses[1])
        require(
            gap <= 1e-6
            and comparison["first"]["max_abs"] <= 1e-6
            and comparison["weights"]["max_abs"] <= 1e-6,
            "Resolve first-step parity before training",
        )
        checks[name] = dict(**comparison, loss_gap=gap)
    seal(
        root,
        "preflight",
        dict(workers=runs, checks=checks, wall_s=time.perf_counter() - start),
    )
    print("Checked all 12 first updates", flush=True)


def train(root):
    meta = checked_metadata(root)
    pre = sealed(root, "preflight")
    cfg = meta["settings"]
    require(not (root / "validation-summary.json").exists(), "Selection already sealed")
    models = {}
    for job in workers(cfg):
        key = job[0]
        info = measure(root, meta, job)
        if key in pre["workers"]:
            expected = pre["workers"][key]
            require(
                info["first_loss"] == expected["first_loss"]
                and info["first_sha256"] == expected["first_sha256"],
                "First update changed",
            )
        models[key] = info
    valid = {k: v["validation_loss"] for k, v in models.items()}
    selected = choose(cfg, valid)
    lookup = distinct(meta, {k: r["weights_sha256"] for k, r in models.items()})
    fingerprints = {k: digest(root / (k + "-train.json")) for k in models}
    seal(
        root,
        "validation-summary",
        dict(
            selected=selected,
            losses=valid,
            representatives=lookup,
            training=fingerprints,
            metadata_sha256=digest(root / "metadata.json"),
            preflight_sha256=digest(root / "preflight.json"),
        ),
    )
    print("Validation locked", selected, flush=True)


def evaluate(root):
    meta = checked_metadata(root)
    cfg = meta["settings"]
    summary = sealed(root, "validation-summary")
    check(root / "metadata.json", summary["metadata_sha256"])
    check(root / "preflight.json", summary["preflight_sha256"])
    for k, pin in summary["training"].items():
        check(root / (k + "-train.json"), pin)
    models = list(dict.fromkeys(summary["representatives"].values()))
    file = check(
        root / "choices/addition-test.safetensors", meta["task"]["test"]["sha256"]
    )
    for i, key in enumerate(models):
        f = key.split("-")[0]
        weight = checkpoint(root, key, meta)
        for engine in ENGINES[:: (-1 if i % 2 else 1)]:
            name = f"{key}-task-{engine}"
            phase, log = root / (name + ".json"), root / (name + ".jsonl")
            if phase.exists():
                row = read(phase)
                check(log, row["log_sha256"])
                check(weight, row["weights_sha256"])
                check(file, row["input_sha256"])
                continue
            cmd = runtime(engine, "decide", cfg, root, f, weight)
            cmd += [
                "--data",
                str(file.parent),
                "--task",
                "addition",
                "--shortlist",
                "--cpu-clock",
                "--batch",
                str(cfg["task_batch"]),
            ]
            print("Classifying", name, flush=True)
            info = timed(cmd, log)
            write(
                phase,
                dict(**info, input_sha256=digest(file), weights_sha256=digest(weight)),
            )
    collect(root, meta, models, ["score", "generate"])
    print("Completed both engines on", len(models), "distinct evaluations", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, default=ROOT)
    p.add_argument("--base", type=Path, default=Path("runs/projection-001"))
    p.add_argument(
        "--mode", choices=["prepare", "preflight", "train", "evaluate"], required=True
    )
    args = p.parse_args()
    torch.set_num_threads(1)
    if args.mode == "prepare":
        prepare(args.output, args.base)
    else:
        {"preflight": preflight, "train": train, "evaluate": evaluate}[args.mode](
            args.output
        )


if __name__ == "__main__":
    main()
