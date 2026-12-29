"""Measure one Adam-state change using the frozen twelve-source data plans."""

import argparse
import json
import platform
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import psutil
import torch
from safetensors.numpy import load_file

from .benchmark import digest, write
from .dsir import digest_array
from .dsir_data import check, read
from .dsir_study import (
    BINARY,
    SOURCES,
    candidates,
    checked_metadata,
    collect,
    save_tensors,
    timed,
    workers,
)
from .moment_design import ENGINES, arms, budget, require, select_seeds
from .projection_design import config_check, trace_check
from .source_pins import pin_sources

CONFIG = Path("configs/moment-001.json")
PREVIOUS = Path("docs/studies/dsir-001/report.json")
ROOT = Path("runs/moment-001")
EXTRA = [CONFIG, Path("MOMENT_PLAN.md"), Path("rust/src/optim/table_moment.rs")] + [
    Path("gpt") / (m + ".py")
    for m in (
        "aligned_adam",
        "table_moment",
        "dsir_logits",
        "moment_design",
        "moment_study",
    )
]


PROJECTED = Path("configs/projection-001.json")
MOMENT_REPORT = Path("docs/studies/moment-001/report.json")
PROJECTED_SOURCES = [
    Path("gpt/projection_design.py"),
    Path("gpt/table_projection.py"),
    Path("rust/src/optim/table_projection.rs"),
    Path("rust/src/optim/process_time.rs"),
]


def source_pins(projected=False):
    files = SOURCES + EXTRA + PROJECTED_SOURCES
    if projected:
        files += [
            PROJECTED,
            Path("PROJECTION_PLAN.md"),
            Path("gpt/projection_probe.py"),
            Path("rust/examples/projection_probe.rs"),
        ]
    return pin_sources([*files, Path("gpt/source_pins.py")])


def subset(full, slots, cfg):
    """Copy the first k windows from each stream without reordering the rows."""
    n = len(cfg["sources"])
    keep = cfg["train_per_source"]
    shape = (cfg["steps"], cfg["batch"], cfg["context"] + 1)
    require(keep * n == shape[0] * shape[1], "Window count does not fit the budget")
    require(
        full.ndim == 3
        and full.shape[2] == shape[2]
        and len(slots) == full.shape[0] * full.shape[1],
        "Mismatched slots",
    )
    require(slots.ndim == 1 and slots.min() >= 0 and slots.max() < n, "Invalid source")
    indices = np.sort(
        np.concatenate([np.flatnonzero(slots == i)[:keep] for i in range(n)])
    )
    require(len(indices) == keep * n, "Source is short of eligible rows")
    return full.reshape(-1, shape[2])[indices].reshape(shape), indices


def make_inputs(root, base, cfg):
    previous = read(PREVIOUS)
    meta = previous["metadata"]
    orig = meta["settings"]
    require(read(base / "metadata.json") == meta, "Use original DSIR inputs")
    for field in (
        "families",
        "batch",
        "context",
        "threads",
        "sources",
        "validation_per_source",
        "test_per_source",
        "generated_tokens",
        "prompt_tokens",
        "dtype",
    ):
        require(cfg[field] == orig[field], "Different input setting " + field)
    require(
        tuple(cfg["arms"]) == arms(cfg) and cfg["device"] == "cpu",
        "Unexpected intervention",
    )
    for filename, sha in {
        "prompts.safetensors": meta["prompts_sha256"],
        **{
            f"{split}.safetensors": spec["sha256"]
            for split, spec in meta["evaluation"].items()
        },
    }.items():
        shutil.copyfile(check(base / filename, sha), root / filename)
        check(root / filename, sha)
    validation = load_file(root / "validation.safetensors")["ids"]
    models = {}
    for family in cfg["families"]:
        model = meta["models"][family].copy()
        model.pop("previous", None)
        name = family + "-config.json"
        shutil.copyfile(check(base / name, model["config_sha256"]), root / name)
        check(
            Path("runs") / model["parent"] / "weights.safetensors",
            model["parent_sha256"],
        )
        require(
            read(root / name) == model["config"] and model["config"]["dropout"] == 0,
            "Model changed",
        )
        models[family] = model
    plans = {}
    k = orig["draws_per_source"]
    for seed in cfg["selection_seeds"]:
        name = f"{seed}-uniform"
        spec = meta["plans"][name]
        full = load_file(check(base / f"plan-{name}.safetensors", spec["sha256"]))
        require(np.array_equal(validation, full["validation"]), "Validation differs")
        slots = (
            np.random.default_rng([seed, 82, 1]).permutation(k * len(cfg["sources"]))
            // k
        )
        require(
            digest_array(slots) == spec["source_order_sha256"], "Source slots differ"
        )
        rows, indices = subset(full["train"], slots, cfg)
        plans[str(seed)] = {
            "sha256": save_tensors(
                root / f"plan-{seed}.safetensors", train=rows, validation=validation
            ),
            "full_plan_sha256": spec["sha256"],
            "kept_positions": indices.tolist(),
            "source_order": slots[indices].tolist(),
            "source_order_sha256": digest_array(slots[indices]),
            "supervised_targets": cfg["steps"] * cfg["batch"] * cfg["context"],
        }
    historical = {}
    if cfg["study"] == "projection-001":
        config_check(cfg)
        prior = read(MOMENT_REPORT)["metadata"]
        for key in (
            "models",
            "plans",
            "tokenizer",
            "evaluation",
            "prompts_sha256",
            "datasets",
            "screen",
        ):
            current = {"models": models, "plans": plans}.get(key, meta.get(key))
            require(current == prior[key], "Initial plan differs from study 85: " + key)
        historical["moment_report_sha256"] = digest(MOMENT_REPORT)
    return {
        **historical,
        "prior_report_sha256": digest(PREVIOUS),
        "models": models,
        "plans": plans,
        **{
            k: meta[k]
            for k in ("tokenizer", "evaluation", "prompts_sha256", "datasets", "screen")
        },
    }


def prepare(root, base, projected=False):
    require(
        not root.exists()
        and not root.is_symlink()
        and root.resolve().is_relative_to(Path("runs").resolve()),
        "Choose a fresh private runs folder",
    )
    rev, pins = source_pins(projected)
    cfg = read(PROJECTED if projected else CONFIG)
    if projected:
        from .projection_probe import PROBE

        require(PROBE.is_file(), "Build the projection_probe example")
    root.mkdir(mode=0o700, parents=True)
    start, cpu = time.perf_counter(), time.process_time()
    inputs = make_inputs(root, base, cfg)
    cpu_name = (
        subprocess.check_output(
            ["sysctl", "-n", "machdep.cpu.brand_string"], text=True
        ).strip()
        if sys.platform == "darwin"
        else platform.processor()
    )
    meta = dict(
        settings=cfg,
        **inputs,
        git_revision=rev,
        sources=pins,
        rust_binary=digest(BINARY),
        system=platform.system(),
        processor=cpu_name,
        os_version=platform.mac_ver()[0] or platform.release(),
        machine=platform.machine(),
        python=platform.python_version(),
        torch=str(torch.__version__),
        numpy=np.__version__,
        psutil=psutil.__version__,
        rust=subprocess.check_output(["rustc", "--version"], text=True).strip(),
        timing={
            "rss_interval_ms": 10,
            "clock": "Wall clock from launch through child exit, user and system CPU, sampled RSS",
            "optimizer": "Clip norm through final parameter update including lazy allocation at step 1. Excludes gradient reset, forward, backward, byte counting and file writes.",
            "validation": "Initial, every 16 updates and final. Full 192 rows included in each pass.",
            "scoring_warmup_batches": 1,
            "generation_warmup_batches": 3,
            "save_first": True,
            "microbatch": 8,
            "lr_schedule": "24-step warmup and cosine decay to step 48",
        },
        preparation={
            "wall_s": time.perf_counter() - start,
            "cpu_s": time.process_time() - cpu,
        },
    )
    if projected:
        meta["probe_binary"] = digest(PROBE)
        meta["timing"]["projection"] = (
            "Right-basis SVD with sign canonicalization and retained energy on updates 1, 17 and 33. Time cutoffs use cumulative update wall time only."
        )
        meta["timing"]["train_cpu"] = (
            "Process CPU time for each update from before gradient reset through optimizer completion. Excludes validation and writing."
        )
    seal(root, "metadata", meta)
    print("Prepared", len(inputs["plans"]), "matched training plans", flush=True)


def seal(root, key, item):
    path = root / (key + ".json")
    receipt = root / (("selection" if key == "validation-summary" else key) + ".sha256")
    require(not path.exists() and not receipt.exists(), "Already sealed " + key)
    write(path, item)
    receipt.write_text(digest(path) + "\n")


def sealed(root, key):
    receipt = root / (("selection" if key == "validation-summary" else key) + ".sha256")
    return read(check(root / (key + ".json"), receipt.read_text().strip()))


def command(root, meta, job, preflight=False):
    label, family, seed, arm, trainer = job
    cfg = meta["settings"]
    plan = root / f"plan-{seed}.safetensors"
    config = root / f"{family}-config.json"
    model = meta["models"][family]
    parent = check(
        Path("runs") / model["parent"] / "weights.safetensors", model["parent_sha256"]
    )
    cmd = [sys.executable, "-m", "gpt.train"] if trainer == "python" else [str(BINARY)]
    cmd.extend(
        [
            "--config",
            str(config),
            "--weights",
            str(parent),
            "--device",
            cfg["device"],
            "--threads",
            str(cfg["threads"]),
            "--seed",
            str(seed),
        ]
    )
    if trainer == "rust":
        cmd.append("train")
    cmd.extend(
        [
            "--optimizer",
            arm,
            "--save-first",
            "--batch-plan",
            str(plan),
            "--step-seed",
            str(seed),
            "--steps",
            str(1 if preflight else cfg["steps"]),
            "--micro-batch",
            str(cfg["batch"]),
            "--metrics",
            "--eval-every",
            str(cfg["eval_every"]),
            "--eval-windows",
            str(1 if preflight else meta["evaluation"]["validation"]["rows"]),
            "--output",
            str(root / label),
        ]
    )
    return cmd


def measure(root, meta, job, preflight=False):
    label, family, seed, arm, _ = job
    dst = root / label
    path, log = root / (label + "-train.json"), root / (label + "-train.log")
    plan = root / f"plan-{seed}.safetensors"
    if not preflight:
        check(plan, meta["plans"][str(seed)]["sha256"])
    if path.exists():
        info = read(path)
    else:
        require(not dst.exists(), "Preserve incomplete worker " + label)
        print("Checking" if preflight else "Training", label, flush=True)
        info = timed(command(root, meta, job, preflight), log)
        info.update(
            plan_sha256=digest(plan),
            weight_bytes=(dst / "weights.safetensors").stat().st_size,
        )
        for k, f in (
            ("config", "config.json"),
            ("metrics", "metrics.jsonl"),
            ("first", "first.safetensors"),
            ("weights", "weights.safetensors"),
        ):
            info[k + "_sha256"] = digest(dst / f)
        write(path, info)
    check(plan, info["plan_sha256"])
    check(log, info["log_sha256"])
    for k, f in (
        ("config", "config.json"),
        ("metrics", "metrics.jsonl"),
        ("first", "first.safetensors"),
        ("weights", "weights.safetensors"),
    ):
        check(dst / f, info[k + "_sha256"])
    require(
        digest(root / f"{family}-config.json") == info["config_sha256"],
        "Configuration changed",
    )
    trace = [
        json.loads(line) for line in (dst / "metrics.jsonl").read_text().splitlines()
    ]
    steps = [r for r in trace if "train_loss" in r]
    valid = [r for r in trace if "val_loss" in r]
    n = 1 if preflight else meta["settings"]["steps"]
    require([r["step"] for r in steps] == list(range(1, n + 1)), "Missing updates")
    require(
        [r["step"] for r in valid]
        == (
            [0, 1]
            if preflight
            else list(range(0, n + 1, meta["settings"]["eval_every"]))
        ),
        "Missing validation",
    )
    expected = budget(
        meta["models"][family], arm, meta["settings"]["optimizer"]["tile_rows"]
    )
    for r in steps:
        if meta["settings"]["study"] == "projection-001":
            trace_check(r, expected, arm == "projected")
        require(
            all(r[k] == expected[k] for k in ("state_bytes", "table_second_bytes")),
            "Unexpected optimizer state",
        )
    return info, steps, valid


def compare_tensors(a, b):
    require(set(a) == set(b) and len(a) > 0, "Parameter names differ")
    maximum = {}
    differing = 0
    elements = 0
    for name in a:
        left, right = a[name], b[name]
        require(
            left.shape == right.shape and left.dtype == right.dtype == np.float32,
            "Shape or precision mismatch",
        )
        diff = np.abs(left - right)
        require(np.isfinite(diff).all(), "Nonfinite parameter")
        differing += int(np.count_nonzero(diff))
        elements += int(diff.size)
        maximum[name] = float(diff.max())
    return {
        "tensors": len(a),
        "parameters": elements,
        "values_changed": differing,
        "tensors_changed": sum(x > 0 for x in maximum.values()),
        "max_abs": max(maximum.values()),
        "table_max_abs": maximum["tokens.weight"],
        "tensor_max_abs": maximum,
    }


def original_update(parent, config, batch, lr):
    """Replay the existing, untiled diagnostic with the exact first learning rate."""
    from safetensors.torch import load_file as torch_load

    from .aligned_adam import AlignedAdam
    from .model import Config, build_model

    model = build_model(Config.load(config))
    model.load_state_dict(torch_load(parent))
    opt = AlignedAdam(model)
    opt.zero_grad()
    loss = model.loss(torch.from_numpy(batch))
    loss.backward()
    opt.step(lr)
    return loss.item(), {k: v.detach().numpy() for k, v in model.state_dict().items()}


def preflight(root):
    from .model import Config
    from .train import rate

    meta = checked_metadata(root)
    cfg = meta["settings"]
    torch.set_num_threads(cfg["threads"])
    one = root / "preflight"
    require(
        not one.exists() and not (root / "preflight.json").exists(),
        "Keep the previous preflight",
    )
    one.mkdir(mode=0o700)
    t0 = time.perf_counter()
    s = cfg["selection_seeds"][0]
    data = load_file(
        check(root / f"plan-{s}.safetensors", meta["plans"][str(s)]["sha256"])
    )
    small = save_tensors(
        one / f"plan-{s}.safetensors",
        train=data["train"][:1],
        validation=data["validation"][:1],
    )
    report = {"plan_sha256": small, "seed": s, "checks": {}, "workers": {}}
    for family, model in meta["models"].items():
        lr = rate(Config(**model["config"]), 1, cfg["steps"])
        config = one / f"{family}-config.json"
        write(config, dict(model["config"], warmup=0, peak_lr=lr))
        path = check(
            Path("runs") / model["parent"] / "weights.safetensors",
            model["parent_sha256"],
        )
        target, weights = original_update(path, config, data["train"][0], lr)
        checks = report["checks"][family] = {"lr": lr, "initial_loss": target}
        for arm in arms(cfg):
            states = []
            for trainer in ENGINES:
                label = f"{family}-{s}-{arm}-{trainer}"
                info, steps, _ = measure(
                    one, meta, (label, family, s, arm, trainer), True
                )
                row = steps[0]
                require(
                    abs(row["train_loss"] - target) < 1e-6
                    and abs(row["lr"] - lr) < 1e-15,
                    "First loss or schedule differs",
                )
                report["workers"][label] = {**info, **row}
                states.append(load_file(one / label / "first.safetensors"))
            checks[arm] = compare_tensors(*states)
            if arm == "dense":
                checks["vs_untiled"] = compare_tensors(weights, states[0])
                require(
                    checks["vs_untiled"]["values_changed"] == 0, "Dense update changed"
                )
            else:
                checks["vs_dense"] = compare_tensors(weights, states[0])
            require(
                checks[arm]["max_abs"] <= 1e-7,
                "Resolve first-step parity before training",
            )
        if cfg["study"] == "projection-001":
            from .projection_probe import PROBE, run_probe

            check(PROBE, meta["probe_binary"])
            expected = budget(model, "projected", cfg["optimizer"]["tile_rows"])
            worker = one / f"{family}-{s}-projected-python" / "first.safetensors"
            checks["probe"] = run_probe(
                one, family, path, config, data["train"][0], lr, expected, worker
            )
    report["wall_s"] = time.perf_counter() - t0
    seal(root, "preflight", report)
    print("Checked two reference updates and eight one-step workers", flush=True)


def train(root):
    meta = checked_metadata(root)
    pre = sealed(root, "preflight")
    require(
        not (root / "validation-summary.json").exists(), "Training already complete"
    )
    losses, receipts = {}, {}
    for job in workers(meta["settings"]):
        _info, steps, valid = measure(root, meta, job)
        label = job[0]
        if label in pre["workers"]:
            prev = pre["workers"][label]
            control = check(
                root / "preflight" / label / "first.safetensors", prev["first_sha256"]
            )
            comparison = compare_tensors(
                load_file(control), load_file(root / label / "first.safetensors")
            )
            require(
                comparison["values_changed"] == 0
                and steps[0]["train_loss"] == prev["train_loss"],
                "First update differs from preflight",
            )
        receipts[label] = digest(root / (label + "-train.json"))
        losses[label] = valid[-1]["val_loss"]
    summary = {
        "selected": select_seeds(meta["settings"], losses),
        "validation_loss": losses,
        "criterion": f"Final mean validation loss over 192 balanced rows and both trainers, {arms(meta['settings'])[1]} arm only. Lower seed wins a tie.",
        "receipts": receipts,
        "preflight_sha256": digest(root / "preflight.json"),
    }
    seal(root, "validation-summary", summary)
    print("Locked using validation only", summary["selected"], flush=True)


def evaluate(root):
    meta = checked_metadata(root)
    cfg = meta["settings"]
    selection = sealed(root, "validation-summary")
    require(
        selection["selected"] == select_seeds(cfg, selection["validation_loss"]),
        "Selection changed",
    )
    for label in candidates(cfg):
        check(root / (label + "-train.json"), selection["receipts"][label])
    collect(root, meta, candidates(cfg), ("score", "generate"))
    print("Completed all paired evaluations", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mode", choices=("prepare", "preflight", "train", "evaluate"), required=True
    )
    parser.add_argument("--base", type=Path, default=Path("runs/dsir-001"))
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--study", choices=("moment-001", "projection-001"), default="moment-001"
    )
    args = parser.parse_args()
    if not args.output:
        args.output = Path("runs") / args.study
    if args.mode == "prepare":
        prepare(args.output, args.base, args.study == "projection-001")
    else:
        require(
            sealed(args.output, "metadata")["settings"]["study"] == args.study,
            "Wrong optimizer study",
        )
        {"preflight": preflight, "train": train, "evaluate": evaluate}[args.mode](
            args.output
        )


if __name__ == "__main__":
    main()
