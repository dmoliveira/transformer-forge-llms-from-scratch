"""Run the matched, fixed-budget importance resampling experiment."""

import argparse
import hashlib
import json
import os
import platform
import resource
import subprocess
import sys
import time
from itertools import product
from pathlib import Path
from statistics import mean

import numpy as np
import psutil
import torch
from safetensors.numpy import load_file, save_file

from .benchmark import digest, launch, write
from .dsir import digest_array, ordered_plan, select
from .dsir_data import BPE, REPORTS, allocate, check, read, screen, streams
from .tokenizer import REVISION, SHA256, load_tokenizer

CONFIG = Path("configs/dsir-001.json")
BINARY = Path("rust/target/debug/transformer-forge")
ENGINES = ("python", "rust")
SOURCES = [
    CONFIG,
    Path("DSIR_PLAN.md"),
    Path("rust/Cargo.toml"),
    Path("rust/Cargo.lock"),
    *sorted(Path("rust/src").glob("*.rs")),
    *(
        Path("gpt") / (name + ".py")
        for name in (
            "dsir",
            "dsir_data",
            "dsir_study",
            "benchmark",
            "train",
            "model",
            "plan",
            "data",
            "measure",
            "score_windows",
            "tokenizer",
            "rehearsal_study",
            "window_audit",
        )
    ),
]


def source_pins():
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    hashes = {}
    for path in SOURCES:
        content = subprocess.check_output(["git", "show", f"{revision}:{path}"])
        sha = hashlib.sha256(content).hexdigest()
        check(path, sha)
        hashes[str(path)] = sha
    return revision, hashes


def save_tensors(path, **arrays):
    save_file(
        {k: np.ascontiguousarray(v, dtype=np.int64) for k, v in arrays.items()}, path
    )
    path.chmod(0o600)
    return digest(path)


def make_inputs(root, cfg):
    """Fully replayable input selection. No observed model scores are read to choose rows."""
    load_tokenizer(Path("datasets"))
    reports = {name: read(path) for name, path in REPORTS.items()}
    packed, valid, test = streams(cfg, reports)
    held, counts, exclusions, banned = screen(cfg, reports, packed, valid, test)
    data, stats, provenance = allocate(cfg, packed, exclusions, banned)
    candidates = {k: v["candidates"] for k, v in data.items()}
    fit = {k: v["fit"] for k, v in data.items()}
    target = data[cfg["target_source"]]
    profiles, exposure, draws = select(
        candidates, fit, target["target"], target["diagnostic"], cfg
    )
    validation = held["validation"]
    plans = {}
    for seed in cfg["selection_seeds"]:
        slots = set()
        for arm in cfg["arms"]:
            key = f"{seed}-{arm}"
            rows, order = ordered_plan(candidates, draws[key], seed, cfg)
            slots.add(digest_array(order))
            plans[key] = {
                "sha256": save_tensors(
                    root / f"plan-{key}.safetensors", train=rows, validation=validation
                ),
                "source_order_sha256": digest_array(order),
                "exposure": exposure[key],
                "supervised_targets": rows.shape[0] * rows.shape[1] * cfg["context"],
                "steps": rows.shape[0],
            }
        if len(slots) != 1:
            raise ValueError("Unmatched source order")
    evaluation = {}
    for split, rows in held.items():
        evaluation[split] = {
            "sha256": save_tensors(root / f"{split}.safetensors", ids=rows),
            "rows": len(rows),
            "targets": len(rows) * cfg["context"],
        }
    prompts = held["test"][:, : cfg["prompt_tokens"]]
    prompt_sha = save_tensors(root / "prompts.safetensors", ids=prompts)
    provenance_file = root / "provenance.json"
    write(provenance_file, {"documents": provenance, "selections": draws})
    provenance_file.chmod(0o600)
    return {
        "tokenizer": {"sha256": SHA256, "revision": REVISION},
        "screen": counts,
        "datasets": reports["gpt2"]["metadata"]["datasets"],
        "pool": stats,
        "selector": profiles,
        "plans": plans,
        "evaluation": evaluation,
        "prompts_sha256": prompt_sha,
        "provenance_sha256": digest(provenance_file),
        "prior_reports": {k: digest(f) for k, f in REPORTS.items()},
    }


def model_inputs(root, cfg):
    previous = read(REPORTS["previous"])
    models = previous["metadata"]["models"]
    for family in cfg["families"]:
        model = models[family]
        check(REPORTS[family], model["parent_report_sha256"])
        parent = Path("runs") / model["parent"] / "weights.safetensors"
        check(parent, model["parent_sha256"])
        contents = check(
            BPE / f"{family}-config.json", model["config_sha256"]
        ).read_bytes()
        if json.loads(contents) != model["config"]:
            raise ValueError("Unexpected model configuration")
        (root / f"{family}-config.json").write_bytes(contents)
        model.update(
            parameters=sum(p.size for p in load_file(parent).values()),
            weight_bytes=parent.stat().st_size,
        )
        seed = previous["selection"]["selected"][family]["seed"]
        model["previous"] = {}
        for trainer in ENGINES:
            run = f"{family}-{seed}-equal_targets-dropout-{trainer}"
            sha = previous["training"][run]["weights_sha256"]
            check(BPE / run / "weights.safetensors", sha)
            model["previous"][trainer] = {"run": run, "sha256": sha}
    return models


def prepare(root):
    if (
        root.exists()
        or root.is_symlink()
        or not root.resolve().is_relative_to(Path("runs").resolve())
    ):
        raise ValueError("Use a fresh, private runs directory")
    revision, sources = source_pins()
    cfg = read(CONFIG)
    if not torch.backends.mps.is_available():
        raise ValueError("This study requires the configured Apple GPU")
    root.mkdir(mode=0o700, parents=True)
    start = time.perf_counter()
    cpu = time.process_time()
    inputs = make_inputs(root, cfg)
    models = model_inputs(root, cfg)
    processor = subprocess.check_output(
        ["sysctl", "-n", "machdep.cpu.brand_string"], text=True
    ).strip()
    meta = dict(
        settings=cfg,
        **inputs,
        models=models,
        git_revision=revision,
        sources=sources,
        rust_binary=digest(BINARY),
        system=platform.system(),
        os_version=platform.mac_ver()[0],
        processor=processor,
        machine=platform.machine(),
        python=platform.python_version(),
        torch=str(torch.__version__),
        numpy=np.__version__,
        psutil=psutil.__version__,
        rust=subprocess.check_output(["rustc", "--version"], text=True).strip(),
        optimizer={
            "name": "Adam",
            "betas": [0.9, 0.999],
            "epsilon": 1e-8,
            "gradient_clip_norm": 1.0,
            "schedule": "Linear warmup, cosine decay over 192 updates",
            "microbatch": 8,
        },
        timing={
            "rss_interval_ms": 10,
            "clock": "Worker wall time with setup, child user and system CPU time",
            "gpu_peak_bytes": None,
            "scoring_warmup_batches": 1,
            "generation_warmup_batches": 3,
        },
        preparation={
            "wall_s": time.perf_counter() - start,
            "cpu_s": time.process_time() - cpu,
        },
        amendment={
            "requested_candidates": 320,
            "limiting_source": "books",
            "available_after_fit": 262,
            "applied_to_all_sources": cfg["candidates_per_source"],
            "training_workers_before_change": 0,
        },
    )
    write(root / "metadata.json", meta)
    (root / "metadata.sha256").write_text(digest(root / "metadata.json") + "\n")
    print(
        "Prepared",
        len(inputs["plans"]),
        "fixed plans",
        inputs["screen"]["checks"],
        flush=True,
    )


def checked_metadata(root):
    meta = read(
        check(root / "metadata.json", (root / "metadata.sha256").read_text().strip())
    )
    check(BINARY, meta["rust_binary"])
    check(Path("datasets/tokenizer.json"), meta["tokenizer"]["sha256"])
    for path, expected in meta["sources"].items():
        check(Path(path), expected)
    for family, model in meta["models"].items():
        check(root / f"{family}-config.json", model["config_sha256"])
    return meta


def workers(cfg):
    """Rotate arm, family and backend order to spread shared-host timing drift."""
    for idx, seed in enumerate(cfg["selection_seeds"]):
        arms = cfg["arms"]
        order = arms[idx % len(arms) :] + arms[: idx % len(arms)]
        for j, arm in enumerate(order):
            for family in cfg["families"][:: (-1 if (idx + j) % 2 else 1)]:
                direction = -1 if (idx + j + cfg["families"].index(family)) % 2 else 1
                for trainer in ENGINES[::direction]:
                    yield f"{family}-{seed}-{arm}-{trainer}", family, seed, arm, trainer


def timed(command, log):
    """One child at a time. CPU includes process setup, wall clocks also include sampling."""
    if log.exists():
        raise FileExistsError(f"Keep the partial worker log {log}")
    before = resource.getrusage(resource.RUSAGE_CHILDREN)
    stats = launch(command, log)
    after = resource.getrusage(resource.RUSAGE_CHILDREN)
    user, system = after.ru_utime - before.ru_utime, after.ru_stime - before.ru_stime
    return dict(
        **stats,
        user_s=user,
        system_s=system,
        cpu_s=user + system,
        log_sha256=digest(log),
    )


def train(root):
    meta = checked_metadata(root)
    cfg = meta["settings"]
    for key, family, seed, arm, trainer in workers(cfg):
        spec = meta["plans"][f"{seed}-{arm}"]
        plan = check(root / f"plan-{seed}-{arm}.safetensors", spec["sha256"])
        model = meta["models"][family]
        parent = check(
            Path("runs") / model["parent"] / "weights.safetensors",
            model["parent_sha256"],
        )
        dest = root / key
        phase, log = root / (key + "-train.json"), root / (key + "-train.log")
        if phase.exists():
            info = read(phase)
            check(dest / "weights.safetensors", info["weights_sha256"])
            check(dest / "metrics.jsonl", info["metrics_sha256"])
            check(log, info["log_sha256"])
            continue
        if dest.exists():
            raise FileExistsError("Preserve incomplete training: " + key)
        cmd = (
            [sys.executable, "-m", "gpt.train"]
            if trainer == "python"
            else [str(BINARY)]
        )
        cmd += [
            "--config",
            str(root / f"{family}-config.json"),
            "--weights",
            str(parent),
            "--device",
            cfg["device"],
            "--threads",
            str(cfg["threads"]),
            "--seed",
            str(seed),
        ]
        if trainer == "rust":
            cmd.append("train")
        cmd += [
            "--batch-plan",
            str(plan),
            "--step-seed",
            str(seed),
            "--steps",
            str(cfg["steps"]),
            "--micro-batch",
            str(cfg["batch"]),
            "--metrics",
            "--eval-every",
            str(cfg["eval_every"]),
            "--eval-windows",
            str(meta["evaluation"]["validation"]["rows"]),
            "--output",
            str(dest),
        ]
        print("Training", key, flush=True)
        outcome = timed(cmd, log)
        if read(dest / "config.json") != model["config"]:
            raise ValueError("Effective configuration differs")
        outcome.update(
            weights_sha256=digest(dest / "weights.safetensors"),
            metrics_sha256=digest(dest / "metrics.jsonl"),
            plan_sha256=spec["sha256"],
            config_sha256=digest(dest / "config.json"),
            weight_bytes=(dest / "weights.safetensors").stat().st_size,
        )
        write(phase, outcome)
    print("Training complete", flush=True)


def checkpoint(root, name, meta):
    family, label, *_ = name.split("-")
    spec = meta["models"][family]
    if label == "parent":
        return check(
            Path("runs") / spec["parent"] / "weights.safetensors", spec["parent_sha256"]
        )
    if label == "previous":
        old = spec["previous"][name.split("-")[-1]]
        return check(BPE / old["run"] / "weights.safetensors", old["sha256"])
    return check(
        root / name / "weights.safetensors",
        read(root / (name + "-train.json"))["weights_sha256"],
    )


def candidates(cfg):
    return [key for key, *_ in workers(cfg)]


def labels(cfg):
    return [
        family + suffix
        for family in cfg["families"]
        for suffix in ("-parent", "-previous-python", "-previous-rust")
    ] + candidates(cfg)


def collect(root, meta, models, conditions):
    cfg = meta["settings"]
    for idx, label in enumerate(models):
        weight = checkpoint(root, label, meta)
        family = label.split("-")[0]
        for condition in conditions:
            generation = condition == "generate"
            split = "validation" if condition == "validation" else "test"
            if generation:
                inputs = check(root / "prompts.safetensors", meta["prompts_sha256"])
            else:
                inputs = check(
                    root / f"{split}.safetensors", meta["evaluation"][split]["sha256"]
                )
            for engine in ENGINES[:: (-1 if idx % 2 else 1)]:
                key = f"{label}-{condition}-{engine}"
                phase, log = root / (key + ".json"), root / (key + ".jsonl")
                if phase.exists():
                    info = read(phase)
                    check(log, info["log_sha256"])
                    check(weight, info["weights_sha256"])
                    check(inputs, info["input_sha256"])
                    continue
                module = "gpt.measure" if generation else "gpt.score_windows"
                cmd = (
                    [sys.executable, "-m", module]
                    if engine == "python"
                    else [str(BINARY)]
                )
                cmd += [
                    "--config",
                    str(root / f"{family}-config.json"),
                    "--weights",
                    str(weight),
                    "--threads",
                    str(cfg["threads"]),
                ]
                if engine == "rust":
                    cmd += ["--device", "cpu", "bench" if generation else "score"]
                cmd += ["--input", str(inputs), "--batch", str(cfg["batch"])]
                cmd += (
                    [
                        "--greedy",
                        "--kv-cache",
                        "--cpu-clock",
                        "--generate",
                        str(cfg["generated_tokens"]),
                    ]
                    if generation
                    else ["--warmup-rows", str(cfg["batch"])]
                )
                print("Evaluating", key, flush=True)
                result = timed(cmd, log)
                write(
                    phase,
                    dict(
                        **result,
                        weights_sha256=digest(weight),
                        input_sha256=digest(inputs),
                    ),
                )


def validation_choices(losses, cfg):
    selected = {}
    for family in cfg["families"]:
        choices = {}
        for seed in cfg["selection_seeds"]:
            values = [
                losses[f"{family}-{seed}-dsir-{trainer}-validation-{engine}"]
                for trainer, engine in product(ENGINES, repeat=2)
            ]
            if not np.isfinite(values).all():
                raise ValueError("Invalid validation score")
            choices[str(seed)] = mean(values)
        winner = min(cfg["selection_seeds"], key=lambda x: (choices[str(x)], x))
        selected[family] = {"seed": winner, "candidate_loss": choices}
    return selected


def validation_summary(root, meta):
    cfg = meta["settings"]
    n = cfg["validation_per_source"]
    results = {}
    for name in candidates(cfg):
        for engine in ENGINES:
            key = f"{name}-validation-{engine}"
            info = read(root / (key + ".json"))
            path = check(root / (key + ".jsonl"), info["log_sha256"])
            rows = [json.loads(line) for line in path.read_text().splitlines()]
            if [r["warmup"] for r in rows] != [True] + [False] * (
                n * len(cfg["sources"]) // cfg["batch"]
            ):
                raise ValueError("Incomplete validation batches")
            if any(
                r["rows"] != cfg["batch"]
                or len(r["losses"]) != cfg["batch"] * cfg["context"]
                for r in rows
            ):
                raise ValueError("Invalid validation batch size")
            all_losses = [v for row in rows[1:] for v in row["losses"]]
            stride = n * cfg["context"]
            sources = {
                s: mean(all_losses[j * stride : (j + 1) * stride])
                for j, s in enumerate(cfg["sources"])
            }
            results[key] = {
                "loss": mean(sources.values()),
                "sources": sources,
                "log_sha256": info["log_sha256"],
            }
    selected = validation_choices({k: v["loss"] for k, v in results.items()}, cfg)
    return {
        "results": results,
        "selected": selected,
        "criterion": "Lowest raw DSIR validation loss averaged over twelve sources, both trainers and both inference runtimes. Ties choose the smaller seed.",
    }


def validation(root):
    meta = checked_metadata(root)
    path = root / "validation-summary.json"
    if path.exists() or any(root.glob("*-score-*.jsonl")):
        raise FileExistsError("Keep the original selection")
    collect(root, meta, candidates(meta["settings"]), ["validation"])
    summary = validation_summary(root, meta)
    write(path, summary)
    (root / "selection.sha256").write_text(digest(path) + "\n")
    print("Validation selected", summary["selected"], flush=True)


def evaluate(root):
    meta = checked_metadata(root)
    selection = read(
        check(
            root / "validation-summary.json",
            (root / "selection.sha256").read_text().strip(),
        )
    )
    if selection != validation_summary(root, meta):
        raise ValueError("Validation selection changed")
    collect(root, meta, labels(meta["settings"]), ["score", "generate"])
    print("Test and generation complete", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, default=Path("runs/dsir-001"))
    modes = {
        "prepare": prepare,
        "train": train,
        "validation": validation,
        "evaluate": evaluate,
    }
    p.add_argument("--mode", choices=modes, required=True)
    args = p.parse_args()
    os.umask(0o077)
    modes[args.mode](args.output)


if __name__ == "__main__":
    main()
