"""Validate a matched training study and report measured device throughput and loss."""

import argparse
import math
from pathlib import Path
import shutil
from statistics import mean, median

import torch
from safetensors.torch import load_file

from .benchmark import digest, write
from .device_study import BACKENDS, CONDITIONS, schedule
from .model import Config, build_model
from .plan import load_plan
from .report import read, rows, timing
from .train import rate


def observations(data, cfg, model):
    train = [r for r in data if "train_loss" in r]
    valid = [r for r in data if "val_loss" in r]
    steps = cfg["steps"]
    points = sorted(set(range(0, steps + 1, cfg["eval_every"])) | {steps})
    if (
        len(train) + len(valid) != len(data)
        or [r["step"] for r in train] != list(range(1, steps + 1))
        or [r["step"] for r in valid] != points
        or any(set(r) != {"step", "train_loss", "train_ms", "lr"} for r in train)
        or any(set(r) != {"step", "val_loss", "validation_ms"} for r in valid)
        or any(not math.isfinite(v) for r in data for v in r.values())
        or any(not math.isclose(r["lr"], rate(model, r["step"], steps), abs_tol=1e-12) for r in train)
    ):
        raise ValueError("Missing observations, changed schedule or invalid fields")
    measured = train[cfg["exclude_first"] :]
    timed = timing([r["train_ms"] for r in measured])
    targets = len(measured) * model.batch_size * model.context
    return dict(
        train_loss=mean(r["train_loss"] for r in train),
        final_train_loss=train[-1]["train_loss"],
        all_steps=timing([r["train_ms"] for r in train]),
        timed=timed,
        validation=valid,
        valid_time=timing([r["validation_ms"] for r in valid]),
        tokens_per_s=targets * 1000 / timed["total_ms"],
        timed_targets=targets,
    )


@torch.inference_mode()
def validate_sources(model, validation, names, final_loss):
    """Rescore final weights using one common reference, outside all timing intervals."""
    model.eval()
    if len(validation) % len(names):
        raise ValueError("Expected equal-size validation strata")
    losses = {}
    for name, sample in zip(names, validation.chunk(len(names)), strict=True):
        losses[name] = model.loss(sample).item()
    discrepancy = abs(mean(losses.values()) - final_loss)
    if not math.isfinite(discrepancy) or discrepancy > 1e-4:
        raise ValueError(f"Disagreement with independent validation scorer of {discrepancy:.8f}")
    return losses


def aggregate(runs):
    rates = [r["tokens_per_s"] for r in runs]
    finals = [r["validation"][-1]["val_loss"] for r in runs]
    return dict(
        rate=median(rates),
        minimum=min(rates),
        maximum=max(rates),
        peak_rss_mib=median(r["peak_rss_mib"] for r in runs),
        loss=median(finals),
        spread=max(finals) - min(finals),
        average_train_loss=median(r["train_loss"] for r in runs),
        median_p50=median(r["timed"]["p50"] for r in runs),
        median_p95=median(r["timed"]["p95"] for r in runs),
        median_p99=median(r["timed"]["p99"] for r in runs),
        by_source={s: median(r["by_source"][s] for r in runs) for s in runs[0]["by_source"]},
    )


def report(root, site):
    meta = read(root / "metadata.json")
    cfg = meta["settings"]
    torch.set_num_threads(cfg["threads"])
    if (
        dict((k, list(v)) for k, v in CONDITIONS.items()) != meta["conditions"]
        or [list(row) for row in schedule(cfg)] != meta["order"]
        or digest(root / "plan.safetensors") != meta["plan"]
    ):
        raise ValueError("Unexpected order or training plan")
    results, summary, logs = {}, {}, {}
    for name, settings in meta["models"].items():
        model = Config(**settings["config"])
        _, validation = load_plan(root / "plan.safetensors", model, cfg["steps"], cfg["eval_windows"])
        reference = build_model(model)
        summary[name] = {}
        for engine in BACKENDS:
            summary[name][engine] = {}
            for variant in CONDITIONS:
                trial_runs = []
                for trial in range(cfg["trials"]):
                    key = f"{name}-{trial}-{variant}-{engine}"
                    path = root / key
                    log = path / "metrics.jsonl"
                    phase = read(root / (key + ".json"))
                    weights = path / "weights.safetensors"
                    if (
                        read(path / "config.json") != settings["config"]
                        or digest(weights) != phase["final"]
                        or digest(log) != phase["log"]
                        or phase["initial"] != settings["initial"]
                        or phase["plan"] != meta["plan"]
                        or set(phase)
                        != {"wall_s", "peak_rss_mib", "rss_samples", "log", "final", "plan", "initial"}
                        or min(phase[k] for k in ("wall_s", "peak_rss_mib", "rss_samples")) <= 0
                    ):
                        raise ValueError(f"Changed files or bad run record in {key}")
                    item = observations(rows(log), cfg, model)
                    reference.load_state_dict(load_file(weights))
                    item["by_source"] = validate_sources(
                        reference, validation, cfg["sources"], item["validation"][-1]["val_loss"]
                    )
                    item.update(phase)
                    results[key] = item
                    logs[key] = log
                    trial_runs.append(item)
                record = aggregate(trial_runs)
                control = summary[name][engine].get("cpu4", record)
                record["factor"] = record["rate"] / control["rate"]
                record["loss_delta"] = record["loss"] - control["loss"]
                summary[name][engine][variant] = record
                print(
                    name,
                    engine,
                    variant,
                    round(record["rate"]),
                    round(record["factor"], 2),
                    round(record["loss"], 6),
                    round(record["peak_rss_mib"]),
                    flush=True,
                )
    dest = site / root.name
    dest.mkdir(parents=True, exist_ok=True)
    for key, path in logs.items():
        shutil.copyfile(path, dest / (key + ".jsonl"))
    write(
        dest / "report.json",
        dict(
            metadata=meta,
            runs=results,
            summary=summary,
            total_s=sum(r["wall_s"] for r in results.values()),
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--site", type=Path, default=Path("docs/studies"))
    args = parser.parse_args()
    report(args.folder, args.site)
