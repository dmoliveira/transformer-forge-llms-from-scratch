"""Report a context comparison without exposing statements, inputs, or model weights."""

import argparse
import json
import shutil
from pathlib import Path
from statistics import mean

import numpy as np
from safetensors.numpy import load_file

from .benchmark import digest, write
from .choice_report import compare, score
from .report import read, rows, timing


def paired_interval(ref, candidate, group_size=2):
    """Cluster bootstrap of the change, resampling entire theories or operand groups."""
    if (
        ref.shape != candidate.shape
        or group_size < 1
        or ref.size % group_size
        or ref.size == 0
        or ref.ndim != 1
    ):
        raise ValueError("Expected matching complete groups")
    pairs = (candidate.astype(float) - ref.astype(float)).reshape(-1, group_size).mean(axis=1) * 100
    rng = np.random.default_rng(73)
    samples = rng.choice(pairs, (2000, len(pairs)), replace=True).mean(axis=1)
    return dict(delta_pp=float(pairs.mean()), interval_pp=np.quantile(samples, [0.025, 0.975]).tolist())


def evaluated(data, labels, literal, batch, fits):
    margins = []
    for record in data:
        if (
            set(record) != {"index", "margins", "task", "loss", "ms"}
            or record["task"] != "ruletaker"
            or record["index"] != len(margins)
            or len(record["margins"]) != batch
        ):
            raise ValueError("Invalid decision log")
        margins.extend(record["margins"])
    logits = np.array(margins)
    metrics = score(logits, labels)
    # Each theory has a positive and a negative claim, but these need not be logical opposites.
    for key in ("joint", "ties"):
        del metrics[key]
    if abs(metrics["loss"] - mean(r["loss"] for r in data)) > 1e-5:
        raise ValueError("Loss mismatch")
    correct = (logits >= 0) == labels
    for k, mask in {
        "explicit": literal & labels,
        "other_positive": ~literal & labels,
        "negative": ~labels,
        "visible": fits,
        "cropped": ~fits,
    }.items():
        metrics[k] = dict(
            n=int(mask.sum()),
            correct=int(correct[mask].sum()),
            accuracy=float(correct[mask].mean() * 100) if mask.any() else None,
        )
    metrics["timing"] = timing([v["ms"] for v in data])
    metrics["decisions_per_s"] = len(labels) * 1000 / metrics["timing"]["total_ms"]
    return metrics, logits, correct


def training(data, cfg, expected, task="ruletaker"):
    train = [r for r in data if "train_loss" in r]
    valid = [r for r in data if "val_loss" in r]
    steps = cfg["steps"]
    points = sorted(set(range(0, steps + 1, cfg["eval_every"])) | {steps})
    if (
        any(r["task"] != task for r in data)
        or [r["step"] for r in train] != list(range(1, steps + 1))
        or [r["step"] for r in valid] != points
        or any(r["n"] != expected for r in valid)
        or any(set(r) != {"step", "task", "lr", "train_ms", "train_loss"} for r in train)
        or any(set(r) != {"task", "step", "val_loss", "validation_ms", "correct", "n"} for r in valid)
    ):
        raise ValueError("Missing steps or unexpected training fields")
    timings = timing([r["train_ms"] for r in train])
    return dict(
        train_loss=mean(r["train_loss"] for r in train),
        last25=mean(r["train_loss"] for r in train[-25:]),
        timing=timings,
        validation=valid,
        validation_timing=timing([r["validation_ms"] for r in valid]),
        examples_per_s=steps * cfg["batch"] * 1000 / timings["total_ms"],
    )


def report(root, site):
    meta = read(root / "metadata.json")
    settings = meta["settings"]
    if digest(root / "strata.safetensors") != meta["strata"]:
        raise ValueError("Test strata changed")
    strata = load_file(root / "strata.safetensors")
    literal = strata["literal"].astype(bool)
    lengths = strata["lengths"]
    if lengths.shape != literal.shape or lengths.min() <= 0 or lengths.max() > max(settings["contexts"]):
        raise ValueError("Invalid test lengths")
    histogram = np.bincount(lengths, minlength=max(settings["contexts"]) + 1)
    phases, summary, logits, correct, parity = {}, {}, {}, {}, {}
    previous = None
    full = load_file(root / str(max(settings["contexts"])) / "ruletaker-test.safetensors")["ids"]
    labels = full[:, -1].astype(bool)
    stats = meta["stats"]["test"]
    if (
        len(labels) != stats["n"]
        or labels.shape != literal.shape
        or not np.isclose(100 * (literal == labels).mean(), stats["literal_accuracy"])
        or not np.isin(full[:, -1], [0, 1]).all()
        or np.any(full[:, -3:-1] != full[0, -3:-1])
    ):
        raise ValueError("Test labels or strata changed")
    for width in settings["contexts"]:
        model = meta["models"][str(width)]
        folder = root / str(width)
        fits = lengths <= width
        if int(fits.sum()) != stats["fits"][str(width)]:
            raise ValueError("Inconsistent context coverage")
        if (
            read(folder / "config.json") != model["config"]
            or digest(folder / "parent.safetensors") != model["initial"]
            or digest(folder / "compact.safetensors") != model["compact"]
        ):
            raise ValueError("Model or configuration changed")
        for split, expected in model["inputs"].items():
            if digest(folder / f"ruletaker-{split}.safetensors") != expected:
                raise ValueError("Mismatched inputs")
        test = load_file(folder / "ruletaker-test.safetensors")["ids"]
        if not np.array_equal(test, full[:, -width - 3 :]):
            raise ValueError("Questions changed with context length")
        for backend in ("python", "rust"):
            name = f"{width}-{backend}"
            result = {}
            for kind in ("parent", "train", "test"):
                k = f"{name}-{kind}"
                phase = read(root / (k + ".json"))
                log = root / (k + ".jsonl")
                weights = (
                    folder
                    / {
                        "parent": "parent.safetensors",
                        "test": backend + ".safetensors",
                        "train": "compact.safetensors",
                    }[kind]
                )
                if digest(log) != phase["log"] or digest(weights) != phase["weights"]:
                    raise ValueError("Changed artifact")
                phases[k] = phase
                values = rows(log)
                if kind == "train":
                    result[kind] = training(values, settings, meta["stats"]["validation"]["n"])
                else:
                    result[kind], logits[k], correct[k] = evaluated(
                        values, labels, literal, settings["batch"], fits
                    )
            result["vs_parent"] = paired_interval(correct[name + "-parent"], correct[name + "-test"])
            # Only compare to the full-text retrieval baseline when the model sees the full text too.
            if fits.all():
                result["vs_literal"] = paired_interval(literal == labels, correct[name + "-test"])
            if previous:
                result["vs_previous"] = paired_interval(
                    correct[f"{previous}-{backend}-test"], correct[name + "-test"]
                )
            summary[name] = result
        for phase in ["parent", "test"]:
            parity[f"{width}-{phase}"] = compare(
                logits[f"{width}-python-{phase}"], logits[f"{width}-rust-{phase}"]
            )
        previous = width
    dest = site / root.name
    dest.mkdir(exist_ok=True, parents=True)
    for k in phases:
        shutil.copyfile(root / (k + ".jsonl"), dest / (k + ".jsonl"))
    write(
        dest / "report.json",
        dict(
            metadata=meta,
            runs=summary,
            test_length_counts=histogram.tolist(),
            phases=phases,
            parity=parity,
            total_s=sum(p["wall_s"] for p in phases.values()),
        ),
    )
    print(json.dumps({k: r["test"]["accuracy"] for k, r in summary.items()}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--site", type=Path, default=Path("docs/studies"))
    args = parser.parse_args()
    report(args.folder, args.site)
