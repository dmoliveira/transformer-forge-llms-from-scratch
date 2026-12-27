"""Compare arithmetic optimizer implementations on matching inputs and budgets."""

import argparse
from pathlib import Path

import numpy as np

from .benchmark import digest, write
from .choice_report import BACKENDS, weight_difference
from .report import read, rows


def match(before, after):
    """Allow only the optimizer implementation, participating code and binary to change."""
    ignored = {"settings", "optimizer", "sources", "binary"}
    comparable = lambda meta: {k: v for k, v in meta.items() if k not in ignored}
    if (comparable(before) != comparable(after)
            or before["optimizer"] != "Adam" or after["optimizer"] != "Aligned Adam"
            or "aligned_adam" in before["settings"]
            or after["settings"] != dict(before["settings"], aligned_adam=True)):
        raise ValueError("Studies do not isolate the Adam implementation")
    for name in ("gpt/model.py", "gpt/train.py", "rust/src/model.rs", "rust/Cargo.lock"):
        if before["sources"][name] != after["sources"][name]:
            raise ValueError(f"Shared source changed in {name}")


def losses(records, steps):
    pairs = [(row["step"], row["train_loss"]) for row in records if "train_loss" in row]
    values = np.array([loss for _, loss in pairs])
    if [step for step, _ in pairs] != list(range(1, steps + 1)) or not np.isfinite(values).all():
        raise ValueError("Invalid training history")
    return values


def differences(paths, series):
    delta = np.abs(series[0] - series[1])
    significant = np.flatnonzero(delta > 1e-4)
    return dict(
        weights=weight_difference(*paths),
        peak_loss_gap=float(delta.max()),
        gap_every_15=[float(delta[start:start + 15].max()) for start in range(0, len(delta), 15)],
        first_above_0_0001=int(significant[0]) + 1 if len(significant) else None,
    )


def comparison(root, data):
    """Check all local files against the audited arithmetic report before comparing."""
    meta = data["metadata"]
    cfg = meta["settings"]
    if read(root / "metadata.json") != meta:
        raise ValueError("Summary belongs to another experiment")
    compared = {}
    for method in cfg["methods"]:
        for seed in cfg["seeds"]:
            pair = f"{method}-{seed}"
            paths, series = [], []
            for engine in BACKENDS:
                key = pair + "-" + engine
                path = root / (key + ".safetensors")
                paths.append(path)
                for phase in ("train", "test"):
                    worker = phase + "-" + key
                    file = root / (worker + ".jsonl")
                    summary = data["phases"][worker]
                    if read(root / (worker + ".json")) != summary or digest(file) != summary["log"]:
                        raise ValueError("Changed observation log")
                    if phase == "train":
                        series.append(losses(rows(file), cfg["steps"]))
                    elif digest(path) != summary["weights"]:
                        raise ValueError("Changed checkpoint")
            compared[pair] = dict(**differences(paths, series), **data["parity"][pair])
    return compared


def report(before, after, site):
    studies = [site / run.name / "report.json" for run in (before, after)]
    a, b = map(read, studies)
    match(a["metadata"], b["metadata"])
    changes = {}
    for key, previous in a["runs"].items():
        current = b["runs"][key]
        changes[key] = dict(
            train_factor=current["train"]["examples_per_s"] / previous["train"]["examples_per_s"],
            **{split: current["evaluation"][split]["accuracy"] - previous["evaluation"][split]["accuracy"]
               for split in ("test", "larger")}
        )
    results = {
        "baseline": comparison(before, a),
        "candidate": comparison(after, b),
        "changes": changes,
        "summaries": {run.name: digest(path)
                      for run, path in zip((before, after), studies, strict=True)},
    }
    write(site / "arithmetic-comparison.json", results)
    for side in ("baseline", "candidate"):
        pairs = results[side].values()
        print(side, "different decisions", sum(r["changed"] for r in pairs),
              "different parameters", sum(r["weights"]["changed"] for r in pairs),
              "maximum loss gap", max(r["peak_loss_gap"] for r in pairs))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("before", type=Path)
    parser.add_argument("after", type=Path)
    parser.add_argument("--site", type=Path, default=Path("docs/studies"))
    args = parser.parse_args()
    report(args.before, args.after, args.site)
