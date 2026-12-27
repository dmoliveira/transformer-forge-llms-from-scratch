"""Audit arithmetic comparison logs. Publish only measurements, input hashes and configuration."""

import argparse
import shutil
from pathlib import Path
from statistics import mean

import numpy as np
from safetensors.numpy import load_file

from .arithmetic_study import METHODS, SPLITS
from .benchmark import digest, write
from .choice_report import BACKENDS, compare, score
from .report import read, rows, timing
from .rule_report import paired_interval, training


def evaluated(records, labels, normalized, batch):
    margins = []
    for item in records:
        if (
            set(item) != {"task", "index", "ms", "margins", "loss"}
            or item["task"] != "addition"
            or item["index"] != len(margins)
            or len(item["margins"]) != batch
        ):
            raise ValueError("Inconsistent arithmetic observations")
        margins.extend(item["margins"])
    duration = timing([row["ms"] for row in records])
    direct = np.array(margins)
    if normalized:
        # The task guarantees no ties between the true sum and the threshold.
        # Mirror the yes/no scores, never the ground truth, for the second question.
        logits = np.column_stack((direct, -direct)).reshape(-1)
    else:
        logits = direct
    if len(labels) != len(logits) or len(labels) % 16:
        raise ValueError("Expected complete operand groups for two test sets")
    sets = {}
    for name, subset, expected in zip(
        ("test", "larger"), np.split(logits, 2), np.split(labels, 2), strict=True
    ):
        result = score(subset, expected)
        correct = (subset >= 0) == expected
        result["all_eight"] = int(correct.reshape(-1, 8).all(axis=1).sum())
        result["one_away"] = float(100 * correct.reshape(-1, 8)[:, 2:6].mean())
        result["two_away"] = float(100 * correct.reshape(-1, 8)[:, [0, 1, 6, 7]].mean())
        # Joint scoring is not a separate strategy here.
        del result["joint"]
        sets[name] = result
    if abs(mean(s["loss"] for s in sets.values()) - mean(v["loss"] for v in records)) > 1e-5:
        raise ValueError("Reported test loss does not match margins")
    return dict(
        **sets,
        timing=duration,
        inputs=len(direct),
        input_tokens=len(direct) * 8,
        outputs=len(logits),
        prompts_per_s=1000 * len(direct) / duration["total_ms"],
    ), logits


def report(root, site):
    meta = read(root / "metadata.json")
    cfg = meta["settings"]
    if tuple(cfg["methods"]) != METHODS or read(root / "config.json") != meta["config"]:
        raise ValueError("Unexpected model settings")
    if digest(root / "magnitude.safetensors") != meta["numeric"]:
        raise ValueError("Changed magnitude weights")
    for split, signature in meta["original"].items():
        if digest(root / f"{split}.safetensors") != signature:
            raise ValueError("Original questions changed")
    truth = np.concatenate(
        [load_file(root / f"{s}.safetensors")["ids"][:, -1] for s in ("test", "larger")]
    )
    for method in METHODS:
        for split in SPLITS:
            path = root / method / f"addition-{split}.safetensors"
            if digest(path) != meta["inputs"][method][split]["sha256"]:
                raise ValueError("Task inputs changed")
        actual = load_file(root / method / "addition-test.safetensors")["ids"][:, -1]
        if not np.array_equal(actual, truth if method == "direct" else truth[::2]):
            raise ValueError("Task labels changed")
    runs, phases, parity, logits, changes = {}, {}, {}, {}, {}
    for seed in cfg["seeds"]:
        previous = None
        for method in METHODS:
            for engine in BACKENDS:
                key = f"{method}-{seed}-{engine}"
                for phase in ("train", "test"):
                    name = phase + "-" + key
                    entry = read(root / f"{name}.json")
                    log = root / f"{name}.jsonl"
                    expected = meta["numeric" if method in ("magnitude", "wider") else "initial"]
                    if phase == "test":
                        expected = digest(root / f"{key}.safetensors")
                    if digest(log) != entry["log"] or expected != entry["weights"]:
                        raise ValueError("Unexpected input weights or measurement log")
                    phases[name] = entry
                    if phase == "train":
                        train = training(
                            rows(log), cfg, meta["inputs"][method]["validation"]["rows"], "addition"
                        )
                    else:
                        tested, logits[key] = evaluated(
                            rows(log), truth, method != "direct", cfg["batch"]
                        )
                runs[key] = dict(train=train, evaluation=tested)
                if previous:
                    base = f"{previous}-{seed}-{engine}"
                    a, b = logits[base], logits[key]
                    diff = dict(
                        base=base,
                        **compare(a, b),
                        train_factor=train["examples_per_s"] / runs[base]["train"]["examples_per_s"],
                    )
                    for section, old, new in zip(
                        ("test", "larger"),
                        np.split((a >= 0) == truth, 2),
                        np.split((b >= 0) == truth, 2),
                        strict=True,
                    ):
                        diff[section] = paired_interval(old, new, group_size=8)
                    changes[key] = diff
            parity[f"{method}-{seed}"] = compare(*(logits[f"{method}-{seed}-{b}"] for b in BACKENDS))
            previous = method
    dest = site / root.name
    dest.mkdir(parents=True, exist_ok=True)
    for name in phases:
        shutil.copyfile(root / f"{name}.jsonl", dest / f"{name}.jsonl")
    write(
        dest / "report.json",
        dict(
            metadata=meta,
            runs=runs,
            phases=phases,
            parity=parity,
            changes=changes,
            total_s=sum(p["wall_s"] for p in phases.values()),
        ),
    )
    for name, result in runs.items():
        print(name, *(result["evaluation"][s]["accuracy"] for s in ("test", "larger")))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--site", type=Path, default=Path("docs/studies"))
    args = parser.parse_args()
    report(args.folder, args.site)
