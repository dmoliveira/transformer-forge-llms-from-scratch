"""Check the property verification experiment and export aggregate scores and safe logs."""

import argparse
import shutil
from pathlib import Path
from statistics import mean

import numpy as np
from safetensors.numpy import load_file

from .adapt import KEY
from .benchmark import digest, write
from .choice_report import BACKENDS, compare, score
from .download import resolve_run
from .report import read, rows, timing
from .rule_report import paired_interval, training
from .step_study import BLOCK, METHODS, SPLITS

SETS = ("test", "extra")


def evaluation(records, truth, batch, width):
    margins = []
    for r in records:
        if (
            set(r) != {"task", "ms", "index", "margins", "loss"}
            or r["task"] != "ruletaker"
            or r["index"] != len(margins)
            or len(r["margins"]) != batch
        ):
            raise ValueError("Incomplete or unexpected verification record")
        margins.extend(r["margins"])
    values = np.array(margins)
    if (
        len(values) != len(truth)
        or not len(values)
        or len(values) % (2 * BLOCK)
        or not np.array_equal(*np.split(truth, 2))
    ):
        raise ValueError("The two settings must use identical goals and labels")
    out = {
        "inputs": len(values),
        "input_tokens": len(values) * width,
        "outputs": len(values),
        "timing": timing([r["ms"] for r in records]),
    }
    for name, part, labels in zip(SETS, np.split(values, 2), np.split(truth, 2), strict=True):
        result = score(part, labels)
        correct = (part >= 0) == labels
        del result["joint"]
        result.update(
            all_correct=float(100 * correct.reshape(-1, BLOCK).all(axis=1).mean()),
            supported=float(100 * correct[labels].mean()),
            missing=float(100 * correct[~labels].mean()),
        )
        out[name] = result
    if abs(mean(out[s]["loss"] for s in SETS) - mean(v["loss"] for v in records)) > 1e-5:
        raise ValueError("Unexpected binary loss")
    return out, values


def check_restoration(original, compact, final, vocab):
    """The finalized weights must equal the trained model with the other parent rows untouched."""
    if set(original) != set(compact) or set(compact) != set(final):
        raise ValueError("Parameter name mismatch")
    for name, matrix in compact.items():
        expected = matrix
        if name == KEY:
            expected = original[KEY].copy()
            expected[vocab] = matrix
        if not np.isfinite(expected).all() or not np.array_equal(expected, final[name]):
            raise ValueError("Invalid checkpoint restoration")


def report(root, site):
    meta = read(root / "metadata.json")
    cfg = meta["settings"]
    if (
        tuple(cfg["methods"]) != METHODS
        or read(root / "config.json") != meta["config"]
        or meta["group_size"] != BLOCK
    ):
        raise ValueError("Changed configuration")
    source = resolve_run(cfg["initial"]) / "weights.safetensors"
    for filename, expected in [
        (source, meta["initial"]),
        (root / "compact.safetensors", meta["compact"]),
        (root / "vocabulary.safetensors", meta["vocabulary"]),
    ]:
        if digest(filename) != expected:
            raise ValueError("Changed starting point")
    vocab = load_file(root / "vocabulary.safetensors")["ids"]
    original = load_file(source)
    truth = None
    for method in METHODS:
        for split in SPLITS:
            path = root / method / f"ruletaker-{split}.safetensors"
            if digest(path) != meta["inputs"][method][split]["sha256"]:
                raise ValueError("Unexpected task inputs")
            matrix = load_file(path)["ids"]
            if matrix.shape != (meta["inputs"][method][split]["rows"], meta["input_width"] + 3):
                raise ValueError("Wrong prompt size")
            if split == "test":
                labels = matrix[:, -1]
                if not np.isin(labels, [0, 1]).all() or (
                    truth is not None and not np.array_equal(truth, labels)
                ):
                    raise ValueError("Methods saw different targets")
                truth = labels.astype(bool)
    if len(truth) != 2 * BLOCK * cfg["held_out"]:
        raise ValueError("Missing test groups")
    runs, phases, logits, changes, parity = {}, {}, {}, {}, {}
    for seed in cfg["seeds"]:
        previous = None
        for method in METHODS:
            group = f"{method}-{seed}"
            folder = root / group
            if read(folder / "config.json") != meta["config"] or any(
                digest(folder / f"ruletaker-{s}.safetensors") != meta["inputs"][method][s]["sha256"]
                for s in SPLITS
            ):
                raise ValueError("Unexpected trial inputs")
            for engine in BACKENDS:
                key = f"{group}-{engine}"
                final = folder / f"{engine}.safetensors"
                check_restoration(
                    original,
                    load_file(folder / f"{engine}-compact.safetensors"),
                    load_file(final),
                    vocab,
                )
                for phase in ("train", "test"):
                    stem = f"{key}-{phase}"
                    entry = read(root / (stem + ".json"))
                    path = root / (stem + ".jsonl")
                    init = meta["compact"] if phase == "train" else digest(final)
                    if entry["weights"] != init or entry["log"] != digest(path):
                        raise ValueError("Evidence log or checkpoint changed")
                    phases[phase + "-" + key] = entry
                    if phase == "train":
                        train = training(rows(path), cfg, meta["inputs"][method]["validation"]["rows"])
                    else:
                        tested, logits[key] = evaluation(
                            rows(path), truth, cfg["batch"], meta["input_width"]
                        )
                runs[key] = {"train": train, "evaluation": tested}
                if previous:
                    base = f"{previous}-{seed}-{engine}"
                    a, b = logits[base], logits[key]
                    difference = dict(
                        base=base,
                        **compare(a, b),
                        train_factor=train["examples_per_s"] / runs[base]["train"]["examples_per_s"],
                    )
                    for scope, old, new in zip(
                        SETS, np.split((a >= 0) == truth, 2), np.split((b >= 0) == truth, 2), strict=True
                    ):
                        difference[scope] = paired_interval(old, new, group_size=BLOCK)
                    changes[key] = difference
            parity[group] = compare(*(logits[group + "-" + e] for e in BACKENDS))
            previous = method
    folder = site / root.name
    folder.mkdir(parents=True, exist_ok=True)
    for name in phases:
        phase, key = name.split("-", 1)
        shutil.copyfile(root / f"{key}-{phase}.jsonl", folder / f"{name}.jsonl")
    write(
        folder / "report.json",
        {
            "metadata": meta,
            "runs": runs,
            "phases": phases,
            "changes": changes,
            "parity": parity,
            "total_s": sum(v["wall_s"] for v in phases.values()),
        },
    )
    for k, v in runs.items():
        print(k, *(v["evaluation"][s]["accuracy"] for s in SETS))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--site", type=Path, default=Path("docs/studies"))
    args = p.parse_args()
    report(args.folder, args.site)
