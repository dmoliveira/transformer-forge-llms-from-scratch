"""Independently reconcile the public rehearsal report with reviewed observations."""

import argparse
import hashlib
import json
import math
import re
from collections import defaultdict
from pathlib import Path
from statistics import mean

from .audit_sources import check


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def timing(values):
    ordered = sorted(values)
    if not ordered or any(not math.isfinite(x) or x <= 0 for x in ordered):
        raise ValueError("Missing or invalid latency")
    return dict(n=len(ordered), mean_ms=mean(ordered), total_ms=sum(ordered),
                **{f"p{p}": ordered[math.ceil(len(ordered) * p / 100) - 1] for p in (50, 95, 99)})


def close(a, b, tolerance=1e-8):
    if not math.isclose(a, b, rel_tol=tolerance, abs_tol=tolerance):
        raise ValueError(f"Different values: {a} and {b}")


def readlines(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def changed(left, right):
    if [r["id"] for r in left] != [r["id"] for r in right]:
        raise ValueError("Different case order")
    return dict(
        lost=sum(a["correct"] and not b["correct"] for a, b in zip(left, right, strict=True)),
        gained=sum(not a["correct"] and b["correct"] for a, b in zip(left, right, strict=True)),
        changed_outputs=sum(a["sha256"] != b["sha256"] for a, b in zip(left, right, strict=True)),
        extra_calls=0, extra_input_tokens=0, extra_output_tokens=0,
    )


def audit(site, raw=None, write_audit=False):
    report = json.loads((site / "report.json").read_text())
    meta, cfg = report["metadata"], report["metadata"]["settings"]
    if cfg["plan_seeds"] != [73, 137] or cfg["arms"] != ["arithmetic", "mixed", "language"]:
        raise ValueError("Unexpected declared batch")
    if len(report["training"]) != 24 or len(report["generation"]) != 52 or len(report["language"]) != 48 or len(report["validation"]) != 20:
        raise ValueError("Incomplete workers")
    if meta["screen"]["test_rows"] != 1536 or report["selection"]["retained"] != 95 or report["selection"]["excluded_exact_29_overlap"] != 1:
        raise ValueError("Missing overlap screening")
    if check(meta["git_revision"], meta["sources"]):
        raise ValueError("Recorded training sources differ")
    if check(meta["selection_revision"], {"gpt/rehearsal_validation.py": meta["selection_source_sha256"]}):
        raise ValueError("Recorded selection source differs")
    for path, key in (
        ("docs/studies/practice-001/report.json", "prior_practice_report_sha256"),
        ("docs/studies/prompt-002/report.json", "prompt_parent_report_sha256"),
        ("docs/studies/scoring-001/report.json", "language_parent_report_sha256"),
    ):
        if digest(Path(path)) != meta[key]:
            raise ValueError("A baseline report changed")
    for seed in cfg["plan_seeds"]:
        for arm, a, l in (("arithmetic", 6400, 0), ("mixed", 3200, 3200), ("language", 0, 6400)):
            plan = meta["plans"][str(seed)]["arms"][arm]
            if (plan["arithmetic_targets"], plan["language_targets"], sum(plan["language_by_source"].values())) != (a, l, l):
                raise ValueError("Mismatched exposure counts")

    training = defaultdict(list)
    for row in readlines(site / "training.jsonl"):
        training[row["run"]].append(row)
    if set(training) != set(report["training"]):
        raise ValueError("Missing training trace")
    for name, item in report["training"].items():
        rows = training[name]
        steps = [r for r in rows if "train_loss" in r]
        valid = [r for r in rows if "val_loss" in r]
        if [r["step"] for r in steps] != list(range(1, 801)) or [r["step"] for r in valid] != [0, 200, 400, 600, 800]:
            raise ValueError("Incomplete optimization trace")
        close(item["first_train_loss"], steps[0]["train_loss"])
        close(item["final_train_loss"], steps[-1]["train_loss"])
        expected = timing([r["train_ms"] for r in steps])
        for key in ("n", "total_ms", "p50", "p95", "p99"):
            close(item["update_latency"][key], expected[key])
        close(item["supervised_targets_per_s"], 1000 * 6400 / expected["total_ms"])
        if item["context_positions"] != 179200:
            raise ValueError("Incorrect context-work count")

    outcomes = defaultdict(list)
    for row in readlines(site / "outcomes.jsonl"):
        if not re.fullmatch("[a-f0-9]{64}", row["sha256"]):
            raise ValueError("Invalid output fingerprint")
        outcomes[row["run"]].append(row)
    if set(outcomes) != set(report["generation"]):
        raise ValueError("Missing generation outcomes")
    for key, item in report["generation"].items():
        rows = outcomes[key]
        if len(rows) != 128 or [r["id"] for r in rows] != list(range(128)):
            raise ValueError("Incomplete generation outcomes")
        for split, span in (("repeated", rows[:64]), ("fresh", rows[64:])):
            expected = item["splits"][split]
            if len(span) != 64 or any(x["split"] != split for x in span):
                raise ValueError("Wrong question split")
            for metric in ("parsed", "correct", "valid_steps", "complete_proof"):
                if sum(r[metric] for r in span) != expected[metric]:
                    raise ValueError("Incorrect aggregate: " + key)
                for group in ("carry", "no_carry"):
                    group_rows = [r for r in span if r["group"] == group]
                    if len(group_rows) != 32 or sum(r[metric] for r in group_rows) != expected["groups"][group][metric]:
                        raise ValueError("Incorrect group aggregate")
        if (item["calls"], item["input_tokens"], item["output_tokens"]) != (128, 3584, 512):
            raise ValueError("Unexpected generation budget")

    observations = defaultdict(list)
    for row in readlines(site / "observations.jsonl"):
        observations[row["run"]].append(row)
    if set(observations) != set(report["generation"]) | set(report["language"]):
        raise ValueError("Missing timing observations")
    for key, item in report["generation"].items():
        rows = observations[key]
        if len(rows) != 16 or [r["index"] for r in rows] != list(range(0, 128, 8)):
            raise ValueError("Incorrect generation batches")
        for metric, field in (("latency", "ms"), ("first_token", "first_ms")):
            expected = timing([r[field] for r in rows])
            for k in ("n", "total_ms", "p50", "p95", "p99"):
                close(item[metric][k], expected[k])
        close(item["cpu_ms"], sum(r["cpu_ms"] for r in rows))
        close(item["output_tokens_per_s"], 1000 * 512 / sum(r["ms"] for r in rows))

    comparisons = report["comparisons"]
    for family in cfg["families"]:
        for engine in ("python", "rust"):
            parent = outcomes[f"{family}-parent-direct-{engine}"]
            for seed in cfg["plan_seeds"]:
                for trainer in ("python", "rust"):
                    control = outcomes[f"{family}-{seed}-arithmetic-{trainer}-direct-{engine}"]
                    for arm in cfg["arms"]:
                        key = f"{family}-{seed}-{arm}-{trainer}-direct-{engine}"
                        for split, (lo, hi) in {"repeated": (0, 64), "fresh": (64, 128)}.items():
                            if comparisons[f"{key}-{split}-vs-parent"] != changed(parent[lo:hi], outcomes[key][lo:hi]):
                                raise ValueError("Parent comparison changed")
                            if comparisons[f"{key}-{split}-vs-arithmetic"] != changed(control[lo:hi], outcomes[key][lo:hi]):
                                raise ValueError("Arithmetic comparison changed")
                for arm in cfg["arms"]:
                    for trainer in ("python", "rust"):
                        left = f"{family}-{seed}-{arm}-{trainer}-direct-python"
                        right = f"{family}-{seed}-{arm}-{trainer}-direct-rust"
                        for split, (lo, hi) in {"repeated": (0, 64), "fresh": (64, 128)}.items():
                            if comparisons[f"{left}-to-rust-{split}"] != changed(outcomes[left][lo:hi], outcomes[right][lo:hi]):
                                raise ValueError("Runtime comparison changed")
                    left = f"{family}-{seed}-{arm}-python-direct-{engine}"
                    right = f"{family}-{seed}-{arm}-rust-direct-{engine}"
                    for split, (lo, hi) in {"repeated": (0, 64), "fresh": (64, 128)}.items():
                        if comparisons[f"{left}-to-rust-trainer-{split}"] != changed(outcomes[left][lo:hi], outcomes[right][lo:hi]):
                            raise ValueError("Trainer comparison changed")

    source_names = meta["source_names"]
    parent_report = json.loads(Path("docs/studies/scoring-001/report.json").read_text())
    for key, item in report["language"].items():
        family, seed, arm, trainer, _, engine = key.split("-")
        if [x["source"] for x in item["sources"]] != source_names or item["tokens"] != 3072:
            raise ValueError("Different language sources")
        profile = parent_report["summary"][family + "-batch-python"]["profile"]
        baseline = parent_report["profiles"][profile]["sources"]
        control = report["language"][f"{family}-{seed}-arithmetic-{trainer}-language-{engine}"]
        for row, reference in zip(item["sources"], control["sources"], strict=True):
            close(row["baseline_loss"], baseline[row["source"]]["loss"])
            close(row["delta"], row["loss"] - row["baseline_loss"])
            close(row["vs_arithmetic_loss"], row["loss"] - reference["loss"])
        close(item["loss"], mean(x["loss"] for x in item["sources"]))
        close(item["delta"], mean(x["delta"] for x in item["sources"]))
        close(item["vs_arithmetic_loss"], item["loss"] - control["loss"])
        times = timing([r["ms"] for r in observations[key]])
        for k in ("n", "total_ms", "p50", "p95", "p99"):
            close(item["latency"][k], times[k])

    for family in cfg["families"]:
        candidates = {}
        for seed in cfg["plan_seeds"]:
            rows = [report["validation"][f"{family}-{seed}-mixed-{trainer}-validation-{engine}"]
                    for trainer in ("python", "rust") for engine in ("python", "rust")]
            for row in rows:
                close(row["loss"], mean(row["sources"].values()))
                if row["observations"] != 95:
                    raise ValueError("Incomplete validation sample")
            candidates[str(seed)] = mean(r["loss"] for r in rows)
            close(candidates[str(seed)], report["selection"]["selected"][family]["candidate_loss"][str(seed)])
        selected = min(cfg["plan_seeds"], key=lambda s: (candidates[str(s)], s))
        if selected != report["selection"]["selected"][family]["seed"]:
            raise ValueError("Selection does not match the predeclared rule")
    close(report["total_training_worker_s"], sum(x["wall_s"] for x in report["training"].values()))
    close(report["total_evaluation_worker_s"], sum(x["wall_s"] for x in report["generation"].values()) + sum(x["wall_s"] for x in report["language"].values()))
    close(report["total_validation_worker_s"], sum(x["wall_s"] for x in report["validation"].values()))
    checks = dict(training_workers=24, training_updates=19200, generation_workers=52,
                  generation_outcomes=6656, language_workers=48, validation_workers=20,
                  language_sources=12, validation_windows=95, raw_verified=False)
    if raw is not None:
        raw_audit(raw, report)
        checks["raw_verified"] = True
    if write_audit:
        write(site / "audit.json", checks)
    print(json.dumps(checks, indent=2))


def raw_audit(root, report):
    import numpy as np
    import torch
    from safetensors.torch import load_file

    from .practice_study import splits, window
    from .rehearsal_study import (
        POOL_DIR,
        PROMPTS,
        SCORING,
        fingerprints,
        language_screen,
        sampled_language,
        source_map,
    )
    from .tokenizer import load_tokenizer

    meta, cfg = report["metadata"], report["metadata"]["settings"]
    raw_meta = json.loads((root / "metadata.json").read_text())
    if raw_meta["sources"] != meta["sources"] or digest(root / "questions.json") != meta["question_sha256"]:
        raise ValueError("Raw metadata changed")
    question_rows = json.loads((root / "questions.json").read_text())
    prior = json.loads((PROMPTS / "questions.json").read_text())
    practice_cfg = json.loads(Path("configs/practice-001.json").read_text())
    train, valid = splits(practice_cfg, prior)
    train_pairs = {tuple(sorted((a, b))) for a, b, _ in train}
    validation_pairs = {tuple(sorted((a, b))) for a, b, _ in valid}
    test_pairs = {tuple(sorted((q["a"], q["b"]))) for q in question_rows}
    if train_pairs & validation_pairs or train_pairs & test_pairs or validation_pairs & test_pairs or len(test_pairs) != 128:
        raise ValueError("Arithmetic splits overlap")
    from collections import Counter

    counts = Counter(a + b for a, b, _ in train)
    constant = min(value for value, count in counts.items() if count == max(counts.values()))
    baseline = report["constant_baseline"]
    if baseline["constant_answer"] != constant or baseline["training_pairs"] != len(train) or baseline["model_calls"] != 0:
        raise ValueError("The constant diagnostic changed")
    for split in ("repeated", "fresh"):
        subset = [q for q in question_rows if q["split"] == split]
        if baseline["splits"][split] != {"n": len(subset), "correct": sum(q["expected"] == constant for q in subset)}:
            raise ValueError("The constant diagnostic does not match the questions")
    manifest = json.loads((POOL_DIR / "manifest.json").read_text())
    names, sources = source_map(manifest)
    pool = np.memmap(POOL_DIR / "train.bin", dtype="<u2", mode="r")
    banned, _ = language_screen()
    tok = load_tokenizer(Path("datasets"))
    allowed = {tuple(window(tok, a, b, practice_cfg)) for a, b, _ in train}
    allowed |= {tuple(window(tok, b, a, practice_cfg)) for a, b, _ in train}
    from .prompt_study import render

    ids = load_file(root / "direct.safetensors")["ids"]
    pad = tok.encode(".").ids
    for row, question in zip(ids, question_rows, strict=True):
        prompt = tok.encode(render("direct", question["a"], question["b"])).ids
        expected = [pad[0]] * (cfg["prompt_tokens"] - len(prompt)) + prompt
        if row.tolist() != expected:
            raise ValueError("The raw prompt input changed")
    for seed in cfg["plan_seeds"]:
        language, starts, rejects = sampled_language(pool, sources, banned, 6400, cfg["language_seeds"][str(seed)])
        if not np.array_equal(starts, np.load(root / f"starts-{seed}.npy")) or rejects != meta["plans"][str(seed)]["rejections"]:
            raise ValueError("Language sample changed")
        plans = {arm: load_file(root / f"plan-{seed}-{arm}.safetensors") for arm in cfg["arms"]}
        for arm, plan in plans.items():
            if digest(root / f"plan-{seed}-{arm}.safetensors") != meta["plans"][str(seed)]["arms"][arm]["sha256"]:
                raise ValueError("Plan digest changed")
            if not torch.equal(plan["validation"], plans["arithmetic"]["validation"]):
                raise ValueError("Validation rows differ")
        arithmetic = plans["arithmetic"]["train"]
        expected_validation = torch.tensor([window(tok, a, b, practice_cfg) for a, b, _ in valid], dtype=torch.int64)
        if not torch.equal(plans["arithmetic"]["validation"], expected_validation):
            raise ValueError("Arithmetic validation changed")
        expected_language = torch.from_numpy(language.reshape(800, 8, 33))
        expected_mixed = torch.stack([arithmetic[:, :4], expected_language[:, :4]], dim=2).reshape(800, 8, 33)
        if not torch.equal(plans["language"]["train"], expected_language) or not torch.equal(plans["mixed"]["train"], expected_mixed):
            raise ValueError("Mixture does not match its paired draws")
        for row in arithmetic.reshape(-1, 33):
            if tuple(row.tolist()) not in allowed:
                raise ValueError("Unexpected arithmetic training example")
        for arm in cfg["arms"]:
            language_starts = starts.reshape(800, 8)
            language_starts = language_starts[:, :4].reshape(-1) if arm == "mixed" else language_starts.reshape(-1)
            counts = np.bincount(sources[language_starts], minlength=len(names))
            if arm == "arithmetic":
                counts *= 0
            if dict(zip(names, counts.tolist(), strict=True)) != meta["plans"][str(seed)]["arms"][arm]["language_by_source"]:
                raise ValueError("Language exposure mismatch")
    validation = np.fromfile(POOL_DIR / "validation.bin", dtype="<u2")[:3168].reshape(96, 33)
    test = load_file(SCORING)["ids"].numpy()
    test_spans = fingerprints(test)
    retained = [row for row in validation if not (fingerprints([row]) & test_spans)]
    if len(retained) != 95 or not np.array_equal(np.stack(retained).astype(np.int64), load_file(root / "validation-language.safetensors")["ids"].numpy()):
        raise ValueError("Validation screen differs")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--site", type=Path, default=Path("docs/studies/rehearsal-001"))
    parser.add_argument("--raw", type=Path)
    parser.add_argument("--write-audit", action="store_true")
    args = parser.parse_args()
    audit(args.site, args.raw, args.write_audit)
