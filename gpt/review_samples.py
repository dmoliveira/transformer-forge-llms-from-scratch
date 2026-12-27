"""Recompute published sampling measurements from numeric records and export one CSV row per run."""

import argparse
import csv
import hashlib
import io
import json
import math
import re
from pathlib import Path
from statistics import mean

from .review_holdouts import close, load_screen, read, verify

SUITES = ("sampling-001", "whole-001")
POLICIES = ("proportional", "balanced", "whole")


def records(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def percentiles(data, expected):
    xs = sorted(data)
    if not xs or any(not math.isfinite(x) or x <= 0 for x in xs):
        raise ValueError("Missing or invalid timing")
    close(len(xs), expected["n"])
    close(sum(xs), expected["total_ms"])
    for p in (50, 95, 99):
        close(xs[math.ceil(p * len(xs) / 100) - 1], expected[f"p{p}"])


def probe(observations):
    if len(observations) != 256 or any(
        r["answer"] != int(i % 2 == 0) or not math.isfinite(r["margin"])
        for i, r in enumerate(observations)
    ):
        raise ValueError("Expected both directions of 128 ordering pairs")
    answers = [int(r["margin"] > 0) for r in observations]
    correct = [pred == r["answer"] for pred, r in zip(answers, observations, strict=True)]
    both = sum(a and b for a, b in zip(correct[::2], correct[1::2], strict=True))
    return answers, sum(correct), both


def inspect_run(directory, run, keep, cfg):
    model, seed, policy, engine = directory.name.split("-")
    logs = {k: records(directory / f"{k}.jsonl") for k in ("metrics", "test", "ordering", "inference")}
    train = run["train"]
    updates = [row for row in logs["metrics"] if "train_loss" in row]
    validation = [row for row in logs["metrics"] if "val_loss" in row]
    if (
        [r["step"] for r in updates] != list(range(1, cfg["steps"] + 1))
        or [r["train_loss"] for r in updates] != train["step_losses"]
        or validation != train["validation"]
        or [r["step"] for r in validation] != list(range(0, cfg["steps"] + 1, cfg["eval_every"]))
    ):
        raise ValueError(f"Incorrect training log for {directory.name}")
    close(mean(r["train_loss"] for r in updates), train["train_loss"])
    measure = [r["train_ms"] for r in updates]
    percentiles(measure, train["all_steps"])
    percentiles(measure[cfg["exclude_first"] :], train["timed"])
    close(1000 * train["timed_targets"] / train["timed"]["total_ms"], train["tokens_per_s"])
    percentiles([r["validation_ms"] for r in validation], train["valid_time"])
    test = verify(logs["test"], keep, run["test"], False)
    percentiles([r["ms"] for r in logs["test"]], run["test"]["pooled"]["latency"])
    decisions, correct, both = probe(logs["ordering"])
    if correct != run["ordering"]["correct"] or both != run["ordering"]["both"]:
        raise ValueError("Incorrect decision total")
    generation = logs["inference"]
    if len(generation) != cfg["requests"] or any(
        set(r) != {"ms", "output_tokens", "output_sha256"}
        or r["output_tokens"] != cfg["generated_tokens"]
        or not re.fullmatch("[0-9a-f]{64}", r["output_sha256"])
        for r in generation
    ):
        raise ValueError("Invalid or unredacted inference log")
    percentiles([r["ms"] for r in generation], run["inference"]["latency"])
    close(run["worker_s"], sum(q["wall_s"] for q in run["phases"].values()))
    summary = dict(
        model=model,
        seed=int(seed),
        policy=policy,
        runtime=engine,
        steps=len(updates),
        training_targets=train["targets"],
        mean_training_loss=train["train_loss"],
        final_validation_loss=validation[-1]["val_loss"],
        test_targets=run["test"]["pooled"]["tokens"],
        test_loss=test["loss"],
        perplexity=math.exp(test["loss"]),
        top1_pct=test["top1"],
        top5_pct=test["top5"],
        ordering_correct=correct,
        ordering_questions=len(decisions),
        predicted_yes=sum(decisions),
        both_correct=both,
        pairs=len(decisions) // 2,
        requests=len(generation),
        input_tokens=cfg["prompt_tokens"] * len(generation),
        output_tokens=sum(r["output_tokens"] for r in generation),
        worker_wall_s=run["worker_s"],
    )
    for phase, meta in run["phases"].items():
        for field in ("peak_rss_mib", "wall_s"):
            summary[f"{phase}_{field}"] = meta[field]
        if phase == "ordering":
            continue
        timing = (
            train["timed"]
            if phase == "train"
            else run["test"]["pooled"]["latency"]
            if phase == "test"
            else run["inference"]["latency"]
        )
        summary[phase + "_tokens_per_s"] = run[phase]["tokens_per_s"]
        for q in ("p50", "p95", "p99"):
            summary[f"{phase}_{q}_ms"] = timing[q]
    return summary, decisions, [r["output_sha256"] for r in generation]


def compare(left, right, entry):
    close(right[0]["test_loss"] - left[0]["test_loss"], entry["loss"])
    for i, k in enumerate(("changed_decisions", "changed_completions"), 1):
        if sum(a != b for a, b in zip(left[i], right[i], strict=True)) != entry[k]:
            raise ValueError(f"Unexpected {k}")


def review(root):
    coverage = read(root / "coverage-001/report.json")
    observations = {}
    for suite, num in zip(SUITES, (24, 12), strict=True):
        directory = root / suite
        study = read(directory / "report.json")
        meta = study["metadata"]
        cfg = meta["settings"]
        keep = load_screen(root, cfg)
        if len(study["runs"]) != num or coverage["settings"] != cfg:
            raise ValueError("Unmatched sampling study")
        if suite == SUITES[1]:
            prior = hashlib.sha256((root / SUITES[0] / "report.json").read_bytes()).hexdigest()
            fingerprint = hashlib.sha256((root / "coverage-001/report.json").read_bytes()).hexdigest()
            if meta["control"]["sha256"] != prior or meta["coverage_sha256"] != fingerprint:
                raise ValueError("Control or coverage record changed")
        for name, spec in meta["plans"].items():
            if spec["sha256"] != coverage["plans"][name]["sha256"]:
                raise ValueError("Plan mismatch")
        order = ["-".join(map(str, t)) for t in meta["order"]]
        if set(order) != set(study["runs"]) or len(order) != num:
            raise ValueError("Incomplete run order")
        for key in order:
            if key in observations or not re.fullmatch(
                r"gpt[12]-(73|137|211)-(balanced|whole|proportional)-(python|rust)", key
            ):
                raise ValueError("Duplicate or unexpected run")
            result = inspect_run(directory / key, study["runs"][key], keep, cfg)
            result[0]["parameters"] = study["parity"][key.rsplit("-", 1)[0]]["weights"]["parameters"]
            observations[key] = result
        for k, entry in study["parity"].items():
            compare(observations[k + "-python"], observations[k + "-rust"], entry)
        for k, entry in study["changes"].items():
            prefix, lang = k.rsplit("-", 1)
            a, b = POLICIES[:2] if suite == SUITES[0] else POLICIES[1:]
            compare(observations[f"{prefix}-{a}-{lang}"], observations[f"{prefix}-{b}-{lang}"], entry)
        close(sum(r["worker_s"] for r in study["runs"].values()), study["total_s"])
    data = []
    for key, (row, _, _) in observations.items():
        model, seed, policy, runtime = key.split("-")
        rank = POLICIES.index(policy)

        def gap(base, row=row):
            return row["test_loss"] - observations[base][0]["test_loss"]

        row["delta_previous_loss"] = (
            gap(f"{model}-{seed}-{POLICIES[rank - 1]}-{runtime}") if rank else ""
        )
        row["delta_python_loss"] = gap(f"{model}-{seed}-{policy}-python") if runtime == "rust" else ""
        data.append(row)
    return sorted(data, key=lambda r: (r["model"], r["seed"], POLICIES.index(r["policy"]), r["runtime"]))


def as_csv(data):
    target = io.StringIO()
    writer = csv.DictWriter(target, fieldnames=list(data[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(data)
    return target.getvalue()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("docs/studies"))
    p.add_argument("--csv", type=Path)
    args = p.parse_args()
    data = review(args.root)
    if args.csv:
        text = as_csv(data)
        if args.csv.exists():
            if args.csv.read_text() != text:
                raise FileExistsError("Preserve previous results with a new filename")
        else:
            args.csv.write_text(text)
    for family in ("gpt1", "gpt2"):
        for runtime in ("python", "rust"):
            for policy in POLICIES:
                scores = [
                    r
                    for r in data
                    if (r["model"], r["runtime"], r["policy"]) == (family, runtime, policy)
                ]
                print(
                    family,
                    runtime,
                    policy,
                    len(scores),
                    "seeds",
                    "loss",
                    round(mean(r["test_loss"] for r in scores), 6),
                    "both",
                    sum(r["both_correct"] for r in scores),
                    "/ 384",
                )
    print(len(data), "verified runs")
