"""Export the adapter pilot without weights, model answers, prompts or input IDs."""

import argparse
import gzip
from itertools import product
from pathlib import Path

import numpy as np
from safetensors.numpy import load_file

from .adapter_data import ARITH, RETENTION
from .adapter_design import ENGINES, choose, distinct, require
from .adapter_stats import (
    aliases,
    classify,
    compare_tasks,
    contrasts,
    cuts,
    labels,
    pair_key,
    phases,
    summary,
)
from .adapter_study import ROOT, compare_runs, measure
from .adapter_tables import history, tables, training_metrics
from .benchmark import digest, write
from .calibration_report import load_tool, tasks
from .dsir_data import check, read
from .dsir_report import checked_log, compare, emit, generate, lines, score, write_csv
from .dsir_study import checkpoint, workers
from .moment_study import sealed


def training_phase(root, meta, selected, pre, stream):
    cfg = meta["settings"]
    trained, pairs, curves = {}, {}, {}
    for job in workers(cfg):
        key, f, _, arm, _ = job
        check(root / (key + "-train.json"), selected["training"][key])
        info = measure(root, meta, job)
        if key in pre["workers"]:
            require(
                info["first_sha256"] == pre["workers"][key]["first_sha256"]
                and info["first_loss"] == pre["workers"][key]["first_loss"],
                "First step differs",
            )
        _, *rows, _ = lines(root / (key + "-train.jsonl"))
        for row in rows:
            emit(stream, {"run": key, **row})
        trained[key] = {**info, **training_metrics(cfg, meta["models"][f], arm, rows)}
        curves[key] = [r["train_loss"] for r in rows if "train_loss" in r]
    losses = {k: r["validation_loss"] for k, r in trained.items()}
    require(
        losses == selected["losses"] and choose(cfg, losses) == selected["selected"],
        "Selection changed",
    )
    require(
        distinct(meta, {k: r["weights_sha256"] for k, r in trained.items()})
        == selected["representatives"],
        "Unverified reuse",
    )
    for group in sorted({k.rsplit("-", 1)[0] for k in trained}):
        a, b = (group + "-" + t for t in ENGINES)
        pairs[group] = dict(
            **compare_runs(root, group),
            max_train_loss_abs=max(
                abs(x - y) for x, y in zip(curves[a], curves[b], strict=True)
            ),
            final_validation_abs=abs(losses[a] - losses[b]),
        )
    return trained, pairs


def historical_data(meta):
    cfg = meta["settings"]
    old = read(check(ARITH, meta["arithmetic_sha256"]))
    require(
        old["metadata"]["inputs"]["direct"] == meta["task"],
        "Previous questions changed",
    )
    previous = read(check(RETENTION, meta["prior_report_sha256"]))
    require(
        all(
            previous["metadata"][k] == meta[k]
            for k in ("prompts_sha256", "tokenizer", "evaluation")
        ),
        "Retention inputs differ",
    )
    margins = {}
    for seed, t in product(cfg["selection_seeds"], ENGINES):
        name = f"direct-{seed}-{t}"
        key = "test-" + name
        trace = lines(check(ARITH.parent / (key + ".jsonl"), old["phases"][key]["log"]))
        require(
            [r["index"] for r in trace]
            == list(range(0, cfg["test_rows"], cfg["task_batch"])),
            "Inconsistent previous comparison order",
        )
        margins[name] = [v for r in trace for v in r["margins"]]
        require(len(margins[name]) == cfg["test_rows"], "Mismatched historic task")
    return previous["scoring"], margins


def compare_grid(cfg, lookup, margins, details, outputs, tool):
    grader = load_tool(tool)
    truth = labels(cfg["test_rows"])
    questions = {
        k: tasks(list(zip(v, truth, strict=True)), cfg["question_tokens"])
        for k, v in margins.items()
    }
    records, checks = {}, {}
    for kind, before, after in contrasts(cfg):
        k = pair_key(kind, before, after)
        x = lookup.get(before, before)
        y = lookup[after]
        task = compare_tasks(cfg, margins[x], margins[y])
        language = (
            None
            if kind == "arithmetic-002"
            else compare(details[x], details[y], outputs[x], outputs[y])
        )
        records[k] = {
            "kind": kind,
            "before": before,
            "after": after,
            "same_evaluation": x == y,
            "task": task,
            "language": language,
        }
        checks[k] = {}
        for bank, sl in cuts(cfg).items():
            a, b = questions[x][sl], questions[y][sl]
            verdict = grader({"baseline": a, "candidate": b}, compact=True)
            checks[k][bank] = {
                "passed": verdict["passed"],
                "flags": verdict["flags"],
                "lost": task[bank]["answers"]["lost"],
                "gained": task[bank]["answers"]["gained"],
                "extra_turns": sum(
                    q["turns"] - p["turns"] for p, q in zip(a, b, strict=True)
                ),
            }
    return records, {
        "source_sha256": digest(tool),
        "scope": "Each decision uses one eight-token input and one binary output. Per-bank matched tasks. All eight decisions per group are counted independently here.",
        "results": checks,
    }


def export(root, dest, tool):
    meta = sealed(root, "metadata")
    cfg = meta["settings"]
    selected = sealed(root, "validation-summary")
    check(root / "metadata.json", selected["metadata_sha256"])
    pre = sealed(root, "preflight")
    check(root / "preflight.json", selected["preflight_sha256"])
    previous, margins = historical_data(meta)
    for name, n in (("validation", cfg["validation_rows"]), ("test", cfg["test_rows"])):
        ids = load_file(
            check(
                root / "choices" / f"addition-{name}.safetensors",
                meta["task"][name]["sha256"],
            )
        )["ids"]
        require(
            ids.shape == (n, cfg["question_tokens"] + 3)
            and ids[:, -1].tolist() == labels(n),
            "Wrong arithmetic answers",
        )
    rows = load_file(
        check(root / "test.safetensors", meta["evaluation"]["test"]["sha256"])
    )["ids"]
    prompt = load_file(check(root / "prompts.safetensors", meta["prompts_sha256"]))[
        "ids"
    ]
    require(
        np.array_equal(rows[:, : cfg["prompt_tokens"]], prompt),
        "Different prompt prefix",
    )
    targets = list(dict.fromkeys(selected["representatives"].values()))
    require(
        max(
            (root / f).stat().st_mtime_ns
            for f in ("validation-summary.json", "selection.sha256")
        )
        <= min(
            (root / f"{key}-{phase}-{e}.jsonl").stat().st_mtime_ns
            for key, phase, e in product(
                targets, ("task", "score", "generate"), ENGINES
            )
        ),
        "A holdout measurement predates validation selection",
    )
    dest.mkdir(exist_ok=False, parents=True)
    with (dest / "training.jsonl").open("wb") as stream:
        trained, pairs = training_phase(root, meta, selected, pre, stream)
    scoring, classification, generation, details, outputs = {}, {}, {}, {}, {}
    with (
        (dest / "observations.jsonl").open("wb") as obs,
        (dest / "questions.jsonl").open("wb") as raw,
        (dest / "scores.jsonl.gz").open("wb") as handle,
        gzip.GzipFile(
            filename="", mode="wb", fileobj=handle, mtime=0, compresslevel=6
        ) as scores,
        (dest / "outcomes.jsonl").open("wb") as outcomes,
    ):
        for name in targets:
            sha = digest(checkpoint(root, name, meta))
            for e in ENGINES:
                k = name + "-" + e
                phase, trace = checked_log(root, name + "-task-" + e)
                result, margins[k] = classify(cfg, trace)
                require(
                    phase["input_sha256"] == meta["task"]["test"]["sha256"],
                    "Test bank drift",
                )
                classification[k] = dict(**phase, **result)
                for row in trace:
                    emit(raw, {"run": k, **row})
                scoring[k], details[k] = score(
                    root, meta, name + "-score-" + e, rows, obs, scores
                )
                generation[k], outputs[k] = generate(
                    root, meta, name + "-generate-" + e, rows, obs, outcomes
                )
                require(
                    all(
                        phase[k]["weights_sha256"] == sha
                        for phase in (classification, scoring, generation)
                    ),
                    "Checkpoint changed",
                )
    lookup = aliases(selected)
    comparisons, efficiency = compare_grid(cfg, lookup, margins, details, outputs, tool)
    data = {
        "metadata": meta,
        "preflight": pre,
        "selection": selected,
        "selection_sha256": digest(root / "validation-summary.json"),
        "training": trained,
        "training_pairs": pairs,
        "classification": classification,
        "scoring": scoring,
        "generation": generation,
        "aliases": lookup,
        "comparisons": comparisons,
        "summary": summary(cfg, lookup, margins, scoring),
        "retention": history(cfg, lookup, scoring, previous),
        "total_updates": sum(r["steps"] for r in trained.values()),
    }
    data["totals"] = phases(data)
    data["total_worker_s"] = sum(v["wall_s"] for v in data["totals"].values())
    data["total_cpu_s"] = sum(v["cpu_s"] for v in data["totals"].values())
    write(dest / "efficiency.json", efficiency)
    for name, records in tables(data).items():
        write_csv(dest / name, records)
    data["files"] = {p.name: digest(p) for p in sorted(dest.iterdir())}
    write(dest / "report.json", data)
    print(
        "Exported",
        len(trained),
        "training runs,",
        len(targets),
        "distinct files,",
        len(comparisons),
        "matched contrasts",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=ROOT)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--tool", type=Path, required=True)
    args = parser.parse_args()
    export(args.input, args.output, args.tool)
