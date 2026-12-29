"""Export optimizer resources, all training/validation rows and matched evaluation evidence."""

import argparse
import gzip
import json
import os
from itertools import product
from pathlib import Path
from statistics import mean

import numpy as np
from safetensors.numpy import load_file

from .benchmark import digest, write
from .bpe_efficiency import task_rows
from .calibration_report import load_tool
from .dsir_data import check, read
from .dsir_logits import replay
from .dsir_report import compare, csv_tables, emit, generate, score, write_csv
from .dsir_study import candidates, workers
from .moment_design import (
    ENGINES,
    arms,
    budget,
    contrasts,
    history_keys,
    history_record,
    original_name,
    pair_key,
    require,
    select_seeds,
    summarize,
)
from .moment_study import (
    MOMENT_REPORT,
    PREVIOUS,
    ROOT,
    compare_tensors,
    measure,
    sealed,
)
from .projection_design import FIELDS, diagnose, validation_pairs
from .report import timing


def training_phase(root, meta, selection, stream):
    cfg = meta["settings"]
    training = {}
    curves = {}
    losses = {}
    for job in workers(cfg):
        label, family, seed, arm, _trainer = job
        check(root / (label + "-train.json"), selection["receipts"][label])
        info, steps, valid = measure(root, meta, job)
        plan = meta["plans"][str(seed)]
        groups = np.asarray(plan["source_order"])
        trace = [
            json.loads(x)
            for x in (root / label / "metrics.jsonl").read_text().splitlines()
        ]
        for row in trace:
            cols = set(row)
            expected = {"step", "window_losses"}
            if "val_loss" in row:
                expected.update(["val_loss", "validation_ms"])
            else:
                expected.update(
                    [
                        "lr",
                        "train_loss",
                        "train_ms",
                        "optimizer_ms",
                        "optimizer_cpu_ms",
                        "state_bytes",
                        "table_second_bytes",
                    ]
                )
                if "train_cpu_ms" in row:
                    expected.add("train_cpu_ms")
                if arm == "projected":
                    expected.update(FIELDS)
            require(cols == expected, "Unexpected training field")
            emit(stream, dict(run=label, **row))
        train_rows = np.asarray([r["window_losses"] for r in steps]).reshape(-1)
        valid_rows = np.asarray([r["window_losses"] for r in valid])
        source = {}
        for i, s in enumerate(cfg["sources"]):
            n = cfg["validation_per_source"]
            by_train = train_rows[groups == i]
            source[s] = {
                "train_windows": len(by_train),
                "train_loss": float(by_train.mean()),
                "validation": [
                    float(x.mean()) for x in valid_rows[:, i * n : (i + 1) * n]
                ],
            }
        estimates = budget(meta["models"][family], arm, cfg["optimizer"]["tile_rows"])
        step_losses = [r["train_loss"] for r in steps]
        curves[label] = step_losses
        losses[label] = valid[-1]["val_loss"]
        clock = timing([v["train_ms"] for v in steps])
        training[label] = dict(
            **info,
            **estimates,
            steps=len(steps),
            supervised_targets=plan["supervised_targets"],
            mean_loss=mean(step_losses),
            first_loss=step_losses[0],
            final_loss=step_losses[-1],
            last_25=mean(step_losses[-25:]),
            validation=[
                {k: v for k, v in row.items() if k != "window_losses"} for row in valid
            ],
            latency=clock,
            validation_latency=timing([r["validation_ms"] for r in valid]),
            optimizer_latency=timing([r["optimizer_ms"] for r in steps]),
            optimizer_cpu=timing([r["optimizer_cpu_ms"] for r in steps]),
            steady_optimizer_cpu=timing([r["optimizer_cpu_ms"] for r in steps[1:]]),
            first_optimizer_ms=steps[0]["optimizer_ms"],
            targets_per_s=1000 * plan["supervised_targets"] / clock["total_ms"],
            sources=source,
        )
        if cfg["study"] == "projection-001":
            training[label]["projection_diagnostics"] = diagnose(
                arm, steps, valid, estimates
            )
    require(
        losses == selection["validation_loss"]
        and selection["selected"] == select_seeds(cfg, losses),
        "Selected validation draw differs",
    )
    pairs = {}
    for family, seed, arm in product(
        cfg["families"], cfg["selection_seeds"], arms(cfg)
    ):
        key = f"{family}-{seed}-{arm}"
        a, b = [f"{key}-{t}" for t in ENGINES]
        pairs[key] = {
            "first": compare_tensors(
                *(load_file(root / k / "first.safetensors") for k in (a, b))
            ),
            "final": compare_tensors(
                *(load_file(root / k / "weights.safetensors") for k in (a, b))
            ),
            "max_update_loss_abs": max(
                abs(x - y) for x, y in zip(curves[a], curves[b], strict=True)
            ),
            "final_validation_abs": abs(losses[a] - losses[b]),
        }
    return training, pairs


def efficiency(tool, results, details):
    evaluator = load_tool(tool)
    tasks = {
        key: task_rows(
            [
                {"index": i, "last_top1": bool(row[-1])}
                for i, row in enumerate(values[1])
            ]
        )
        for key, values in details.items()
    }
    entries = {}
    for k, row in results.items():
        a, b = tasks[row["before"]], tasks[row["after"]]
        verdict = evaluator({"baseline": a, "candidate": b}, compact=True)
        entries[k] = {
            "passed": verdict["passed"],
            "flags": verdict["flags"],
            "lost": sum(
                x["passed"] and not y["passed"] for x, y in zip(a, b, strict=True)
            ),
            "gained": sum(
                not x["passed"] and y["passed"] for x, y in zip(a, b, strict=True)
            ),
            "extra_turns": sum(
                y["turns"] - x["turns"] for x, y in zip(a, b, strict=True)
            ),
        }
    return {
        "source_sha256": digest(tool),
        "scope": "One pass per 32-token window, scored on its final prediction. All 576 windows are paired. The main loss covers all 18,432 test targets.",
        "results": entries,
    }


def history(base, meta, rows, details, outputs):
    """Reopen historical ranks privately. Historical workers never enter the time totals."""
    if meta["settings"]["study"] == "projection-001":
        previous = read(check(MOMENT_REPORT, meta["moment_report_sha256"]))
        require(
            previous["metadata"]["plans"] == meta["plans"],
            "Expected matching control plans",
        )
    else:
        previous = read(check(PREVIOUS, meta["prior_report_sha256"]))
    old = previous["metadata"]
    for k in ("evaluation", "prompts_sha256", "tokenizer"):
        require(meta[k] == old[k], "Wrong historical inputs")
    scoring = {}
    with open(os.devnull, "wb") as discard:
        for key in history_keys(meta["settings"]):
            old_key = original_name(key)
            label, engine = old_key.rsplit("-", 1)
            r, details[key] = score(base, old, f"{label}-score-{engine}", rows, discard)
            g, outputs[key] = generate(
                base, old, f"{label}-generate-{engine}", rows, discard, discard
            )
            require(
                r == previous["scoring"][old_key]
                and g == previous["generation"][old_key],
                "Historical scores differ",
            )
            scoring[key] = r
    return scoring


def tables(data):
    result = csv_tables(data)
    for row in result["training.csv"]:
        values = data["training"][row["run"]]
        row.update(
            {
                k: values[k]
                for k in (
                    "state_bytes",
                    "table_second_bytes",
                    "first_bytes",
                    "other_second_bytes",
                    "table_square_bytes",
                    "reconstruction_tile_bytes",
                    "first_optimizer_ms",
                )
            }
        )
        for clock in ("optimizer_latency", "optimizer_cpu", "steady_optimizer_cpu"):
            for metric in ("p50", "p95", "p99", "total_ms"):
                row[f"{clock}_{metric}"] = values[clock][metric]
    result["source-training.csv"] = [
        {
            "run": label,
            "source": name,
            "windows": item["train_windows"],
            "train_loss": item["train_loss"],
            **{
                f"validation_{row['step']}": loss
                for row, loss in zip(run["validation"], item["validation"], strict=True)
            },
        }
        for label, run in data["training"].items()
        for name, item in run["sources"].items()
    ]
    result["contrasts.csv"] = list(data["comparisons"].values())
    if data["metadata"]["settings"]["study"] == "projection-001":
        result["validation-change.csv"] = data["validation_comparisons"]
        result["time-budget.csv"] = [
            {"run": run, **cut}
            for run, r in data["training"].items()
            for cut in r["projection_diagnostics"]["budget"]
        ]
        result["refresh.csv"] = [
            {"run": run, "step": row["step"], "captured_energy": row["fraction"]}
            for run, r in data["training"].items()
            for row in r["projection_diagnostics"].get("captures", [])
        ]
        result["phase-timing.csv"] = [
            {"run": run, "phase": phase, "clock": key, **clock}
            for run, r in data["training"].items()
            for phase in ("scheduled", "ordinary", "svd")
            for key, clock in r["projection_diagnostics"].get(phase, {}).items()
        ]
        for row in result["training.csv"]:
            values = data["training"][row["run"]]
            row.update(
                {
                    k: values.get(k, default)
                    for k, default in (
                        ("table_gradient_bytes", values["table_square_bytes"]),
                        ("table_first_bytes", values["table_second_bytes"]),
                        ("svd_output_bytes", 0),
                        ("basis_bytes", 0),
                    )
                }
            )
            row["update_cpu_ms"] = values["projection_diagnostics"]["training_cpu"][
                "total_ms"
            ]
    return result


def export(root, base, logits, dest, tool):
    meta = sealed(root, "metadata")
    cfg = meta["settings"]
    selection = sealed(root, "validation-summary")
    lock = (root / "validation-summary.json").stat().st_mtime_ns
    require(
        (root / "preflight.json").stat().st_mtime_ns
        < min(f.stat().st_mtime_ns for f in root.glob("*-train.log"))
        and max(f.stat().st_mtime_ns for f in root.glob("*-train.json"))
        < lock
        < min(
            f.stat().st_mtime_ns
            for suffix in ("score", "generate")
            for f in root.glob("*-" + suffix + "-*.jsonl")
        ),
        "Invalid selection timing",
    )
    check(root / "preflight.json", selection["preflight_sha256"])
    pre = sealed(root, "preflight")
    numeric = read(logits / "logits.json")
    replay(root, logits, numeric)
    rows = load_file(
        check(root / "test.safetensors", meta["evaluation"]["test"]["sha256"])
    )["ids"]
    prompts = load_file(check(root / "prompts.safetensors", meta["prompts_sha256"]))[
        "ids"
    ]
    require(np.array_equal(rows[:, : cfg["prompt_tokens"]], prompts), "Prompts differ")
    dest.mkdir(parents=True, exist_ok=False)
    with (dest / "training.jsonl").open("wb") as stream:
        training, pairs = training_phase(root, meta, selection, stream)
    scoring, generation, details, outputs = {}, {}, {}, {}
    with (
        (dest / "observations.jsonl").open("wb") as obs,
        (dest / "scores.jsonl.gz").open("wb") as handle,
        gzip.GzipFile(
            filename="", mode="wb", fileobj=handle, mtime=0, compresslevel=6
        ) as scores,
        (dest / "outcomes.jsonl").open("wb") as outcomes,
    ):
        for label in candidates(cfg):
            for engine in ENGINES:
                key = f"{label}-{engine}"
                scoring[key], details[key] = score(
                    root, meta, f"{label}-score-{engine}", rows, obs, scores
                )
                generation[key], outputs[key] = generate(
                    root, meta, f"{label}-generate-{engine}", rows, obs, outcomes
                )
                require(
                    all(
                        item[key]["weights_sha256"] == training[label]["weights_sha256"]
                        for item in (scoring, generation)
                    ),
                    "Weight mismatch",
                )
    old = history(base, meta, rows, details, outputs)
    results = {
        pair_key(kind, a, b): dict(
            kind=kind,
            before=a,
            after=b,
            **compare(details[a], details[b], outputs[a], outputs[b]),
        )
        for kind, a, b in contrasts(cfg)
    }
    charges = efficiency(tool, results, details)
    phases = {"training": training, "scoring": scoring, "generation": generation}
    totals = {
        stage: {
            "workers": len(records),
            "wall_s": sum(r["wall_s"] for r in records.values()),
            "cpu_s": sum(r["cpu_s"] for r in records.values()),
            "peak_rss_mib": max(r["peak_rss_mib"] for r in records.values()),
        }
        for stage, records in phases.items()
    }
    data = dict(
        metadata=meta,
        **phases,
        selection=selection,
        selection_sha256=digest(root / "validation-summary.json"),
        preflight=pre,
        training_pairs=pairs,
        comparisons=results,
        summary=summarize(meta, training, scoring | old),
        history=history_record(cfg, old),
        totals=totals,
        total_updates=sum(r["steps"] for r in training.values()),
        total_worker_s=sum(r["wall_s"] for r in totals.values()),
        total_cpu_s=sum(r["cpu_s"] for r in totals.values()),
        logits=numeric,
    )
    if cfg["study"] == "projection-001":
        data["validation_comparisons"] = validation_pairs(
            training, read(MOMENT_REPORT)["training"]
        )
    write(dest / "efficiency.json", charges)
    write(dest / "logits.json", numeric)
    for name, records in tables(data).items():
        write_csv(dest / name, records)
    data["files"] = {p.name: digest(p) for p in sorted(dest.iterdir())}
    write(dest / "report.json", data)
    print(
        "Exported",
        len(training),
        "training runs and",
        len(results),
        "matched comparisons",
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, default=ROOT)
    p.add_argument("--base", type=Path, default=Path("runs/dsir-001"))
    p.add_argument("--logits", type=Path, default=Path("runs/moment-001-logits"))
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--tool", type=Path, required=True)
    args = p.parse_args()
    export(args.input, args.base, args.logits, args.output, args.tool)
