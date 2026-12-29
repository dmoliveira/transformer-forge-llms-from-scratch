"""Review predictions and export numerical calibration evidence without prompts or weights."""

import argparse
import csv
import hashlib
import importlib.util
import json
import math
import struct
from itertools import product
from pathlib import Path
from statistics import mean

from .calibration import fit, read_margins
from .calibration_data import REPORT, checked, read, sha
from .calibration_stats import (
    compare_answers,
    direction_check,
    evaluate,
    paired_indices,
    primary,
)
from .calibration_study import extract, inputs, labels, sealed, store


def timing(samples):
    if not samples or not all(0 < x < math.inf for x in samples):
        raise ValueError("Invalid time observation")
    ordered = sorted(samples)
    return {
        "n": len(samples),
        "total_ms": sum(samples),
        "mean_ms": mean(samples),
        **{
            f"p{p}": ordered[math.ceil(p * len(samples) / 100) - 1]
            for p in (50, 95, 99)
        },
    }


def write_csv(path, rows):
    with path.open("x", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def emit(stream, **row):
    print(json.dumps(row, allow_nan=False, separators=(",", ":")), file=stream)


def load_tool(tool):
    spec = importlib.util.spec_from_file_location("efficiency", tool)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.compare_results


def tasks(rows, width):
    return [
        {
            "task_id": str(i),
            "passed": (m >= 0) == bool(y),
            "turns": 1,
            "prompt_tokens": width,
            "completion_tokens": 1,
            "cached_prompt_tokens": 0,
            "session_prompts": [[[width, 0]]],
        }
        for i, (m, y) in enumerate(rows)
    ]


def contrasts(cfg):
    for w, model in labels(cfg):
        label = f"{w}-{model}"
        yield label + "-runtime", label + "-python", label + "-rust"
        for e in cfg["engines"]:
            key = f"{label}-{e}"
            yield key + "-temperature", key, key
            if model == "rust":
                yield key + "-trainer", f"{w}-python-{e}", key
            if model != "parent":
                yield key + "-adaptation", f"{w}-parent-{e}", key
            i = cfg["widths"].index(int(w))
            if i:
                yield key + "-context", f"{cfg['widths'][i - 1]}-{model}-{e}", key


def compare(cfg, test, results, tool):
    comparisons, checks = {}, {}
    evaluator = load_tool(tool)
    for key, a, b in contrasts(cfg):
        scaled = key.endswith("-temperature")
        x = test[a]
        y = test[b]
        if scaled:
            beta = results[b]["inverse"]
            y = [(m * beta, t) for m, t in y]
        before = results[a]["test"]["raw"]
        after = results[b]["test"]["scaled" if scaled else "raw"]
        matches = compare_answers(x, y)
        comparisons[key] = {
            "before": a,
            "after": b,
            "scaled": scaled,
            **matches,
            **{
                name + "_delta": after[name] - before[name]
                for name in ("nll", "brier", "accuracy", "ece")
            },
        }
        row = evaluator(
            {
                "baseline": tasks(x, int(a.split("-")[0])),
                "candidate": tasks(y, int(b.split("-")[0])),
            },
            compact=True,
        )
        checks[key] = {
            "passed": row["passed"],
            "flags": row["flags"],
            **matches["questions"],
        }
    return comparisons, {
        "source_sha256": sha(tool),
        "scope": "One independent yes/no evaluation per question. Prompt tokens include padding. Calibration reuses one vector of frozen margins. Each longer context comparison changes the number of input positions.",
        "results": checks,
    }


def receipt(root, key):
    info = read(root / (key + ".json"))
    log = checked(root / (key + ".jsonl"), info["log_sha256"])
    return info, log


def summarize_worker(info, samples, n):
    times = timing(samples)
    return dict(**info, latency=times, questions_per_s=1000 * n / times["total_ms"])


def locked_fits(root, meta, table, workers):
    cfg = meta["settings"]
    lock = root / "temperatures.json"
    if max(
        f.stat().st_mtime_ns for f in root.glob("fit-*.jsonl")
    ) >= lock.stat().st_mtime_ns or lock.stat().st_mtime_ns >= min(
        f.stat().st_mtime_ns for f in root.glob("test-*.jsonl")
    ):
        raise ValueError(
            "Fitting must finish before the lock, then test inference can start"
        )
    for w, model in labels(cfg):
        base = w + "-" + model
        row = table[base]
        source = checked(root / f"calibration-{base}-python.tsv", row["margins_sha256"])
        score, steps = fit(
            read_margins(source), *cfg["inverse_temperature"], cfg["bisection_steps"]
        )
        if row["inverse"] != score or row["temperature"] != 1 / score:
            raise ValueError("Temperature differs from calibration replay")
        for lang in cfg["engines"]:
            key = f"fit-{base}-{lang}"
            info, log = receipt(root, key)
            obs = read(log)
            if (
                info["inputs_sha256"] != sha(source)
                or info["arguments"]
                != [*cfg["inverse_temperature"], cfg["bisection_steps"]]
                or obs != row["fits"][lang]
                or obs["steps"] != steps
                or not math.isclose(obs["inverse"], score, rel_tol=1e-12, abs_tol=1e-12)
            ):
                raise ValueError("Scalar fit mismatch")
            workers["fit"][key] = dict(**info, **obs)


def model_observations(root, meta, split, w, base, name, workers, clocks):
    key = f"{split}-{name}"
    data, rows = inputs(root, meta, split, w)
    info, log = receipt(root, key)
    if (
        info["inputs_sha256"] != sha(data)
        or info["weights_sha256"] != meta["models"][base]["weights_sha256"]
    ):
        raise ValueError("Model or inputs differ")
    predictions, trace = extract(log, rows[:, -1], meta["settings"]["batch"])
    margins = root / f"{key}.tsv"
    if predictions != read_margins(margins):
        raise ValueError("TSV margin replay differs")
    positions = read(root / split / "selection.json")
    offsets = b"".join(struct.pack("<Q", i) for i in positions["positions"])

    if (
        hashlib.sha256(offsets).hexdigest()
        != meta["inputs"]["splits"][split]["positions_sha256"]
    ):
        raise ValueError("Selection positions differ")
    lengths = positions["lengths"]
    if w == "256" and [int((r[:-3] != 40477).sum()) for r in rows] != lengths:
        raise ValueError("Incorrect prompt lengths")
    for i, r in enumerate(trace):
        emit(clocks, worker=key, observation=i, ms=r["ms"], batch_nll=r["loss"])
    workers[split][key] = summarize_worker(
        info, [r["ms"] for r in trace], len(predictions)
    )
    wire = [value for r in trace for value in r["margins"]]
    return predictions, wire, lengths


def applications(root, cfg, name, inverse, values, workers, clocks):
    errors = {}
    margins = root / f"test-{name}.tsv"
    for method, expected in values.items():
        args = [
            inverse if method == "scaled" else 1.0,
            cfg["calibrator_warmup"],
            cfg["calibrator_repetitions"],
        ]
        for lang in cfg["engines"]:
            key = f"apply-{name}-{method}-{lang}"
            info, path = receipt(root, key)
            if info["inputs_sha256"] != sha(margins) or info["arguments"] != args:
                raise ValueError("Calibration input drift")
            measured = read(path)
            points = measured["values"]
            worst = {}
            for col, k in enumerate(("yes_probability", "nll", "brier")):
                diffs = []
                for actual, reference in zip(points, expected, strict=True):
                    if len(actual) != 3 or not math.isclose(
                        actual[col], reference[col], rel_tol=1e-12, abs_tol=1e-12
                    ):
                        raise ValueError("Calibration application mismatch")
                    diffs.append(abs(actual[col] - reference[col]))
                worst[k] = max(diffs)
            errors[method + "-" + lang] = worst
            latency = measured["latency_ms"]
            if len(latency) != cfg["calibrator_repetitions"]:
                raise ValueError("Unexpected transform count")
            for i, ms in enumerate(latency):
                emit(clocks, worker=key, observation=i, ms=ms)
            workers["apply"][key] = summarize_worker(
                info, latency, len(expected) * len(latency)
            )
    return errors


def charts(root, meta, table, workers, margins, clocks):
    cfg = meta["settings"]
    previous = read(checked(REPORT, meta["previous_sha256"]))
    runs, test, deltas = {}, {}, {}
    draws = paired_indices(
        cfg["test_theories"], cfg["bootstrap_pairs"], cfg["bootstrap_seed"]
    )
    for (w, model), engine in product(labels(cfg), cfg["engines"]):
        base = w + "-" + model
        name = base + "-" + engine
        inverse = table[base]["inverse"]
        # Historical rows are provided for context only, never as a paired baseline.
        original = previous["runs"][w + "-" + (engine if model == "parent" else model)][
            "parent" if model == "parent" else "test"
        ]
        result = {
            "inverse": inverse,
            "previous_sample": {
                "questions": original["n"],
                "accuracy": original["accuracy"] / 100,
                "nll": original["loss"],
            },
        }
        for split in ("calibration", "test"):
            rows, wire, lengths = model_observations(
                root, meta, split, w, base, name, workers, clocks
            )
            stats, vals = evaluate(
                rows,
                inverse,
                cfg["confidence_bins"],
                lengths,
                int(w),
                draws if split == "test" else None,
            )
            result[split] = stats
            result[split]["wire_max_abs"] = max(
                abs(x[0] - v) for x, v in zip(rows, wire, strict=True)
            )
            for i, ((m, y), n, logged) in enumerate(
                zip(rows, lengths, wire, strict=True)
            ):
                emit(
                    margins,
                    run=name,
                    split=split,
                    index=i,
                    positive=bool(y),
                    length=n,
                    margin=m,
                    logged_margin=logged,
                    raw_yes=vals["raw"][i][0],
                    scaled_yes=vals["scaled"][i][0],
                )
            if split == "test":
                test[name] = rows
                result["diagnostic"] = direction_check(rows, vals["scaled"], draws)
                result["max_transform_abs"] = applications(
                    root, cfg, name, inverse, vals, workers, clocks
                )
                deltas[name] = {
                    k: [
                        b[i] - a[i]
                        for a, b in zip(vals["raw"], vals["scaled"], strict=True)
                    ]
                    for k, i in [("nll", 1), ("brier", 2)]
                }
        runs[name] = result
    return runs, test, primary(runs, deltas, cfg, draws)


def tables(report):
    rows, grid, perf = [], [], []
    for name, record in report["runs"].items():
        width, trainer, engine = name.split("-")
        for split, method in product(("calibration", "test"), ("raw", "scaled")):
            r = record[split][method]
            item = {
                "context": width,
                "checkpoint": trainer,
                "inference": engine,
                "split": split,
                "policy": method,
                "temperature": 1 / record["inverse"] if method == "scaled" else 1.0,
            }
            rows.append(
                {
                    **item,
                    **{
                        k: r[k]
                        for k in (
                            "n",
                            "correct",
                            "accuracy",
                            "both_correct",
                            "confidence",
                            "gap",
                            "ece",
                            "nll",
                            "brier",
                            "ties",
                        )
                    },
                }
            )
            grid.extend({**item, **bucket} for bucket in r["bins"])
    for phase, records in report["workers"].items():
        for key, result in records.items():
            clock = result.get("latency", {})
            perf.append(
                {
                    "phase": phase,
                    "worker": key,
                    **{
                        k: result.get(k)
                        for k in (
                            "wall_s",
                            "cpu_s",
                            "user_s",
                            "system_s",
                            "peak_rss_mib",
                            "sampled_peak_rss_mib",
                            "rss_samples",
                            "fit_ms",
                            "questions_per_s",
                        )
                    },
                    **{k: clock.get(k) for k in ("n", "total_ms", "p50", "p95", "p99")},
                }
            )
    return {"scores.csv": rows, "bins.csv": grid, "resources.csv": perf}


def export(root, site, tool):
    meta = sealed(root, "metadata")
    table = sealed(root, "temperatures")
    workers = {k: {} for k in ("calibration", "fit", "test", "apply")}
    locked_fits(root, meta, table, workers)
    site.mkdir(exist_ok=False, parents=True)
    with (
        (site / "margins.jsonl").open("x") as margins,
        (site / "timings.jsonl").open("x") as clock,
    ):
        runs, test, aggregate = charts(root, meta, table, workers, margins, clock)
    comparisons, checks = compare(meta["settings"], test, runs, tool)
    store(site / "efficiency.json", checks)
    totals = {
        k: {
            "workers": len(group),
            "wall_s": sum(x["wall_s"] for x in group.values()),
            "cpu_s": sum(x["cpu_s"] for x in group.values()),
            "peak_rss_mib": max(x["peak_rss_mib"] for x in group.values()),
        }
        for k, group in workers.items()
    }
    note_file = root / "execution.json"
    notes = read(note_file) if note_file.is_file() else {}
    if set(notes) - {"priority_adjustment", "shared_host", "other_study"}:
        raise ValueError("Unexpected execution metadata")
    result = {
        "metadata": meta,
        "temperatures": table,
        "lock_sha256": sha(root / "temperatures.json"),
        "runs": runs,
        "primary": aggregate,
        "comparisons": comparisons,
        "workers": workers,
        "totals": totals,
        "worker_wall_s": sum(v["wall_s"] for v in totals.values()),
        "execution": {
            "training_updates": 0,
            **notes,
            "rss": "Kernel high-water mark plus sampled resident memory where observed",
            "postprocess": "Standalone Rust optimized with rustc -O and Python standard library. Each application processes all 512 rows.",
        },
    }
    for filename, rows in tables(result).items():
        write_csv(site / filename, rows)
    result["files"] = {path.name: sha(path) for path in sorted(site.iterdir())}
    store(site / "report.json", result)
    print(
        "Exported", len(runs), "settings and", len(comparisons), "contrasts", flush=True
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, default=Path("runs/calibration-001"))
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--tool", type=Path, required=True)
    opts = p.parse_args()
    export(opts.input, opts.output, opts.tool)
