"""Export reviewed numerical evidence, including neutral call costs, without prompt text."""

import argparse
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
from safetensors.numpy import load_file

from .calibration_data import checked, read, sha
from .calibration_report import emit, load_tool, receipt, timing, write_csv
from .calibration_study import extract, sealed, store
from .contextual import offset
from .contextual_data import PROMPTS, digest
from .contextual_stats import TEMPLATES, compare, evaluate, order_summary, primary
from .contextual_study import settings


def tasks(rows, corrected):
    """Charge one three-row neutral batch once, to the first query in a cold group."""
    result = []
    for i, (m, target) in enumerate(rows):
        cold = corrected and i == 0
        requests = [[3 * 256, 0], [256, 0]] if cold else [[256, 0]]
        result.append(
            {
                "task_id": str(i),
                "passed": (m >= 0) == bool(target),
                "turns": len(requests),
                "prompt_tokens": sum(x[0] for x in requests),
                "completion_tokens": 4 if cold else 1,
                "cached_prompt_tokens": 0,
                "session_prompts": [requests],
            }
        )
    return result


def efficiency(tool, bank, changes):
    evaluator = load_tool(tool)
    checks = []
    items = {k: tasks(rows, k.endswith(".corrected")) for k, rows in bank.items()}
    for result in changes:
        left, right = result["before"], result["after"]
        outcome = evaluator(
            {"baseline": items[left], "candidate": items[right]}, compact=True
        )
        correct = result["questions"]
        extra = int(right.endswith(".corrected")) - int(left.endswith(".corrected"))
        checks.append(
            {
                "before": left,
                "after": right,
                "passed": outcome["passed"],
                "flags": outcome["flags"],
                **{"questions_" + k: v for k, v in correct.items()},
                "extra_neutral_batches": extra,
                "extra_examples": extra * 3,
                "extra_at_equal_or_better": extra > 0
                and correct["after"] >= correct["before"],
            }
        )
    return {
        "source_sha256": sha(tool),
        "scope": "One decision per question. Each corrected template includes one additional batch of three neutral inputs, charged once to the first question for accounting. Each label counts once. Model warm-ups are separate.",
        "results": checks,
    }


def matrices(root, meta):
    cfg = meta["settings"]
    private = read(root / "positions.json")
    for key in ("test", "demo"):
        if digest(private[key]) != cfg[key + "_positions_sha256"]:
            raise ValueError("Selected positions differ")
    if digest(private["lengths"]) != meta["inputs"]["test_length_sha256"]:
        raise ValueError("Question lengths differ")
    matrices = {}
    for key, info in meta["inputs"]["splits"].items():
        data = checked(root / key / "ruletaker-test.safetensors", info["sha256"])
        matrix = load_file(data)["ids"]
        if matrix.shape != (info["rows"], 259) or np.any(matrix[:, -4] == 40477):
            raise ValueError("Incomplete last token")
        matrices[key] = matrix
    gold = matrices["test-none"][:, -1].tolist()
    for name in TEMPLATES:
        matrix = matrices["test-" + name]
        if not np.array_equal(matrix[:, -1] ^ int(PROMPTS[name][1]), gold):
            raise ValueError("Question labels changed under permutation")
        if not np.array_equal(matrix[:, -3:-1], matrices["test-none"][:, -3:-1]):
            raise ValueError("Candidate token order differs")
        for i, n in enumerate(private["lengths"]):
            if not np.array_equal(
                matrix[i, -3 - n : -3], matrices["test-none"][i, -3 - n : -3]
            ):
                raise ValueError("Unmatched question text")
    return matrices, gold


def worker(workers, times, stage, label, info, samples, rows, warmup):
    for i, ms in enumerate(samples):
        emit(times, stage=stage, setting=label, index=i, ms=ms)
    rate = timing(samples)
    workers[stage][label] = {
        **info,
        "latency": rate,
        "rows_per_batch": rows,
        "warmup_batches": warmup,
        "items_per_s": 1000 * rows * len(samples) / rate["total_ms"],
    }


def case(root, meta, inputs, locks, run, workers, times, targets):
    name, trainer, _engine, label = run
    cfg = meta["settings"]
    swap = PROMPTS[name][1]
    key = "256-" + trainer
    lock = locks[label]
    for stage in ("neutral", "test"):
        batch = 3 if stage == "neutral" else cfg["batch"]
        info, log = receipt(root, f"{stage}-{label}")
        split = f"{stage}-{name}"
        if (
            info["inputs_sha256"] != meta["inputs"]["splits"][split]["sha256"]
            or info["weights_sha256"] != meta["models"][key]["weights_sha256"]
        ):
            raise ValueError("Model or input mismatch")
        rows, obs = extract(log, inputs[split][:, -1], batch)
        worker(
            workers,
            times,
            stage,
            label,
            info,
            [x["ms"] for x in obs],
            batch,
            cfg["model_warmup"],
        )
        values = [m for m, _ in rows]
        if stage == "neutral":
            neutral = values
            if lock != {
                "margins": values,
                "offset": offset(values),
                "log_sha256": sha(log),
            }:
                raise ValueError("Content-free inputs differ from lock")
    bank, scores = evaluate(values, targets, neutral, name, meta["temperatures"][key])
    numeric = root / (label + ".txt")
    if numeric.read_text() != "".join(f"{m!r}\n" for m in neutral + values):
        raise ValueError("Transform input mismatch")
    for impl in cfg["engines"]:
        info, log = receipt(root, f"apply-{label}-{impl}")
        result = read(log)
        expected = [int(swap), cfg["correction_warmup"], cfg["correction_repetitions"]]
        if (
            info["arguments"] != expected
            or info["inputs_sha256"] != sha(numeric)
            or len(result["ms"]) != expected[2]
        ):
            raise ValueError("Correction replay mismatch")
        exact = [lock["offset"]] + [r[0] for r in bank["corrected"]]
        got = [result["offset"]] + result["corrected"]
        if any(
            not math.isclose(a, b, abs_tol=1e-12, rel_tol=1e-12) or (a >= 0) != (b >= 0)
            for a, b in zip(exact, got, strict=True)
        ):
            raise ValueError("Correction divergence")
        info["max_abs"] = max(abs(a - b) for a, b in zip(exact, got, strict=True))
        worker(
            workers,
            times,
            "apply",
            label + "-" + impl,
            info,
            result["ms"],
            len(values),
            expected[1],
        )
    return values, bank, scores


def tables(report):
    scores, resources, changes = [], [], []
    for label, row in report["scores"].items():
        name, method = label.split(".")
        template, trainer, engine = name.rsplit("-", 2)
        scores.append(
            {
                "template": template,
                "trainer": trainer,
                "engine": engine,
                "method": method,
                **row,
            }
        )
    for group, workers in report["workers"].items():
        for name, r in workers.items():
            resources.append(
                {
                    "phase": group,
                    "setting": name,
                    **{
                        k: r[k]
                        for k in (
                            "wall_s",
                            "cpu_s",
                            "user_s",
                            "system_s",
                            "peak_rss_mib",
                            "sampled_peak_rss_mib",
                            "rss_samples",
                            "rows_per_batch",
                            "warmup_batches",
                            "items_per_s",
                        )
                    },
                    **r["latency"],
                }
            )
    for r in report["contrasts"]:
        changes.append(
            {
                **{k: v for k, v in r.items() if not isinstance(v, dict)},
                **{
                    kind + "_" + k: v
                    for kind in ("questions", "theories")
                    for k, v in r[kind].items()
                },
            }
        )
    return {"scores.csv": scores, "resources.csv": resources, "changes.csv": changes}


def export(root, site, tool):
    meta = sealed(root, "metadata")
    locks = sealed(root, "offsets")
    cfg = meta["settings"]
    when = (root / "offsets.json").stat().st_mtime_ns
    if (
        not max(p.stat().st_mtime_ns for p in root.glob("neutral-*.jsonl"))
        < when
        < min(p.stat().st_mtime_ns for p in root.glob("test-*.jsonl"))
    ):
        raise ValueError("Offset lock must precede test execution")
    if list(PROMPTS) != list(TEMPLATES) or set(locks) != {r[-1] for r in settings(cfg)}:
        raise ValueError("Missing template")
    inputs, targets = matrices(root, meta)
    bank, scores, workers = {}, {}, defaultdict(dict)
    site.mkdir(parents=True, exist_ok=False)
    with (
        (site / "margins.jsonl").open("x") as raw,
        (site / "timings.jsonl").open("x") as times,
    ):
        for run in settings(cfg):
            label = run[-1]
            margins, rows, stats = case(
                root, meta, inputs, locks, run, workers, times, targets
            )
            for i, (m, y) in enumerate(zip(margins, targets, strict=True)):
                emit(
                    raw,
                    setting=label,
                    index=i,
                    truth=y,
                    physical=m,
                    corrected=rows["corrected"][i][0],
                )
            for k in rows:
                key = label + "." + k
                bank[key] = rows[k]
                scores[key] = stats[k]
    print("Checked", len(locks), "prediction groups and both transforms", flush=True)
    orders = order_summary(cfg, scores)
    contrasts = compare(cfg, bank, scores)
    overall = primary(cfg, bank, orders)
    checks = efficiency(tool, bank, contrasts)
    store(site / "efficiency.json", checks)
    totals = {
        k: {
            "workers": len(v),
            "wall_s": sum(r["wall_s"] for r in v.values()),
            "cpu_s": sum(r["cpu_s"] for r in v.values()),
            "peak_rss_mib": max(r["peak_rss_mib"] for r in v.values()),
            "timed_batches": sum(r["latency"]["n"] for r in v.values()),
            "timed_rows": sum(
                r["rows_per_batch"] * r["latency"]["n"] for r in v.values()
            ),
            "warmup_rows": sum(
                r["rows_per_batch"] * r["warmup_batches"] for r in v.values()
            ),
        }
        for k, v in workers.items()
    }
    report = {
        "metadata": meta,
        "offsets": locks,
        "offsets_sha256": sha(root / "offsets.json"),
        "primary": overall,
        "orders": orders,
        "scores": scores,
        "contrasts": contrasts,
        "workers": workers,
        "totals": totals,
        "worker_wall_s": sum(r["wall_s"] for r in totals.values()),
        "execution": {
            "training_updates": 0,
            "correction": "Rust rustc -O and Python stdlib, 384 existing margins per application",
            "rss": "Kernel peak per worker with a separate 10 ms sample series summarized by its maximum",
            "extra_at_equal_or_better": sum(
                r["extra_at_equal_or_better"] for r in checks["results"]
            ),
        },
    }
    for file, rows in tables(report).items():
        write_csv(site / file, rows)
    report["files"] = {p.name: sha(p) for p in sorted(site.iterdir())}
    store(site / "report.json", report)
    print(
        "Exported",
        len(scores),
        "score summaries and",
        len(contrasts),
        "comparisons",
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, default=Path("runs/contextual-001"))
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--tool", type=Path, required=True)
    args = p.parse_args()
    export(args.input, args.output, args.tool)
