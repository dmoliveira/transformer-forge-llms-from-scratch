"""Export the prior-bank comparison, or verify all quality numbers with Python alone."""

import argparse
import csv
import hashlib
import io
import json
import math
import re
import tempfile
from collections import defaultdict
from itertools import product
from pathlib import Path
from statistics import mean

from .audit_sources import check
from .calibration_audit import equal, near, require
from .calibration_stats import bootstrap, compare_answers, paired_indices
from .contextual import apply, offset
from .contextual_stats import outcomes
from .prior_data import (
    CONFIG,
    REFERENCE,
    TEST,
    digest,
    inputs,
    names,
    read,
    reference,
    test_bank,
)

SITE = Path("docs/studies/prior-001")


def labeled(values, shift):
    return list(
        zip(
            apply([v[0] for v in values], shift, False),
            [v[1] for v in values],
            strict=True,
        )
    )


def setup_tokens(method):
    """Use the actual stored batches. Even four scores need the first eight-row batch."""
    if method == "neutral":
        return [3]
    return [8] * math.ceil(int(method) / 8)


def task_rows(rows, method):
    sizes = setup_tokens(method)
    result = []
    for i, (m, y) in enumerate(rows):
        requests = [*sizes, 1] if i == 0 else [1]
        result.append(
            {
                "task_id": str(i),
                "passed": (m >= 0) == bool(y),
                "turns": len(requests),
                "prompt_tokens": 256 * sum(requests),
                "cached_prompt_tokens": 0,
                "completion_tokens": sum(requests),
                "session_prompts": [[[n * 256, 0] for n in requests]],
            }
        )
    return result


def efficiency(bank, contrasts, tool):
    from .calibration_report import load_tool

    evaluator = load_tool(tool)
    comparisons = []
    for row in contrasts:
        label = row["setting"]
        left, right = row["before"], row["after"]
        a = bank[label][left]
        b = bank[label][right]
        verdict = evaluator(
            {"baseline": task_rows(a, left), "candidate": task_rows(b, right)},
            compact=True,
        )
        extra = len(setup_tokens(right)) - len(setup_tokens(left))
        counts = row["questions"]
        comparisons.append(
            {
                "setting": label,
                "before": left,
                "after": right,
                "flags": verdict["flags"],
                "passed": verdict["passed"],
                "additional_batches": extra,
                "additional_inputs": sum(setup_tokens(right)) - sum(setup_tokens(left)),
                "at_equal_or_better": extra > 0 and counts["after"] >= counts["before"],
            }
        )
    return {
        "source_sha256": digest(tool),
        "scope": "Cold reference setup charged once to the first response using the original batch sizes. Subsequent questions reuse that estimate. The score replay itself makes zero decoder calls.",
        "checks": comparisons,
    }


def verify_cost(row, cost):
    """Distinguish net accuracy from retaining every previously correct claim."""
    new, old = [setup_tokens(row[k]) for k in ("after", "before")]
    extra = len(new) - len(old)
    inputs = sum(new) - sum(old)
    counts = row["questions"]
    aggregate = extra > 0 and counts["after"] >= counts["before"]
    flags = {f["code"]: f for f in cost["flags"]}
    require(
        extra == cost["additional_batches"]
        and inputs == cost["additional_inputs"]
        and cost["at_equal_or_better"] == aggregate
        and len(flags) == len(cost["flags"])
        and cost["passed"] == (not flags),
        "Extra setup work unaccounted",
    )
    if counts["lost"]:
        require(
            set(flags) == {"accuracy_regression"}
            and flags["accuracy_regression"].get("lost_task_count") == counts["lost"],
            "Missing lost claims",
        )
    else:
        # Each reference row contributes 256 input positions and one prediction.
        expected = {}
        if extra > 0:
            expected["turn_count_regression"] = ("turn_delta", extra)
        if inputs > 0:
            expected["token_regression"] = ("token_delta", 257 * inputs)
        require(
            set(flags) == set(expected)
            and all(flags[k].get(field) == n for k, (field, n) in expected.items()),
            "Missing extra batches or tokens at full retention",
        )


def changes(cfg, bank):
    pairs = [("neutral", str(n)) for n in cfg["sizes"]]
    pairs.extend((str(a), str(b)) for a, b in zip(cfg["sizes"], cfg["sizes"][1:]))
    result = []
    for name in names(cfg):
        for a, b in pairs:
            result.append(
                {
                    "setting": name,
                    "before": a,
                    "after": b,
                    **compare_answers(bank[name][a], bank[name][b]),
                }
            )
    return result


def pooled(cfg, bank, metrics):
    focus = str(cfg["focus"])
    trained = [f"{t}-{e}" for t, e in product(cfg["engines"], repeat=2)]
    summary = {"settings": trained}
    for key in metrics[trained[0]]:
        summary[key] = {
            k: mean(metrics[name][key][k] for name in trained)
            for k in (
                "accuracy",
                "positive_recall",
                "negative_recall",
                "both_correct",
                "nll",
                "brier",
                "correct",
                "predicted_true",
                "positive_higher",
            )
        }
    draws = paired_indices(
        cfg["test_theories"], cfg["bootstrap_pairs"], cfg["bootstrap_seed"]
    )
    for control in ("raw", "neutral", "previous"):
        deltas = []
        for name in trained:
            before = bank[name][control]
            after = bank[name][focus]
            deltas.append(
                [
                    int((b[0] >= 0) == bool(b[1])) - int((a[0] >= 0) == bool(a[1]))
                    for a, b in zip(before, after, strict=True)
                ]
            )
        averaged = [mean(item) for item in zip(*deltas, strict=True)]
        delta = summary[focus]["accuracy"] - summary[control]["accuracy"]
        require(near(delta, mean(averaged)), "Unmatched pooled accuracy")
        summary["vs_" + control] = {
            "accuracy_delta": delta,
            "ci": bootstrap(averaged, draws),
        }
    return summary


def quality(cfg, offsets):
    parent = read(REFERENCE / "report.json")
    current, test = test_bank(cfg)
    bank, metrics, costs = {}, {}, {}
    for name in names(cfg):
        label = "none-" + name
        inverse = current["metadata"]["temperatures"]["256-" + name.split("-")[0]]
        require(
            inverse == parent["temperatures"]["256-" + name.split("-")[0]]["inverse"],
            "Different prior temperature",
        )
        original = test[name]
        neutral = current["offsets"][label]["offset"]
        require(
            near(neutral, offset(current["offsets"][label]["margins"])),
            "Bad neutral estimate",
        )
        profiles = bank[name] = {
            "raw": original,
            "previous": [(m * inverse, y) for m, y in original],
            "neutral": labeled(original, neutral),
            **{str(n): labeled(original, offsets[f"{name}-{n}"]) for n in cfg["sizes"]},
        }
        metrics[name] = {k: outcomes(v) for k, v in profiles.items()}
        for key in ("raw", "neutral", "previous"):
            old = label + "." + ("corrected" if key == "neutral" else key)
            require(
                equal(current["scores"][old], metrics[name][key]),
                "Incorrect previous comparison",
            )
        costs[name] = {}
        for phase, row in (
            ("reference", parent["workers"]["calibration"]["calibration-256-" + name]),
            ("neutral", current["workers"]["neutral"][label]),
            ("test", current["workers"]["test"][label]),
        ):
            costs[name][phase] = {
                k: row[k] for k in ("cpu_s", "wall_s", "peak_rss_mib", "latency")
            }
    result = {
        "scores": metrics,
        "original_worker_costs": costs,
        "contrasts": changes(cfg, bank),
        "primary": pooled(cfg, bank, metrics),
    }
    for side, first, second in (
        ("runtime", "python", "rust"),
        ("trainer", "python", "rust"),
    ):
        result[side] = []
        for fixed in cfg["models"] if side == "runtime" else cfg["engines"]:
            a, b = [
                (
                    fixed + "-" + candidate
                    if side == "runtime"
                    else candidate + "-" + fixed
                )
                for candidate in (first, second)
            ]
            for method in bank[a]:
                result[side].append(
                    {
                        "first": a,
                        "second": b,
                        "method": method,
                        **compare_answers(bank[a][method], bank[b][method]),
                    }
                )
    return result, bank


def clock(values):
    ordered = sorted(values)
    n = len(values)
    require(n > 0 and min(values) >= 0 and sum(values) > 0, "Unusable time samples")
    return {
        "n": n,
        "sum_ns": sum(values),
        "mean_ns": mean(values),
        **{f"p{p}_ns": ordered[math.ceil(n * p / 100) - 1] for p in (50, 95, 99)},
    }


def tables(data):
    scores = [
        {"profile": name, "method": k, **row}
        for name, group in data["scores"].items()
        for k, row in group.items()
    ]
    timings = []
    for stage, info in data["workers"].items():
        for name, group in info["groups"].items():
            timings.append(
                {
                    "worker": stage,
                    "profile": name,
                    "max_abs": group["max_abs"],
                    **group["clock"],
                }
            )
    out = {}
    for file, rows in (("scores.csv", scores), ("timings.csv", timings)):
        s = io.StringIO(newline="")
        writer = csv.DictWriter(s, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
        out[file] = s.getvalue().encode()
    return out


def export(root, site, tool):
    from .calibration_report import emit, receipt
    from .calibration_study import sealed, store
    from .prior_study import serialize, verify

    meta = sealed(root, "metadata")
    shifts = sealed(root, "offsets")
    stamps = sealed(root, "test")
    cfg = meta["settings"]
    banks = reference(cfg)
    require(shifts == {k: offset(v) for k, v in banks.items()}, "Reference changed")
    lock = (root / "offsets.json").stat().st_mtime_ns
    require(
        max(p.stat().st_mtime_ns for p in root.glob("fit-*.jsonl"))
        < lock
        < min(p.stat().st_mtime_ns for p in root.glob("apply-*.jsonl")),
        "Incorrect ordering",
    )
    data, bank = quality(cfg, shifts)
    data.update(
        metadata=meta,
        offsets=shifts,
        offsets_sha256=digest(root / "offsets.json"),
        test=stamps,
        workers={},
    )
    site.mkdir(exist_ok=False, parents=True)
    with (site / "timings.jsonl").open("x") as stream:
        for mode in ("fit", "apply"):
            samples = (
                banks
                if mode == "fit"
                else inputs(cfg, shifts, {k: v["raw"] for k, v in bank.items()})
            )
            raw = serialize(samples)
            require(raw == (root / (mode + ".txt")).read_text(), "Input replay changed")
            for engine in cfg["engines"]:
                label = mode + "-" + engine
                worker, path = receipt(root, label)
                require(
                    worker["inputs_sha256"] == hashlib.sha256(raw.encode()).hexdigest(),
                    "Settings changed",
                )
                results = verify(
                    samples,
                    [json.loads(v) for v in path.read_text().splitlines()],
                    mode,
                    cfg,
                )
                stats = {}
                for key, values in results.items():
                    stats[key] = {
                        "max_abs": values["max_abs"],
                        "clock": clock(values["ns"]),
                    }
                    for i, ns in enumerate(values["ns"]):
                        emit(stream, worker=label, profile=key, index=i, ns=ns)
                data["workers"][label] = {**worker, "groups": stats}
    data["worker_wall_s"] = sum(v["wall_s"] for v in data["workers"].values())
    store(site / "efficiency.json", efficiency(bank, data["contrasts"], tool))
    for file, content in tables(data).items():
        (site / file).write_bytes(content)
    data["files"] = {p.name: digest(p) for p in sorted(site.iterdir())}
    store(site / "report.json", data)
    print("Exported", data["primary"]["vs_neutral"])


def audit(site, root=None, tool=None):
    report = read(site / "report.json")
    meta = report["metadata"]
    cfg = meta["settings"]
    require(
        cfg == read(CONFIG) and cfg["focus"] == 384 and cfg["test_theories"] == 192,
        "Configuration differs",
    )
    require(
        re.fullmatch("[0-9a-f]{40}", meta["git_revision"])
        and not check(meta["git_revision"], meta["sources"]),
        "Study code changed",
    )
    files = {"efficiency.json", "scores.csv", "timings.csv", "timings.jsonl"}
    require(
        set(report["files"]) == files
        and {p.name for p in site.iterdir()} == files | {"report.json"},
        "Unexpected reviewed files",
    )
    for file, sha in report["files"].items():
        require(digest(site / file) == sha, "File changed " + file)
    require(
        report["test"]
        == {
            "report_sha256": digest(TEST / "report.json"),
            "scores_sha256": digest(TEST / "margins.jsonl"),
        },
        "Previous scores changed",
    )
    expected = {k: offset(v) for k, v in reference(cfg).items()}
    require(equal(expected, report["offsets"]), "Estimate changed")
    locked = (json.dumps(report["offsets"], indent=2, allow_nan=False) + "\n").encode()
    require(
        hashlib.sha256(locked).hexdigest() == report["offsets_sha256"],
        "Offset checksum changed",
    )
    result, _ = quality(cfg, expected)
    for k, v in result.items():
        require(equal(v, report[k]), "Measure differs " + k)
    for file, content in tables(report).items():
        require((site / file).read_bytes() == content, "Incorrect table")
    timings = defaultdict(list)
    for line in (site / "timings.jsonl").read_text().splitlines():
        row = json.loads(line)
        values = timings[row["worker"], row["profile"]]
        require(
            len(values) == row["index"]
            and set(row) == {"worker", "profile", "ns", "index"},
            "Timing order",
        )
        values.append(row["ns"])
    jobs = report["workers"]
    require(
        set(jobs) == {f"{m}-{e}" for m, e in product(("fit", "apply"), cfg["engines"])},
        "Missing worker",
    )
    for worker, item in jobs.items():
        require(
            set(item["groups"]) == set(expected)
            and item["peak_rss_mib"] > 0
            and near(item["cpu_s"], item["user_s"] + item["system_s"]),
            "Worker metrics differ",
        )
        for name, r in item["groups"].items():
            observed = timings.pop((worker, name))
            require(
                len(observed) == cfg["repetitions"]
                and equal(r["clock"], clock(observed))
                and 0 <= r["max_abs"] <= 1e-12,
                "Clock or precision mismatch",
            )
    require(
        not timings
        and near(report["worker_wall_s"], sum(w["wall_s"] for w in jobs.values())),
        "Total differs",
    )
    checks = read(site / "efficiency.json")
    for row, cost in zip(result["contrasts"], checks["checks"], strict=True):
        require(
            all(row[k] == cost[k] for k in ("setting", "before", "after")),
            "Different controls",
        )
        verify_cost(row, cost)
    if root is not None:
        require(
            tool and digest(tool) == checks["source_sha256"],
            "Use matching efficiency evaluator",
        )
        with tempfile.TemporaryDirectory(dir=root) as tmp:
            dest = Path(tmp) / "review"
            export(root, dest, tool)
            for name in files | {"report.json"}:
                require(
                    digest(dest / name) == digest(site / name),
                    "Private replay differs " + name,
                )
    print(
        "Verified six model/engine pairs, 24 frozen offsets, 42 outcomes and all scalar timing traces"
    )


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--site", type=Path, default=SITE)
    cli.add_argument("--raw", type=Path)
    cli.add_argument("--tool", type=Path)
    cli.add_argument("--export", action="store_true")
    args = cli.parse_args()
    if args.export:
        if not args.raw or not args.tool:
            cli.error("Provide --raw and --tool")
        export(args.raw, args.site, args.tool)
    else:
        audit(args.site, args.raw, args.tool)


if __name__ == "__main__":
    main()
