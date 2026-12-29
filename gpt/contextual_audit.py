"""Verify each probability correction and measured comparison using only public data."""

import argparse
import csv
import json
import math
import re
import tempfile
from collections import defaultdict
from itertools import product
from pathlib import Path

from .calibration_audit import digest, equal, near, read, require
from .contextual import offset
from .contextual_stats import TEMPLATES, compare, evaluate, order_summary, primary

SITE = Path("docs/studies/contextual-001")
PREVIOUS = Path("docs/studies/calibration-001/report.json")


def provenance(meta):
    cfg = meta["settings"]
    require(cfg == read(Path("configs/contextual-001.json")), "Configuration changed")
    rev = meta["git_revision"]
    require(re.fullmatch("[0-9a-f]{40}", rev), "Bad Git revision")
    pins = meta["sources"]
    for path in (
        "configs/contextual-001.json",
        "CONTEXTUAL_PLAN.md",
        "gpt/contextual_data.py",
        "rust/src/bin/contextual.rs",
        "gpt/contextual.py",
        "gpt/contextual_study.py",
    ):
        require(path in pins, "Missing source pin")
    from .audit_sources import check

    require(not check(rev, pins), "Source revision changed")
    require(
        meta["previous_sha256"] == digest(PREVIOUS)
        and meta["original_sha256"]
        == digest(Path("docs/studies/rules-001/report.json")),
        "Previous study changed",
    )
    previous = read(PREVIOUS)
    require(meta["corpus"] == previous["metadata"]["corpus"], "Corpus differs")
    for model in cfg["models"]:
        key = "256-" + model
        require(
            meta["models"][key] == previous["metadata"]["models"][key]
            and meta["temperatures"][key] == previous["temperatures"][key]["inverse"],
            "Unmatched previous setting",
        )
    inp = meta["inputs"]
    count = cfg["test_theories"]
    require(
        inp["excluded_theories"]
        == sum(a["distinct_theories"] for a in inp["history"].values())
        == 9024
        and inp["excluded_suffixes"]
        == sum(a["rows"] for a in inp["history"].values())
        == 18048,
        "Previous theory groups are incomplete",
    )
    sample = inp["selection"]
    require(
        sample["selected"] == count
        and sample["rows"] == 2 * count
        and sample["eligible"]
        == sample["selected"]
        + sample["suffix_collisions"]
        + sample["remaining_unexamined"]
        and inp["available_before_length"] - inp["excluded_for_length"]
        == sample["eligible"]
        and inp["prefix_tokens"] == sum(inp["demo_tokens"])
        and sample["prompt_length"]["max"] + inp["prefix_tokens"] <= 256,
        "Incomplete or overlong input population",
    )
    for k in ("demo_positions_sha256", "test_positions_sha256"):
        require(cfg[k] == inp[k], "Sample changed")
    for name in TEMPLATES:
        for split in ("test", "neutral"):
            s = inp["splits"][f"{split}-{name}"]
            size = 3 if split == "neutral" else count * 2
            tokens = (
                sum(inp["neutral_lengths"])
                if split == "neutral"
                else sample["prompt_length"]["mean"] * size
            )
            require(
                s["rows"] == size
                and s["padded_tokens"] == size * 256
                and s["prefix_tokens"]
                == (0 if name == "none" else inp["prefix_tokens"])
                and near(s["visible_tokens"], tokens + size * s["prefix_tokens"]),
                "Incorrect token exposure",
            )


def predictions(site, report):
    cfg = report["metadata"]["settings"]
    rows = defaultdict(list)
    labels = {
        f"{name}-{t}-{e}"
        for name, t, e in product(TEMPLATES, cfg["models"], cfg["engines"])
    }
    with (site / "margins.jsonl").open() as source:
        for line in source:
            row = json.loads(line)
            require(
                set(row) == {"setting", "index", "truth", "physical", "corrected"},
                "Unexpected item fields",
            )
            key = row["setting"]
            require(
                key in labels and row["index"] == len(rows[key]), "Bad prediction order"
            )
            rows[key].append(row)
    require(labels == set(rows) == set(report["offsets"]), "Missing settings")
    bank, results = {}, {}
    previous = None
    for label, group in rows.items():
        name, trainer, _ = label.rsplit("-", 2)
        targets = [r["truth"] for r in group]
        require(
            len(group) == 2 * cfg["test_theories"]
            and (previous is None or previous == targets),
            "Unmatched targets",
        )
        previous = targets
        lock = report["offsets"][label]
        require(
            near(offset(lock["margins"]), lock["offset"])
            and lock["log_sha256"] == report["workers"]["neutral"][label]["log_sha256"],
            "Neutral lock differs",
        )
        predictions, stats = evaluate(
            [r["physical"] for r in group],
            targets,
            lock["margins"],
            name,
            report["metadata"]["temperatures"]["256-" + trainer],
        )
        require(
            equal(
                [x[0] for x in predictions["corrected"]],
                [r["corrected"] for r in group],
            ),
            "Corrected margins differ",
        )
        for key in predictions:
            bank[label + "." + key] = predictions[key]
            results[label + "." + key] = stats[key]
    orders = order_summary(cfg, results)
    changes = compare(cfg, bank, results)
    require(
        equal(results, report["scores"])
        and equal(orders, report["orders"])
        and equal(changes, report["contrasts"])
        and equal(primary(cfg, bank, orders), report["primary"]),
        "Results, order summary or paired interval differ",
    )
    checks = read(site / "efficiency.json")["results"]
    for expected, found in zip(changes, checks, strict=True):
        extra = int(expected["after"].endswith(".corrected")) - int(
            expected["before"].endswith(".corrected")
        )
        require(
            all(found["questions_" + k] == v for k, v in expected["questions"].items()),
            "Matched counts differ",
        )
        require(
            found["before"] == expected["before"]
            and found["after"] == expected["after"]
            and found["extra_neutral_batches"] == extra
            and found["extra_examples"] == 3 * extra
            and found["extra_at_equal_or_better"]
            == (
                extra > 0
                and expected["questions"]["after"] >= expected["questions"]["before"]
            ),
            "Efficiency comparison changed",
        )
    require(
        report["execution"]["training_updates"] == 0
        and report["execution"]["extra_at_equal_or_better"]
        == sum(r["extra_at_equal_or_better"] for r in checks),
        "Extra work counts differ",
    )
    return labels


def resources(site, report, labels):
    observations = defaultdict(list)
    with (site / "timings.jsonl").open() as times:
        for line in times:
            r = json.loads(line)
            group = observations[r["stage"], r["setting"]]
            require(
                set(r) == {"stage", "setting", "ms", "index"}
                and r["index"] == len(group)
                and 0 < r["ms"] < math.inf,
                "Invalid batch observation",
            )
            group.append(r["ms"])
    for stage, rows, reps, warm in (
        ("neutral", 3, 1, 3),
        ("test", 8, 48, 3),
        ("apply", 384, 101, 5),
    ):
        workers = report["workers"][stage]
        expected = (
            {f"{k}-{e}" for k in labels for e in ("python", "rust")}
            if stage == "apply"
            else labels
        )
        require(set(workers) == expected, "Missing worker")
        for key, record in workers.items():
            samples = observations.pop((stage, key))
            latency = record["latency"]
            require(
                latency["n"] == len(samples) == reps
                and near(latency["total_ms"], sum(samples))
                and near(latency["mean_ms"], sum(samples) / reps)
                and near(record["items_per_s"], 1000 * rows * reps / sum(samples))
                and rows == record["rows_per_batch"]
                and warm == record["warmup_batches"],
                "Worker count or timing differs",
            )
            require(
                near(record["cpu_s"], record["user_s"] + record["system_s"])
                and record["peak_rss_mib"] > 0
                and record["wall_s"] > 0,
                "Missing CPU or memory evidence",
            )
            for percentile in (50, 95, 99):
                require(
                    latency[f"p{percentile}"]
                    == sorted(samples)[math.ceil(percentile * reps / 100) - 1],
                    "Percentile changed",
                )
            if stage == "apply":
                require(0 <= record["max_abs"] <= 1e-12, "Correction diverged")
            else:
                name, trainer, _ = key.rsplit("-", 2)
                require(
                    record["inputs_sha256"]
                    == report["metadata"]["inputs"]["splits"][stage + "-" + name][
                        "sha256"
                    ]
                    and record["weights_sha256"]
                    == report["metadata"]["models"]["256-" + trainer]["weights_sha256"],
                    "Input or weight mismatch",
                )
        total = report["totals"][stage]
        n = len(workers)
        require(
            total["workers"] == n
            and total["timed_batches"] == n * reps
            and total["timed_rows"] == n * reps * rows
            and total["warmup_rows"] == n * warm * rows
            and total["peak_rss_mib"]
            == max(r["peak_rss_mib"] for r in workers.values())
            and all(
                near(total[f], sum(r[f] for r in workers.values()))
                for f in ("wall_s", "cpu_s")
            ),
            "Phase totals differ",
        )
    require(
        not observations
        and near(
            report["worker_wall_s"], sum(r["wall_s"] for r in report["totals"].values())
        ),
        "Incorrect total wall time",
    )


def audit(site, raw=None, source=None, tool=None):
    files = {
        "resources.csv",
        "changes.csv",
        "scores.csv",
        "efficiency.json",
        "timings.jsonl",
        "margins.jsonl",
    }
    report = read(site / "report.json")
    require(
        files == set(report["files"])
        and {p.name for p in site.iterdir()} == files | {"report.json"},
        "Unexpected files",
    )
    for path, sha in report["files"].items():
        require(digest(site / path) == sha, "Digest differs for " + path)
    for path, n in (
        ("scores.csv", 156),
        ("changes.csv", len(report["contrasts"])),
        ("resources.csv", 120),
    ):
        with (site / path).open() as table:
            require(sum(1 for _ in csv.DictReader(table)) == n, "Incomplete CSV")
    provenance(report["metadata"])
    labels = predictions(site, report)
    resources(site, report, labels)
    if raw is not None:
        from .contextual_data import build
        from .contextual_report import export

        require(
            tool and digest(tool) == read(site / "efficiency.json")["source_sha256"],
            "Use the matching efficiency tool",
        )
        with tempfile.TemporaryDirectory(dir=raw) as tmp:
            root = Path(tmp)
            require(
                build(source, report["metadata"]["settings"], root)
                == report["metadata"]["inputs"],
                "Private selection replay differs",
            )
            export(raw, root / "review", tool)
            for f in files | {"report.json"}:
                require(
                    digest(root / "review" / f) == digest(site / f),
                    "Raw replay differs for " + f,
                )
    print(
        "Verified",
        len(labels),
        "matched settings,",
        len(report["scores"]),
        "score summaries, all exposures and timings",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--site", type=Path, default=SITE)
    parser.add_argument("--raw", type=Path)
    parser.add_argument("--source", type=Path, default=Path("runs/rules-stage"))
    parser.add_argument("--tool", type=Path)
    args = parser.parse_args()
    audit(args.site, args.raw, args.source, args.tool)
