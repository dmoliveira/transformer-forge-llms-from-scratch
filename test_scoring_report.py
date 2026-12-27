import csv
import json
import unittest
from copy import deepcopy
from pathlib import Path

from gpt.scoring_report import (
    audit,
    batch_stats,
    compare,
    percentiles,
    profile,
    selection,
    validate_design,
)

ROOT = Path(__file__).resolve().parent / "docs/studies"


class ScoringReport(unittest.TestCase):
    def test_last_batch_and_warmup(self):
        rows = [
            dict(rows=n, warmup=i == 0, ms=ms, cpu_ms=ms / 2)
            for i, (n, ms) in enumerate([(8, 500), (8, 7), (8, 11), (5, 13)])
        ]
        cfg = dict(targets_per_row=32, warmup_rows=8)
        record = batch_stats(rows, 8, cfg, 21)
        self.assertEqual(record["warmup_ms"], 500)
        self.assertEqual(record["batches"], 3)
        self.assertEqual(record["ms"], 31)
        self.assertEqual(record["cpu_ms"], 15.5)
        self.assertAlmostEqual(record["targets_per_s"], 1000 * 21 * 32 / 31)
        self.assertEqual(record["ms_percentiles"]["p95"], 13)
        self.assertEqual(record["ms_percentiles"]["p50"], 11)
        self.assertEqual(percentiles([4, 1, 2, 3])["median"], 2.5)
        self.assertEqual(percentiles([4, 1, 2, 3])["p50"], 2)
        for wrong in [rows[:-1], rows[1:], rows + rows[-1:], list(reversed(rows))]:
            with self.assertRaises(ValueError):
                batch_stats(wrong, 8, cfg, 21)
        for change in (
            {"rows": 8},
            {"warmup": True},
            {"input_ids": []},
            {"ms": float("nan")},
            {"cpu_ms": 0},
        ):
            with self.assertRaises(ValueError):
                batch_stats(rows[:-1] + [{**rows[-1], **change}], 8, cfg, 21)

    def test_averaging_cannot_hide_disagreements(self):
        r = dict(
            source="example",
            position=5,
            losses=[2.0] * 32,
            top1=3,
            top5=4,
            first_sha256="0" * 64,
            rank_sha256="1" * 64,
        )
        before = [r]
        after = [{**r, "losses": [2.001, 1.999] + [2.0] * 30, "rank_sha256": "3" * 64}]
        reference = [dict(loss=2.0, top1=3, top5=4)]
        self.assertEqual(
            profile(before, reference, [("example", 5)]), profile(after, reference, [("example", 5)])
        )
        check = compare(before, after, 1e-4)
        self.assertEqual(check["loss"], 0)
        self.assertEqual(check["tokens_over_limit"], 2)
        self.assertEqual(check["windows_over_limit"], 0)
        self.assertEqual(check["changed_top1_windows"], 0)
        self.assertEqual(check["changed_top5_windows"], 1)
        with self.assertRaises(ValueError):
            compare(before, [{**r, "position": 6}], 1e-4)
        for change in (
            {"losses": [1] * 31},
            {"top5": 2},
            {"top1": 2.5},
            {"ranks": []},
            {"first_sha256": "a"},
        ):
            with self.assertRaises(ValueError):
                profile([{**r, **change}], reference, [("example", 5)])

    def test_checkpoints_device_order_and_workload_are_pinned(self):
        metadata = json.loads((ROOT / "scoring-001/report.json").read_bytes())["metadata"]
        validate_design(metadata)
        for path, value in [
            (("dtype",), "float16"),
            (("settings", "threads"), 2),
            (("settings", "policies", "metal"), ["cpu", 8]),
            (("models", "gpt1", "config_sha256"), "1" * 64),
            (("models", "gpt2", "checkpoint"), "blend12-python"),
            (("settings", "loss_tolerance"), 0.01),
            (("settings", "seed"), 137),
        ]:
            other = deepcopy(metadata)
            target = other
            for key in path[:-1]:
                target = target[key]
            target[path[-1]] = value
            with self.assertRaises(ValueError):
                validate_design(other)
        metadata["selected"]["wiki"].reverse()
        with self.assertRaises(ValueError):
            selection(ROOT, metadata)

    def test_frozen_evidence(self):
        short = audit(ROOT, "scoring-001")
        full = audit(ROOT, "scoring-002")
        for name, rows in short["metadata"]["selected"].items():
            self.assertEqual(full["metadata"]["selected"][name][:8], rows)
        self.assertEqual(short["metadata"]["models"], full["metadata"]["models"])
        for report, count in [(short, 96), (full, 1421)]:
            self.assertEqual(len(report["runs"]), 48)
            self.assertEqual(len(report["summary"]), 12)
            for g in report["profiles"].values():
                self.assertEqual(g["targets"], 32 * count)
                self.assertEqual(sum(row["targets"] for row in g["sources"].values()), 32 * count)
            for m in ("gpt1", "gpt2"):
                for p in ("single", "batch", "metal"):
                    k = m + "-" + p + "-"
                    self.assertEqual(
                        report["summary"][k + "python"]["profile"],
                        report["summary"][k + "rust"]["profile"],
                    )
                for lang in ("python", "rust"):
                    self.assertGreater(
                        report["changes"][m + "-metal-" + lang]["previous"]["tokens_over_limit"], 0
                    )

    def test_dataset_totals_and_reference_deltas(self):
        for study in ("scoring-001", "scoring-002"):
            folder = ROOT / study
            with (folder / "datasets.csv").open(newline="") as data:
                rows = list(csv.DictReader(data))
            report = json.loads((folder / "report.json").read_bytes())
            self.assertEqual(len(rows), 144)
            for label, item in report["summary"].items():
                parts = [
                    row
                    for row in rows
                    if "-".join([row["model"], row["policy"], row["runtime"]]) == label
                ]
                self.assertEqual(len({r["source"] for r in parts}), 12)
                profile = report["profiles"][item["profile"]]
                self.assertEqual(sum(int(r["targets"]) for r in parts), profile["targets"])
                self.assertEqual(sum(int(r["top1_hits"]) for r in parts), profile["top1"])
                self.assertEqual(sum(int(r["top5_hits"]) for r in parts), profile["top5"])
                self.assertAlmostEqual(
                    sum(float(r["loss_nats"]) * int(r["targets"]) for r in parts) / profile["targets"],
                    profile["loss"],
                )
                for title in ("previous", "python"):
                    change = report["changes"].get(label, {}).get(title)
                    k = title + "_tokens_over_limit"
                    if change:
                        self.assertEqual(sum(int(r[k]) for r in parts), change["tokens_over_limit"])
                        self.assertTrue(all(r[title + "_baseline"] == change["baseline"] for r in parts))
                    else:
                        self.assertTrue(all(r[k] == "" for r in parts))
