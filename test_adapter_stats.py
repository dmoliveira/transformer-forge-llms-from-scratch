import copy
import json
import math
import unittest
from pathlib import Path

from gpt.adapter_design import bank_metrics, choose, distinct
from gpt.adapter_stats import (
    aliases,
    classify,
    contrasts,
    jobs,
    labels,
    paired,
    phases,
    summary,
    timing,
)
from gpt.adapter_tables import training_metrics

CFG = json.loads(Path("configs/adapter-001.json").read_text())


class PairedStatistics(unittest.TestCase):
    def test_directions_pairs_and_all_correct(self):
        answers = labels(256)
        margins = [2 * x - 1 for x in answers]
        ref = bank_metrics(margins, answers)
        self.assertEqual(
            (ref["groups"], ref["pairs"], ref["more"], ref["less"]), (32, 128, 128, 128)
        )
        self.assertAlmostEqual(ref["confidence"], 1 / (1 + math.exp(-1)))
        self.assertAlmostEqual(ref["loss"], math.log1p(math.exp(-1)))
        self.assertAlmostEqual(ref["brier"], (1 - ref["confidence"]) ** 2)
        margins[0] = margins[1]
        bad = bank_metrics(margins, answers)
        self.assertEqual((bad["groups"], bad["pairs"], bad["correct"]), (31, 127, 255))
        tied = bank_metrics([0] * 256, answers)
        self.assertEqual(
            (tied["accuracy"], tied["yes"], tied["ties"], tied["groups"]),
            (0.5, 256, 256, 0),
        )

    def test_interval_uses_groups(self):
        sample = [[1, -1, 0, 1], [1, 1, -1, 0]]
        r = paired(sample, 2000, 731)
        self.assertEqual(r, paired(sample * 10, 2000, 731))
        self.assertEqual(r["group_deltas"], [1, 0, -0.5, 0.5])
        self.assertEqual(r["delta"], 0.25)
        self.assertLess(r["lo"], 0)
        self.assertGreater(r["hi"], 0)
        same = paired([[0] * 32], 2000, 8719)
        self.assertEqual((same["lo"], same["hi"], same["unchanged"]), (0, 0, 32))
        for invalid in ([], [[]], [[2]], [[1], [1, 0]]):
            with self.assertRaises(ValueError):
                paired(invalid, 100, 0)

    def test_classification_checks_every_batch_and_timing(self):
        trace = [
            {
                "task": "addition",
                "index": i * 32,
                "margins": [0] * 32,
                "loss": math.log(2),
                "ms": i + 1,
                "cpu_ms": 1,
            }
            for i in range(16)
        ]
        result, margins = classify(CFG, trace)
        self.assertEqual(result["latency"]["p50"], 8)
        self.assertEqual(result["latency"]["p95"], 16)
        self.assertEqual(result["banks"]["larger"]["latency"]["p99"], 16)
        self.assertEqual(len(margins), 512)
        self.assertEqual(result["input_tokens"], 4096)
        for change in (
            {"index": 99},
            {"margins": [0] * 30},
            {"loss": 0.8},
            {"ms": math.nan},
            {"cpu_ms": 0},
        ):
            changed = copy.deepcopy(trace)
            changed[0].update(change)
            with self.assertRaises(ValueError):
                classify(CFG, changed)
        with self.assertRaises(ValueError):
            timing([])

    def test_reused_measurements_are_charged_once(self):
        keys = [f"{f}-{s}-{a}-{t}" for f, s, a, t in jobs(CFG)]
        losses = {k: 1.0 for k in keys}
        self.assertEqual(choose(CFG, losses)["gpt2"]["lora"]["seed"], 73)
        meta = {"settings": CFG}
        reps = distinct(meta, {k: k.rsplit("-", 1)[0] for k in keys})
        self.assertEqual(len(reps), 38)
        self.assertEqual(len(set(reps.values())), 20)
        lookup = aliases({"representatives": reps})
        costs = {
            k: {"cpu_s": 1, "wall_s": 2, "peak_rss_mib": 23}
            for k in set(lookup.values())
        }
        data = {
            "training": {k: next(iter(costs.values())) for k in keys},
            "classification": costs,
            "scoring": costs,
            "generation": costs,
        }
        self.assertEqual(phases(data)["training"]["workers"], 36)
        self.assertEqual(phases(data)["classification"]["workers"], 40)
        self.assertEqual(phases(data)["generation"]["wall_s"], 80)
        changed = distinct(meta, {k: k for k in keys})
        self.assertEqual(len(set(changed.values())), 38)
        y = labels(CFG["test_rows"])
        margins = {
            k: ([2 * x - 1 for x in y] if "-lora-" in k else [0] * 512) for k in costs
        }
        scores = {k: {"aggregate": {"loss": 5.0 + ("-body-" in k)}} for k in margins}
        result = summary(CFG, lookup, margins, scores)
        self.assertEqual(result["gpt1"]["arms"]["body"]["mean"]["retention_delta"], 1.0)
        self.assertEqual(result["gpt2"]["lora_vs_dense"]["in_range"]["lo"], 1.0)
        pairs = list(contrasts(CFG))
        self.assertEqual(len(pairs), len(set(pairs)))
        self.assertEqual(len(pairs), 212)
        self.assertTrue(all(a in lookup or k == "arithmetic-002" for k, a, b in pairs))
        self.assertTrue(all(b in lookup for k, a, b in pairs))

    def test_step_and_validation_coverage(self):
        cfg = dict(CFG, steps=2, eval_every=1)
        model = {"config": {"layers": 2, "width": 64}}
        valid = {
            "ms": 2,
            "cpu_ms": 1,
            "correct": 128,
            "pairs": 0,
            "groups": 0,
            "val_loss": math.log(2),
            "margins": [0] * 256,
        }
        step = {"ms": 1, "cpu_ms": 1, "train_loss": 0.7, "state_bytes": 16384}
        rows = [
            dict(valid, step=0),
            dict(step, step=1),
            dict(valid, step=1),
            dict(step, step=2),
            dict(valid, step=2),
        ]
        out = training_metrics(cfg, model, "lora", rows)
        self.assertEqual(out["input_tokens"], 512)
        self.assertEqual(out["validation"]["latency"]["total_ms"], 6)
        for x in (rows[1:], rows[:-1], rows[2:], rows[::-1]):
            with self.assertRaises(ValueError):
                training_metrics(cfg, model, "lora", x)


if __name__ == "__main__":
    unittest.main()
