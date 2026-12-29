import json
import unittest
from pathlib import Path

from gpt.contextual_report import tasks
from gpt.contextual_stats import (
    TEMPLATES,
    compare,
    contrasts,
    evaluate,
    order_summary,
    outcomes,
    primary,
)


class ContextualReportTest(unittest.TestCase):
    def test_canonical_decisions_and_ties(self):
        labels = [1, 0, 0, 1]
        logits = [3.0, -1.0, 2.0, 0.0]
        ordinary, normal = evaluate(logits, labels, [-1.0] * 3, "positive-first", 1.0)
        swapped, reverse = evaluate(
            [-x for x in logits], labels, [1.0] * 3, "swap-positive-first", 1.0
        )
        self.assertEqual(ordinary, swapped)
        self.assertEqual(normal, reverse)
        self.assertEqual(normal["raw"]["correct"], 3)
        self.assertEqual(normal["raw"]["ties"], 1)
        self.assertEqual(normal["raw"]["both_correct"], 1)
        self.assertEqual(normal["corrected"]["correct"], 2)

    def test_direction_check_does_not_credit_independent_failures(self):
        score = outcomes([(-0.1, 1), (-1.0, 0), (-1.0, 0), (-1.0, 1)])
        self.assertEqual(score["both_correct"], 0)
        self.assertEqual(score["correct"], 2)
        self.assertEqual(score["pair_ties"], 1)
        self.assertEqual(score["positive_higher"], 1)
        self.assertEqual(score["predicted_true"], 0)
        with self.assertRaises(ValueError):
            outcomes([(-1.0, 1), (-2.0, 1)])

    def test_temperature_and_neutral_are_different_controls(self):
        rows, stat = evaluate([-0.2, -0.5], [1, 0], [-0.3] * 3, "none", 0.25)
        self.assertEqual(stat["raw"]["accuracy"], 0.5)
        self.assertEqual(stat["previous"]["accuracy"], 0.5)
        self.assertEqual(stat["corrected"]["accuracy"], 1)
        self.assertEqual(rows["previous"][0][0], -0.05)
        self.assertEqual(len(rows), 6)

    def test_shared_cost(self):
        sample = [(-1.0, 0), (1.0, 1)] * 192
        old, new = tasks(sample, False), tasks(sample, True)
        self.assertEqual(sum(r["turns"] for r in new), 385)
        self.assertEqual(sum(r["turns"] for r in old), 384)
        self.assertEqual(sum(r["prompt_tokens"] for r in new), 387 * 256)
        self.assertEqual(sum(r["completion_tokens"] for r in new), 387)
        self.assertEqual(old[1:], new[1:])

    def test_grid_and_minimum_inside_bootstrap(self):
        cfg = json.loads(Path("configs/contextual-001.json").read_text())
        cfg.update(test_theories=2, bootstrap_pairs=200)
        bank, metrics = {}, {}
        # Each prompt order wins on a different theory. Bootstrapping fixed
        # minima would miss how the weakest order changes on a resampled pair.
        for t in cfg["models"]:
            for e in cfg["engines"]:
                for template in TEMPLATES:
                    margins = (
                        [-0.1, -1.0, -0.8, -1.0]
                        if "positive" in template
                        else [-0.8, -1.0, -0.1, -1.0]
                    )
                    rows, scores = evaluate(
                        margins, [1, 0, 1, 0], [-0.5] * 3, template, 0.25
                    )
                    for k in rows:
                        key = f"{template}-{t}-{e}.{k}"
                        bank[key] = rows[k]
                        metrics[key] = scores[k]
        orders = order_summary(cfg, metrics)
        result = primary(cfg, bank, orders)
        self.assertEqual(result["ordinary"]["delta"]["worst"], 0.25)
        self.assertEqual(result["ordinary"]["conditional_ci"], [0.0, 0.25])
        self.assertEqual(result["swapped"]["delta"]["worst"], -0.25)
        pairs = list(contrasts(cfg))
        self.assertEqual(len(pairs), len(set(pairs)))
        self.assertEqual(len(compare(cfg, bank, metrics)), len(pairs))
        self.assertEqual(len(metrics), 156)
