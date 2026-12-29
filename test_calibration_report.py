import math
import unittest

from gpt.calibration_data import CONFIG, read
from gpt.calibration_report import contrasts, timing
from gpt.calibration_stats import (
    bootstrap,
    compare_answers,
    direction_check,
    evaluate,
    paired_indices,
    primary,
    summarize,
)


class CalibrationReport(unittest.TestCase):
    def test_nonempty_calibration_bins_and_exact_edges(self):
        rows = [(0.0, 0), (2.0, 1), (-4.0, 0), (10.0, 1)]
        # Top confidences 0.50, 0.55, 0.90, 1.00. The empty bins stay present.
        values = [
            [0.5, 1.0, 0.25],
            [0.55, 0.3, 0.20],
            [0.10, 0.1, 0.01],
            [1.0, 0.0, 0.0],
        ]
        result = summarize(rows, values, 10)
        self.assertEqual(
            [r["count"] for r in result["bins"]], [1, 1, 0, 0, 0, 0, 0, 0, 1, 1]
        )
        self.assertIsNone(result["bins"][2]["accuracy"])
        self.assertEqual(result["correct"], 3)
        self.assertAlmostEqual(result["ece"], (0.5 + 0.45 + 0.1) / 4)
        self.assertEqual(result["ties"], 1)
        self.assertIsNone(summarize(rows, values, 10, [False] * 4))

    def test_temperature_changes_proper_scores_while_preserving_answers(self):
        rows = [(8.0, 0), (-2.0, 1), (-4.0, 0), (2.0, 1)]
        stats, values = evaluate(
            rows, 0.25, 10, [10, 20, 30, 60], 32, paired_indices(2, 40, 7)
        )
        self.assertEqual(stats["raw"]["correct"], 2)
        self.assertEqual(stats["scaled"]["both_correct"], 1)
        self.assertEqual(stats["scaled"]["complete"]["n"], 3)
        self.assertEqual(stats["scaled"]["cropped"]["n"], 1)
        self.assertEqual(stats["delta"]["accuracy"], 0)
        self.assertLess(stats["delta"]["nll"], 0.0)
        self.assertLess(values["scaled"][0][0], values["raw"][0][0])
        self.assertEqual(stats["answers"]["questions"]["lost"], 0)
        self.assertEqual(stats["answers"]["questions"]["gained"], 0)

    def test_all_no_can_still_have_distinct_within_pair_rankings(self):
        rows = [(-2.0, 0), (-1.0, 1), (-3.0, 1), (-2.0, 0)]
        _, v = evaluate(rows, 0.25, 10, [10] * 4, 32)
        r = direction_check(rows, v["scaled"], paired_indices(2, 100, 7))
        self.assertEqual(r["positive_higher"], 1)
        self.assertEqual(r["negative_higher"], 1)
        self.assertEqual(r["paired_margins"], [[-1.0, -2.0], [-3.0, -2.0]])
        self.assertEqual(r["no_predictions"], 4)
        self.assertTrue(r["post_hoc"])

    def test_losses_and_gains_do_not_cancel(self):
        a = [(1.0, 1), (-2.0, 0), (-3.0, 1), (2.0, 0)]
        b = [(-1.0, 1), (2.0, 0), (3.0, 1), (-2.0, 0)]
        r = compare_answers(a, b)
        self.assertEqual((r["questions"]["lost"], r["questions"]["gained"]), (2, 2))
        self.assertEqual((r["theories"]["lost"], r["theories"]["gained"]), (1, 1))
        with self.assertRaisesRegex(ValueError, "order"):
            compare_answers(a, list(reversed(a)))
        with self.assertRaisesRegex(ValueError, "positive and negative"):
            evaluate([(1.0, 1), (1.0, 1)], 1.0, 10, [2, 2], 8)

    def test_pair_resampling_keeps_correlated_items_together(self):
        draws = paired_indices(2, 100, 123)
        self.assertEqual(draws, paired_indices(2, 100, 123))
        self.assertEqual(bootstrap([-1, 1, 2, -2], draws), [0, 0])
        with self.assertRaisesRegex(ValueError, "pairs"):
            bootstrap([0, 1, 2], draws)

    def test_primary_uses_question_averages_before_resampling(self):
        cfg = read(CONFIG)
        groups = {}
        deltas = {}
        draws = paired_indices(2, 50, 42)
        for name in ("python", "rust"):
            for runtime in ("python", "rust"):
                key = f"256-{name}-{runtime}"
                samples = [(2.0, 1), (-1.0, 0), (-1.0, 1), (2.0, 0)]
                summary, points = evaluate(
                    samples, 0.3 if runtime == "rust" else 0.5, 10, [1] * 4, 256
                )
                groups[key] = {"test": summary}
                deltas[key] = {
                    k: [
                        b[i] - a[i]
                        for a, b in zip(points["raw"], points["scaled"], strict=True)
                    ]
                    for k, i in [("nll", 1), ("brier", 2)]
                }
        out = primary(groups, deltas, cfg, draws)
        self.assertEqual(len(out["runs"]), 4)
        self.assertEqual(out["raw"]["accuracy"], 0.5)
        self.assertTrue(
            math.isclose(
                out["delta"]["nll"], sum(sum(x["nll"]) for x in deltas.values()) / 16
            )
        )

    def test_predeclared_contrasts_and_tail_times(self):
        pairs = list(contrasts(read(CONFIG)))
        self.assertEqual(len(pairs), len({a for a, _, _ in pairs}))
        self.assertEqual(len(pairs), 57)
        self.assertEqual(sum(a == b for _, a, b in pairs), 18)
        values = timing([0.6, 0.2, 0.4, 0.3, 0.1, 0.5])
        self.assertEqual([values[k] for k in ("p50", "p95", "p99")], [0.3, 0.6, 0.6])
        with self.assertRaises(ValueError):
            timing([0.3, math.inf])
