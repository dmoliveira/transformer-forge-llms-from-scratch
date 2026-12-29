import unittest

from gpt.contextual_stats import outcomes
from gpt.prior_report import (
    changes,
    clock,
    pooled,
    setup_tokens,
    task_rows,
    verify_cost,
)


class EarlierBankReport(unittest.TestCase):
    def test_one_setup_cost(self):
        rows = [(-0.2, 0), (0.1, 1)] * 192
        self.assertEqual(setup_tokens("neutral"), [3])
        self.assertEqual(setup_tokens("4"), [8])
        self.assertEqual(setup_tokens("384"), [8] * 48)
        base = task_rows(rows, "neutral")
        new = task_rows(rows, "384")
        self.assertEqual(
            sum(x["turns"] for x in new) - sum(x["turns"] for x in base), 47
        )
        self.assertEqual(new[1:], base[1:])
        self.assertEqual(sum(x["prompt_tokens"] for x in new), 768 * 256)

    def test_net_accuracy_and_item_retention_are_separate(self):
        row = {
            "before": "neutral",
            "after": "384",
            "questions": {"before": 192, "after": 196, "lost": 67},
        }
        cost = {
            "additional_batches": 47,
            "additional_inputs": 381,
            "passed": False,
            "at_equal_or_better": True,
            "flags": [{"code": "accuracy_regression", "lost_task_count": 67}],
        }
        verify_cost(row, cost)
        with self.assertRaises(ValueError):
            verify_cost(row, {**cost, "at_equal_or_better": False})
        row["questions"]["lost"] = 0
        with self.assertRaises(ValueError):
            verify_cost(row, cost)
        cost["flags"] = [
            {"code": "turn_count_regression", "turn_delta": 47},
            {"code": "token_regression", "token_delta": 257 * 381},
        ]
        verify_cost(row, cost)

    def test_resolution_can_round_individual_times_to_zero(self):
        summary = clock([0, 0, 5, 7, 10])
        self.assertEqual(summary["p50_ns"], 5)
        self.assertEqual(summary["p99_ns"], 10)
        with self.assertRaises(ValueError):
            clock([0, 0])

    def test_technical_repeats_share_answer_pairs(self):
        cfg = {
            "models": ["python", "rust"],
            "engines": ["python", "rust"],
            "sizes": [4, 16],
            "focus": 16,
            "test_theories": 2,
            "bootstrap_pairs": 100,
            "bootstrap_seed": 84,
        }
        before = [(-2.0, 1), (-3.0, 0), (-4.0, 0), (-1.0, 1)]
        after = [(m + 2.5, y) for m, y in before]
        settings = ["python-python", "python-rust", "rust-python", "rust-rust"]
        bank = {
            name: {
                "raw": before,
                "previous": before,
                "neutral": before,
                "4": before,
                "16": after,
            }
            for name in settings
        }
        metrics = {
            name: {k: outcomes(v) for k, v in row.items()} for name, row in bank.items()
        }
        results = pooled(cfg, bank, metrics)
        self.assertEqual(results["vs_neutral"]["accuracy_delta"], 0.5)
        self.assertEqual(results["vs_neutral"]["ci"], [0.5, 0.5])
        self.assertEqual(len(changes(cfg, bank)), 12)
