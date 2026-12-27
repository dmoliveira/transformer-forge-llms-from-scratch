import unittest

import numpy as np

from gpt.screen_report import difference, interval, screen_scores, validate_phases
from gpt.screen_report import test_ordering as ordering


class ReportTests(unittest.TestCase):
    def setUp(self):
        self.screen = {
            "width": 33,
            "source_size": 3,
            "eligible": 4,
            "sources": {"first": {"keep": [1]}, "second": {"keep": [0, 1, 2]}},
        }
        self.records = [
            {"loss": n, "top1": n, "top5": 8, "tokens": 32, "ms": 1.5} for n in (8, 1, 5, 3, 3, 3)
        ]

    def test_different_counts_do_not_change_source_weights(self):
        scores, losses = screen_scores(self.records, self.screen, True)
        self.assertEqual(scores["macro"]["loss"], 2)
        self.assertEqual(scores["pooled"]["loss"], 2.5)
        self.assertEqual(scores["all_rows"]["pooled"]["tokens"], 6 * 32)
        self.assertEqual(scores["pooled"]["tokens"], 4 * 32)
        self.assertEqual(scores["macro"]["top1"], 100 * 2 / 32)
        screened = [self.records[1], *self.records[3:]]
        alt, other = screen_scores(screened, self.screen, False)
        self.assertEqual(scores["macro"], alt["macro"])
        self.assertEqual(difference(scores, alt)["loss"], 0)
        self.assertEqual(interval(losses, other), [0.0, 0.0])

    def test_enforces_pairing_and_valid_rows(self):
        with self.assertRaises(ValueError):
            screen_scores(self.records[:-1], self.screen, True)
        with self.assertRaises(ValueError):
            screen_scores(self.records, self.screen, False)
        with self.assertRaises(ValueError):
            interval({"first": np.zeros(3)}, {"first": np.ones(2)})
        self.records[1]["top1"] = 20
        with self.assertRaises(ValueError):
            screen_scores(self.records, self.screen, True)
        self.records[1].update(top1=2, loss=float("nan"))
        with self.assertRaises(ValueError):
            screen_scores(self.records, self.screen, True)
        with self.assertRaises(ValueError):
            validate_phases({"test": {"rss_samples": 4}}, ["test"])

    def test_probe_pair_success_and_bad_order(self):
        answers = [1, 0] * 128
        data = [{"answer": ans, "margin": 0.5} for ans in answers]
        result, _ = ordering(data, answers)
        self.assertEqual((result["correct"], result["both"]), (128, 0))
        data[3]["margin"] = -0.5
        result, _ = ordering(data, answers)
        self.assertEqual((result["correct"], result["both"]), (129, 1))
        with self.assertRaises(ValueError):
            ordering(data, answers[::-1])
