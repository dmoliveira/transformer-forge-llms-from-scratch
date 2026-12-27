import unittest

from gpt.review_samples import answer_changes, as_csv, compare, percentiles, probe


class PairedSummary(unittest.TestCase):
    def test_one_sided_answers_and_balanced_pairs(self):
        labels = [1, 0] * 128
        samples = [dict(margin=1.0, answer=y) for y in labels]
        actions, total, both = probe(samples)
        self.assertEqual((sum(actions), total, both), (256, 128, 0))
        samples[1]["margin"] = -1.0
        self.assertEqual(probe(samples)[1:], (129, 1))
        with self.assertRaises(ValueError):
            probe(samples[::-1])
        with self.assertRaises(ValueError):
            probe(samples[1:])

    def test_changed_decisions_can_have_equal_accuracy(self):
        self.assertEqual(answer_changes([1] * 256, [0] * 256), (128, 128))
        self.assertEqual(answer_changes([1, 0], [1, 1]), (1, 0))
        self.assertEqual(answer_changes([1, 1], [1, 0]), (0, 1))
        with self.assertRaises(ValueError):
            answer_changes([1], [0])
        with self.assertRaises(ValueError):
            answer_changes([1, 0], [1])

    def test_measurement_checks(self):
        percentiles([1, 2], dict(n=2, total_ms=3, p50=1, p95=2, p99=2))
        with self.assertRaises(ValueError):
            percentiles([1, float("nan")], {})
        left = ({"test_loss": 2}, [1, 0], ["a", "b"])
        right = ({"test_loss": 1}, [1, 1], ["a", "b"])
        metrics = dict(loss=-1, changed_decisions=1, changed_completions=0)
        compare(left, right, metrics)
        with self.assertRaises(ValueError):
            compare(right, left, metrics)
        with self.assertRaises(ValueError):
            compare(left, right, {**metrics, "changed_completions": 1})
        self.assertEqual(as_csv([dict(step=1, loss=10)]), "step,loss\n1,10\n")
