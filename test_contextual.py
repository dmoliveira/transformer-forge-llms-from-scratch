import math
import unittest

from gpt.contextual import apply, measure, offset


class NeutralTest(unittest.TestCase):
    def test_pool_probabilities(self):
        self.assertAlmostEqual(offset([0, 0, math.log(3)]), math.log(7 / 5))
        self.assertNotAlmostEqual(offset([0, 0, math.log(3)]), math.log(3) / 3)
        self.assertEqual(offset([1200.0, -1200.0, 0.0]), 0)
        self.assertTrue(math.isfinite(offset([-2500.0, -2498.0, -2600.0])))
        self.assertEqual(offset([-0.1] * 3), -0.1)
        self.assertEqual(apply([0.25, 0.5, 1], 0.5, True), [0.25, 0, -0.5])

    def test_input_rejection(self):
        for a in ([], [1, math.nan], [math.inf]):
            with self.assertRaises(ValueError):
                offset(a)
        with self.assertRaises(ValueError):
            measure([1, 2, 3], False, 0, 5)
        with self.assertRaises(ValueError):
            apply([1.0], math.inf, False)

    def test_measurements(self):
        data = measure([1.0, 1.0, 1.0, 0.75, 2.0], False, 2, 7)
        self.assertEqual(data["corrected"], [-0.25, 1.0])
        self.assertEqual(len(data["ms"]), 7)

    def test_format_and_label_swap(self):
        from gpt.contextual_data import PADDING, packed, prefix_for

        vocab = {"answers": [20, 30], "period": 40}
        demos = {0: [5, 6], 1: [7]}
        self.assertEqual(prefix_for(vocab, demos, "none"), [])
        self.assertEqual(
            prefix_for(vocab, demos, "positive-first"), [7, 20, 40, 5, 6, 30, 40]
        )
        self.assertEqual(
            prefix_for(vocab, demos, "swap-negative-first"), [5, 6, 20, 40, 7, 30, 40]
        )
        expected = [PADDING, 1, 2, 3, 20, 30, 0]
        self.assertEqual(
            packed([1], [([2, 3], 1)], 4, vocab["answers"], True).tolist(), [expected]
        )
        with self.assertRaises(ValueError):
            packed([1], [([2, 3], 0)], 2, vocab["answers"], False)

    def test_runner_grid(self):
        from gpt.contextual_study import settings

        cfg = {"models": ["parent", "python", "rust"], "engines": ["python", "rust"]}
        before = list(settings(cfg))
        after = list(settings(cfg, True))
        self.assertEqual(len(set(before)), 30)
        self.assertEqual(set(before), set(after))
        self.assertTrue(all(a[2] != b[2] for a, b in zip(before, after, strict=True)))
