import unittest
from types import SimpleNamespace

import numpy as np
import torch

from gpt.arithmetic_report import evaluated
from gpt.arithmetic_study import mark_numbers, outside, transform, validate
from gpt.tasks import addition


class Inputs(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.ids = torch.arange(10, 59)
        self.reserved = torch.arange(120, 169)
        self.a = torch.tensor(
            [
                [2, 12, 4, 15, 7, 5, 16, 3, 90, 91, 1],
                [2, 12, 4, 15, 8, 5, 16, 3, 90, 91, 0],
                [2, 12, 4, 15, 7, 5, 19, 3, 90, 91, 0],
                [2, 12, 4, 15, 8, 5, 19, 3, 90, 91, 1],
            ]
        )
        self.tokenizer = SimpleNamespace(
            encode=lambda word: SimpleNamespace(ids=[{"more": 7, "less": 8}[word]])
        )

    def test_held_out_larger_numbers(self):
        def pairs(rows):
            return {tuple(sorted(map(int, q.split()[1:4:2]))) for q, _ in rows}

        stress = list(outside(913))
        self.assertEqual(len(stress), 256)
        self.assertEqual(len(pairs(stress)), 32)
        for split in ("train", "validation", "test"):
            self.assertFalse(pairs(stress) & pairs(addition(split)))
        for q, label in stress:
            parts = q.removesuffix("?").split()
            a, b, k = (int(parts[i]) for i in (1, 3, 6))
            self.assertGreaterEqual(max(a, b), 24)
            self.assertLessEqual(k, 48)
            truth = (a + b > k) if parts[4] == "more" else (a + b < k)
            self.assertEqual(truth, label == "yes")

    def test_normalization_uses_input_only(self):
        self.assertEqual(validate(self.a, self.tokenizer, self.ids, self.reserved), {(12, 15)})
        bad = self.a.clone()
        bad[1, 3] = 16
        with self.assertRaises(ValueError):
            validate(bad, self.tokenizer, self.ids, self.reserved)
        for method in ("direct", "normalize", "magnitude", "wider"):
            rows = transform(self.a, method, self.ids, self.reserved)
            other = self.a.clone()
            other[:, -1] = 1 - other[:, -1]
            self.assertTrue(
                torch.equal(rows[:, :-1], transform(other, method, self.ids, self.reserved)[:, :-1])
            )
            if method == "direct":
                self.assertTrue(torch.equal(self.a, rows))
            else:
                self.assertTrue(torch.equal(rows[:, :6], self.a[::2, :6]))
                self.assertEqual(len(rows), 2)
        wide = transform(self.a, "wider", self.ids, self.reserved, train=True)
        self.assertEqual(wide[:, 6].tolist(), [126, 129, 123, 135])
        self.assertEqual(wide[:, -1].tolist(), [1, 0, 1, 0])

    def test_affine_axes_are_orthogonal(self):
        w = torch.randn(180, 10)
        z = mark_numbers(w, self.ids, self.reserved)
        self.assertTrue(torch.equal(w[90:92], z[90:92]))
        for idx in (self.ids, self.reserved):
            diffs = z[idx[1:]] - z[idx[:-1]]
            torch.testing.assert_close(diffs, diffs[0].expand_as(diffs))
        self.assertAlmostEqual(float((z[11] - z[10]) @ (z[121] - z[120])), 0.0, places=6)

    def test_reconstruction(self):
        truth = np.tile([1, 0, 1, 0, 0, 1, 0, 1], 2)
        recorded = dict(
            task="addition", index=0, ms=2.0, margins=[1, 1, -1, -1] * 2, loss=float(np.logaddexp(0, -1))
        )
        scores, z = evaluated([recorded], truth, True, 8)
        self.assertEqual(scores["test"]["accuracy"], 100)
        self.assertEqual(scores["larger"]["all_eight"], 1)
        self.assertEqual(scores["input_tokens"], 64)
        self.assertEqual(scores["outputs"], 16)
        direct, full = evaluated([dict(recorded, margins=z.tolist())], truth, False, 16)
        np.testing.assert_array_equal(full, z)
        self.assertEqual(direct["input_tokens"], 128)
        with self.assertRaises(ValueError):
            evaluated([dict(recorded, loss=0.8)], truth, True, 8)
        with self.assertRaises(ValueError):
            evaluated([dict(recorded, hidden_field=0)], truth, True, 8)


if __name__ == "__main__":
    unittest.main()
