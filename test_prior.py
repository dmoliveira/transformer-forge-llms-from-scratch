import math
import unittest

from gpt.prior import benchmark
from gpt.prior_data import CONFIG, read, reference
from gpt.prior_study import verify


class ReferencePrior(unittest.TestCase):
    def test_bank_has_no_label_column(self):
        cfg = read(CONFIG)
        rows = reference(cfg)
        self.assertEqual(len(rows), 24)
        for key, seq in rows.items():
            name, size = key.rsplit("-", 1)
            self.assertEqual(len(seq), int(size))
            self.assertEqual(seq, rows[name + "-384"][: int(size)])
            self.assertTrue(all(type(x) is float for x in seq))

    def test_pool(self):
        x = [0.0, 0.0, math.log(3.0)]
        r = benchmark("fit", x, 1, 3)
        self.assertAlmostEqual(r["values"][0], math.log(7 / 5))
        self.assertEqual(len(r["ns"]), 3)
        a = benchmark("apply", [1.0, 1.0, 0.25], 1, 4)
        self.assertEqual(a["values"], [0.0, -0.75])

    def test_differences(self):
        cfg = {"repetitions": 2}
        with self.assertRaises(ValueError):
            verify({"a": [0.0, 0.0]}, [{"values": [1.0], "ns": [1, 2]}], "fit", cfg)
        with self.assertRaises(ValueError):
            verify(
                {"a": [0.0, 0.0]}, [{"values": [-1e-14], "ns": [1, 2]}], "apply", cfg
            )
        with self.assertRaises(ValueError):
            benchmark("apply", [0.0], 0, 1)
