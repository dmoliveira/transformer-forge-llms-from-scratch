"""Coverage, holdout and parity tests for the 56-step sampling benchmark."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import mock

import numpy as np

from gpt.pack_windows import checksum, extract, select
from gpt.sampling_study import check_disjoint, schedule, sweep


class SamplePlans(unittest.TestCase):
    def test_order_balances_backend_and_reverses_curriculum(self):
        settings = json.loads(Path("configs/sampling.json").read_text())
        order = list(schedule(settings))
        self.assertEqual(len(set(order)), 24)
        self.assertEqual(sum(row[-1] == "python" for row in order[::2]), 6)
        for a, b in zip(order[::2], order[1::2], strict=True):
            self.assertEqual(a[:-1], b[:-1])
            self.assertNotEqual(a[-1], b[-1])
        self.assertEqual({row[2] for row in order[::4]}, {"balanced", "proportional"})

    def test_disjoint_checks_inner_and_end_positions_but_no_crossings(self):
        train = np.array([[[1, 2, 3, 4, 5], [6, 7, 8, 9, 10]]])
        check_disjoint(train, np.array([[4, 5, 6], [1, 9, 2]]))
        for target in ([1, 2, 3], [2, 3, 4], [8, 9, 10]):
            with self.assertRaisesRegex(ValueError, "held-out"):
                check_disjoint(train, np.array([target]))

    def test_one_pass_over_all_policies_and_seeds(self):
        with TemporaryDirectory() as tmp:
            names = ("large", "small", "rare")
            records = []
            corpus = []
            for key, (name, size) in enumerate(zip(names, [430, 72, 17], strict=True)):
                f = Path(tmp) / "packed" / name / "v1" / "train.bin"
                f.parent.mkdir(parents=True)
                arr = 1000 * key + np.arange(size, dtype=np.uint16)
                arr.tofile(f)
                corpus.append(arr)
                records.append({"checksums": {"train": checksum(f)}, "tokens": {"train": size}})
            plans = [(s, p) for s in (11, 73, 207) for p in ("balanced", "proportional")]
            shape = [12, 1, 7]
            with mock.patch("gpt.sampling_study.extract", wraps=extract) as scan:
                blocks, counts = sweep(Path(tmp), names, records, "train", shape, plans)
            self.assertEqual(scan.call_count, len(names))
            for (seed, policy), windows in zip(plans, blocks, strict=True):
                expected = select(records, "train", shape, seed, policy == "balanced")
                for src, offsets in expected.items():
                    for start, slot in offsets:
                        np.testing.assert_array_equal(windows[slot, 0], corpus[src][start : start + 7])
                actual = counts[seed, policy]
                self.assertEqual(sum(actual.values()), 12)
                if policy == "balanced":
                    self.assertEqual(set(actual.values()), {4})
