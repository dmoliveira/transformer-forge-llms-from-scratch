import unittest
from pathlib import Path

import numpy as np

from gpt.report import read
from gpt.sampling_study import STREAMS, schedule
from gpt.whole_study import extra_order, validate_plan


class Extension(unittest.TestCase):
    def test_paired_order(self):
        settings = read(Path("configs/sampling.json"))
        new = extra_order(settings)
        old = [k for k in schedule(settings) if k[2] == "balanced"]
        self.assertEqual(len(set(new)), 12)
        for a, b in zip(new, old, strict=True):
            self.assertEqual(a[:2], b[:2])
            self.assertNotEqual(a[-1], b[-1])

    def test_shift_rejections(self):
        ref = dict.fromkeys(STREAMS, 4)
        streams = {k: dict(windows=4, moved=0, with_record=4, complete=4) for k in STREAMS}
        a = {
            "train": np.arange(56 * 257, dtype=np.int64).reshape(56, 1, 257),
            "validation": np.ones((14, 257), dtype=np.int64),
        }
        b = {k: x.copy() for k, x in a.items()}
        b["train"][0, 0, 1] += 1
        streams["gsm8k"]["moved"] = 1
        validate_plan(a, b, streams, ref)
        for key, attr, x in [
            ("gsm8k", "moved", 2),
            ("edu", "windows", 3),
            ("openmath", "with_record", 3),
        ]:
            old = streams[key][attr]
            streams[key][attr] = x
            with self.assertRaises(ValueError):
                validate_plan(a, b, streams, ref)
            streams[key][attr] = old
        b["validation"][1, 0] += 1
        with self.assertRaises(ValueError):
            validate_plan(a, b, streams, ref)
