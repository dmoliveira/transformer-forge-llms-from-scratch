import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from gpt.loss_intervals import intervals
from gpt.report import export_log


class IntervalTests(unittest.TestCase):
    def test_matched_and_balanced(self):
        a = np.array([[1.0, 20.0, 80.0], [2.0, 4.0, 5.0]])
        b = a + np.array([[-1.0], [0.5]])
        samples = np.random.default_rng(1).integers(3, size=(2, 2000, 3))
        result = intervals(a, b, samples, ["a", "b"], {"primary": ["a"]})
        self.assertEqual(result["all"]["interval"], [-0.25, -0.25])
        self.assertEqual(result["a"], result["primary"])
        self.assertEqual(result["b"]["delta"], 0.5)

    def test_invalid_batches(self):
        a = np.ones((2, 3))
        rng = np.zeros((2, 2, 3), dtype=int)
        with self.assertRaises(ValueError):
            intervals(a, a[:1], rng, ["a", "b"], {})
        with self.assertRaises(ValueError):
            intervals(a, a, rng, ["a", "b"], {"a": ["b"]})
        with self.assertRaises(ValueError):
            intervals(a, a * np.nan, rng, ["a", "b"], {})


class ExportTests(unittest.TestCase):
    def test_generation_hash_is_reproducible_and_excludes_ids(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            dest = root / "public.jsonl"
            for name in ("inference.jsonl", "inference-seeded.jsonl"):
                log = root / name
                log.write_text(json.dumps(dict(ms=2.5, tokens=[234, 23])) + "\n")
                export_log(log, dest, hash_outputs=True)
                self.assertEqual(
                    json.loads(dest.read_text()),
                    dict(ms=2.5, output_tokens=2,
                         output_sha256=hashlib.sha256(b"[234,23]").hexdigest())
                )
                log.write_text(json.dumps(dict(ms=2.5, tokens=[234, 23], prompt=[15, 7])))
                with self.assertRaises(ValueError):
                    export_log(log, dest, hash_outputs=True)
