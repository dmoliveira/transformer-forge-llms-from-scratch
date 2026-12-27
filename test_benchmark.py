from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from safetensors.torch import load_file

from gpt.benchmark import build_inputs, write
from gpt.report import quality, timing
from gpt.tokenizer import SHA256


class BenchmarkTests(unittest.TestCase):
    def test_nearest_rank(self):
        result = timing(list(range(100, 0, -1)))
        self.assertEqual([result["p50"], result["p95"], result["p99"]], [50, 95, 99])

    def test_weighted_test_quality(self):
        result = quality([
            dict(tokens=1, loss=1, top1=1, top5=1, ms=1),
            dict(tokens=3, loss=3, top1=0, top5=2, ms=2),
        ])
        self.assertEqual(result["loss"], 2.5)
        self.assertEqual(result["top1"], 25)
        self.assertEqual(result["top5"], 75)

    def test_holdout_uses_disjoint_documents(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            shard = root / "packed" / "test" / "a"
            shard.mkdir(parents=True)
            np.arange(16, dtype="<u2").tofile(shard / "train.bin")
            ids = np.array([[i, i, i, i, 40477] for i in range(4)], dtype="<u2")
            ids.tofile(shard / "validation.bin")
            write(shard / "manifest.json", dict(
                tokenizer_sha256=SHA256, file="a", sha256="example", source={"revision": "a"},
                tokens={"train": 16, "validation": 20}, documents={"train": 1, "validation": 4},
            ))
            settings = dict(sources=["test"], test_windows_per_source=2, prompt_tokens=2, requests=2)
            out = root / "run"
            build_inputs(root, out, settings, context=3)
            valid = np.fromfile(out / "data/packed/test/a/validation.bin", dtype="<u2")
            self.assertEqual(valid.tolist(), ids[:2].ravel().tolist())
            test = load_file(out / "test.safetensors")["ids"]
            self.assertEqual(test.tolist(), ids[2:, :4].tolist())


if __name__ == "__main__":
    unittest.main()
