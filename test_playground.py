import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from safetensors.torch import save_file

from gpt.model import Config, build_model
from gpt.playground import RUST, tokens


class StreamingTests(unittest.TestCase):
    def test_streaming_reproducibility(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            config = root / "config.json"
            config.write_bytes(Path("configs/gpt1-smoke.json").read_bytes())
            model = build_model(Config.load(config))
            save_file(model.state_dict(), root / "weights.safetensors")

            def run(backend, cache=False):
                stream = tokens(root, backend, [1, 2, 3], 5, 0.8, 42, cache)
                self.assertIsNone(next(stream))
                return list(stream)

            result = run("python")
            self.assertEqual(len(result), 5)
            self.assertEqual(result, run("python"))
            self.assertEqual(result, run("python", True))
            if RUST.is_file():
                self.assertEqual(result, run("rust"))
                self.assertEqual(result, run("rust", True))
