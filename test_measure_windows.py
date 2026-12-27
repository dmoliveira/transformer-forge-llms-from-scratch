"""A 256-position model must score the same 32-target tests as the older models."""

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import torch
from safetensors.torch import save_file

from gpt.initial_weights import initialize
from gpt.model import Config

RUST = Path("rust/target/debug/transformer-forge")


@unittest.skipUnless(RUST.is_file(), "Build the Rust worker for the paired CLI check")
class MeasureWindows(unittest.TestCase):
    def test_paired_windows(self):
        torch.set_num_threads(1)
        with tempfile.TemporaryDirectory() as folder:
            config = Path("configs/gpt1-256.json")
            weights = Path(folder) / "init.safetensors"
            initialize(Config.load(config), 73, weights)
            path = Path(folder) / "input.safetensors"
            opts = ["--config", config, "--weights", weights, "--threads", "1"]
            for targets in (32, 256, 1, 0, 257):
                with self.subTest(targets=targets):
                    save_file({"ids": torch.arange(targets + 1)[None, :].contiguous()}, path)
                    results = []
                    for cmd in ([sys.executable, "-m", "gpt.measure", *opts], [RUST, *opts, "bench"]):
                        call = subprocess.run(
                            [*cmd, "--input", path], capture_output=True, text=True, timeout=180
                        )
                        if 1 <= targets <= 256:
                            self.assertEqual(call.returncode, 0, call.stderr)
                            row = json.loads(call.stdout)
                            self.assertEqual(row["tokens"], targets)
                            results.append(row)
                        else:
                            self.assertNotEqual(call.returncode, 0)
                            self.assertIn("within the model context", call.stderr)
                    if results:
                        a, b = results
                        self.assertAlmostEqual(a["loss"], b["loss"], places=5)
                        self.assertEqual((a["top1"], a["top5"]), (b["top1"], b["top5"]))
