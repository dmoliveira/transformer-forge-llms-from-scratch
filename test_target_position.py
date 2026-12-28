"""The optional supervised target must match the full-vocabulary next-token loss."""

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import torch
from safetensors.torch import save_file
from torch.nn import functional as F

from gpt.model import Config, build_model
from gpt.train import loss_on_batch


class TargetPosition(unittest.TestCase):
    def test_one_target_and_default_loss(self):
        torch.manual_seed(73)
        config = Config("gpt1", 40478, 8, 1, 8, 2, 0.0, 0.001, 2, 2, 1)
        model = build_model(config).eval()
        batch = torch.tensor([[1, 2, 3, 4, 5, 6, 7, 8, 9], [9, 8, 7, 6, 5, 4, 3, 2, 1]])
        expected = F.cross_entropy(model(batch[:, :4], last_only=True)[:, 0], batch[:, 4])
        self.assertTrue(torch.equal(loss_on_batch(model, batch, 4), expected))
        self.assertTrue(torch.equal(loss_on_batch(model, batch), model.loss(batch)))
        for invalid in (0, 9):
            with self.assertRaises(ValueError):
                loss_on_batch(model, batch, invalid)

    def test_trainers_report_supervised_target_count(self):
        binary = Path("rust/target/debug/transformer-forge")
        if not binary.is_file():
            self.skipTest("Build the Rust trainer for the paired CLI check")
        config = Config("gpt1", 40478, 8, 1, 8, 2, 0.0, 0.001, 2, 1, 1)
        torch.manual_seed(73)
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "config.json").write_text(json.dumps(vars(config)))
            save_file(build_model(config).state_dict(), root / "weights.safetensors")
            row = torch.arange(9, dtype=torch.long)
            save_file({"train": row.reshape(1, 1, 9), "validation": row.reshape(1, 9).clone()}, root / "plan.safetensors")
            env = os.environ.copy()
            torch_lib = str(Path(torch.__file__).parent / "lib")
            for key in ("DYLD_LIBRARY_PATH", "LD_LIBRARY_PATH"):
                env[key] = torch_lib + (":" + env[key] if env.get(key) else "")
            results = []
            for engine in ("python", "rust"):
                cmd = [sys.executable, "-m", "gpt.train"] if engine == "python" else [str(binary)]
                cmd += ["--config", str(root / "config.json"), "--weights", str(root / "weights.safetensors"), "--threads", "1"]
                if engine == "rust":
                    cmd.append("train")
                cmd += ["--batch-plan", str(root / "plan.safetensors"), "--steps", "1", "--micro-batch", "1",
                        "--eval-every", "1", "--eval-windows", "1", "--target-position", "4", "--metrics",
                        "--output", str(root / engine)]
                completed = subprocess.run(cmd, capture_output=True, text=True, env=env, timeout=120, check=True)
                self.assertIn("targets/update=1", completed.stdout)
                self.assertIn("targets/s=", completed.stdout)
                records = [json.loads(line) for line in (root / engine / "metrics.jsonl").read_text().splitlines()]
                results.append(records)
            for a, b in zip(*results, strict=True):
                field = "train_loss" if "train_loss" in a else "val_loss"
                self.assertAlmostEqual(a[field], b[field], places=4)


if __name__ == "__main__":
    unittest.main()
