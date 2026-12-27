import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import torch

from gpt.data import Windows
from gpt.model import Config, build_model
from gpt.train import rate


class GptTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        torch.manual_seed(42)
        self.config = Config.load("configs/gpt1-smoke.json")
        self.model = build_model(self.config)

    def test_causality_and_sampling_projection(self):
        self.model.eval()
        a = torch.tensor([[1, 2, 3, 4]])
        b = torch.tensor([[1, 2, 9, 10]])
        torch.testing.assert_close(self.model(a)[:, :2], self.model(b)[:, :2])
        torch.testing.assert_close(self.model(a, last_only=True), self.model(a)[:, -1:])

    def test_tied_readout_and_backpropagation(self):
        self.assertEqual(sum(p.numel() for p in self.model.parameters()), 2692608)
        loss = self.model.loss(torch.tensor([[1, 2, 3, 4]]))
        loss.backward()
        for parameter in self.model.parameters():
            self.assertTrue(torch.isfinite(parameter.grad).all())
        self.assertGreater(self.model.tokens.weight.grad.norm().item(), 0)

    def test_pre_norm_and_scaled_residual(self):
        torch.manual_seed(42)
        model = build_model(Config.load("configs/gpt2-mini.json")).eval()
        self.assertEqual(sum(p.numel() for p in model.parameters()), 2692736)
        torch.testing.assert_close(model.tokens.weight, self.model.tokens.weight)
        for block, ref in zip(model.blocks, self.model.blocks):
            torch.testing.assert_close(block.projection.weight * 2, ref.projection.weight)
            torch.testing.assert_close(block.contract.weight * 2, ref.contract.weight)
        ids = torch.tensor([[3, 7, 11, 9]])
        torch.testing.assert_close(model(ids)[:, :2], model(ids[:, :2]))
        torch.testing.assert_close(model(ids)[:, -1:], model(ids, last_only=True))
        model.loss(ids).backward()
        self.assertGreater(model.final_norm.weight.grad.norm().item(), 0)

    def test_schedule(self):
        values = [rate(self.config, step, 100) for step in range(1, 101)]
        self.assertEqual(values[4], self.config.peak_lr)
        self.assertLess(values[-1], values[0])

    def test_windows_stay_within_shards(self):
        with TemporaryDirectory() as root:
            for i in range(2):
                shard = Path(root) / "packed" / "test" / str(i)
                shard.mkdir(parents=True)
                (shard / "manifest.json").write_text(json.dumps({}))
                np.arange(i * 100, i * 100 + 8, dtype="<u2").tofile(shard / "train.bin")
            data = Windows(root, ["test"], "train", 4)
            rows = data.batch(8, "cpu", fixed=True)
            self.assertEqual(data.size, 8)
            self.assertTrue((rows.diff() == 1).all())
            self.assertEqual(rows[:, 0].tolist(), [0, 1, 2, 3, 100, 101, 102, 103])


if __name__ == "__main__":
    unittest.main()
