import unittest
from dataclasses import replace

import torch

from gpt.model import Config, build_model, rotate
from gpt.reasoning import examples


class VariantTests(unittest.TestCase):
    def test_rotary_is_norm_preserving(self):
        x = torch.randn(1, 3, 9, 16)
        torch.testing.assert_close(rotate(x).norm(dim=-1), x.norm(dim=-1))
        torch.testing.assert_close(rotate(x)[:, :, 0], x[:, :, 0])

    def test_shared_block_passes_are_causal(self):
        torch.set_num_threads(1)
        config = replace(Config.load("configs/gpt1-smoke.json"), passes=2, rotary=True)
        model = build_model(config).eval()
        ids = torch.tensor([[1, 3, 4, 6]])
        torch.testing.assert_close(model(ids)[:, :3], model(ids[:, :3]))
        model.loss(ids).backward()
        self.assertIsNone(model.positions.weight.grad)
        self.assertGreater(model.blocks[0].qkv.weight.grad.norm().item(), 0)

    def test_ordering_pairs(self):
        pairs = list(examples("stuvwxyz", 128, 73))
        self.assertEqual(len(set(pairs)), 256)
        for first, second in zip(pairs[::2], pairs[1::2]):
            self.assertEqual(first[0].split("?")[0].split(".")[:2], second[0].split(".")[:2])
            self.assertEqual((first[1], second[1]), ("yes", "no"))
