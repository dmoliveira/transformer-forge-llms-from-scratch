import unittest

import torch

from model import TinyGPT
from train import batch, corpus, loss


class TransformerTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        self.model = TinyGPT()

    def test_next_byte_targets(self):
        train, _ = corpus()
        inputs, targets = batch(train, self.model.context)
        torch.testing.assert_close(inputs[:, 1:], targets[:, :-1])
        self.assertEqual(self.model(inputs).shape, (16, 48, 256))

    def test_future_bytes_cannot_change_prefix_logits(self):
        first = torch.tensor([list(b"Ada found a key")])
        second = torch.tensor([list(b"Ada found a map")])
        prefix = len(b"Ada found a ")
        torch.testing.assert_close(self.model(first)[:, :prefix], self.model(second)[:, :prefix])

    def test_training_reaches_attention_and_embeddings(self):
        train, _ = corpus()
        loss(self.model, *batch(train, self.model.context)).backward()
        for parameter in (self.model.blocks[0].attention.qkv.weight, self.model.tokens.weight):
            self.assertTrue(torch.isfinite(parameter.grad).all())
            self.assertGreater(parameter.grad.norm().item(), 0)

    def test_generation_beyond_context(self):
        prompt = "A" * self.model.context
        self.assertTrue(self.model.generate(prompt, count=3).startswith(prompt))


if __name__ == "__main__":
    unittest.main()
