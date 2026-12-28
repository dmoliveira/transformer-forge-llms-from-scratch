"""The optional supervised target must match the full-vocabulary next-token loss."""

import unittest

import torch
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


if __name__ == "__main__":
    unittest.main()
