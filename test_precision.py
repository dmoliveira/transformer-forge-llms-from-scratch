import unittest
from unittest.mock import patch

import numpy as np
import torch

from gpt.aligned_adam import AlignedAdam
from gpt.precision_report import differences, losses, match


class OptimizerComparison(unittest.TestCase):
    def test_aligns_with_float32_reference(self):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(4)
            a = torch.nn.Linear(3, 4)
            b = torch.nn.Linear(3, 4)
            b.load_state_dict(a.state_dict())
            candidate = AlignedAdam(a)
            native = torch.optim.Adam(b.parameters(), lr=0.0005)
            for _ in range(100):
                sample = torch.randn(6, 3)
                for layer, opt in [(a, candidate), (b, native)]:
                    opt.zero_grad()
                    layer(sample).square().sum().backward()
                    if opt is candidate:
                        opt.step(0.0005)
                    else:
                        torch.nn.utils.clip_grad_norm_(layer.parameters(), 1.0)
                        opt.step()
            for left, right in zip(a.parameters(), b.parameters(), strict=True):
                torch.testing.assert_close(left, right, rtol=0, atol=1e-6)

    def test_invalid_gradients(self):
        with self.assertRaises(ValueError):
            AlignedAdam(torch.nn.Linear(1, 2).double())
        layer = torch.nn.Linear(1, 2)
        opt = AlignedAdam(layer)
        with self.assertRaises(ValueError):
            opt.step(0.0001)
        layer.weight.grad = torch.full_like(layer.weight, float("nan"))
        with self.assertRaises(FloatingPointError):
            opt.step(0.0001)

    def test_comparability(self):
        sources = dict.fromkeys(["gpt/model.py", "gpt/train.py", "rust/src/model.rs", "rust/Cargo.lock"], "same")
        before = dict(settings={"steps": 900}, sources=sources, optimizer="Adam", initial="a")
        after = dict(before, settings={"steps": 900, "aligned_adam": True}, optimizer="Aligned Adam")
        match(before, after)
        for changed in [dict(after, initial="b"), dict(after, settings={"steps": 899, "aligned_adam": True})]:
            with self.assertRaises(ValueError):
                match(before, changed)

    def test_histories(self):
        good = [{"step": 0, "val_loss": 1.5}, {"step": 1, "train_loss": 1},
                {"step": 2, "train_loss": 0.5}]
        with self.assertRaises(ValueError):
            losses(good[:-1], 2)
        with self.assertRaises(ValueError):
            losses(good + [dict(step=3, train_loss=float("nan"))], 3)
        with patch("gpt.precision_report.weight_difference", return_value={}):
            series = [losses(good, 2), np.array([1.00001, 0.7])]
            self.assertEqual(differences([None, None], series)["first_above_0_0001"], 2)
            series[1] = series[0]
            self.assertIsNone(differences([None, None], series)["first_above_0_0001"])
