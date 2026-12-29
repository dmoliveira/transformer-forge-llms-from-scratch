import copy
import json
import unittest
from pathlib import Path

import numpy as np
import torch

from gpt.aligned_adam import AlignedAdam
from gpt.moment_design import budget, contrasts, history_keys, select_seeds
from gpt.moment_study import compare_tensors, subset
from gpt.train import loss_on_batch


class PairedOptimizer(unittest.TestCase):
    def test_row_metrics_preserve_loss_and_gradient(self):
        class Model(torch.nn.Embedding):
            def loss(self, seq):
                return torch.nn.functional.cross_entropy(
                    self(seq[:, :-1]).flatten(0, 1), seq[:, 1:].reshape(-1)
                )

        model = Model(5, 5)
        data = torch.tensor([[1, 2, 3, 3], [2, 2, 1, 0]])
        orig = loss_on_batch(model, data)
        orig.backward()
        grad = model.weight.grad.clone()
        model.zero_grad()
        windows = []
        measured = loss_on_batch(model, data, window_losses=windows)
        measured.backward()
        self.assertEqual(orig.item(), measured.item())
        self.assertTrue(torch.equal(grad, model.weight.grad))
        self.assertTrue(
            torch.allclose(windows[0], torch.stack([model.loss(r[None]) for r in data]))
        )

    def test_tiled_dense_reproduces_untiled(self):
        model = torch.nn.Module()
        model.tokens = torch.nn.Embedding(1030, 5)
        model.positions = torch.nn.Embedding(8, 5)
        model.bias = torch.nn.Parameter(torch.zeros(5))
        copies = [copy.deepcopy(model) for _ in range(3)]
        opt = [
            AlignedAdam(m, table_mode=mode)
            for m, mode in zip(copies, (None, "dense", "factored"), strict=True)
        ]
        for optimizer in opt:
            self.assertEqual(optimizer.state_bytes(), (0, 0))
        for _ in range(4):
            for m, o in zip(copies, opt, strict=True):
                o.zero_grad()
                (m.tokens.weight.square().sum() + m.bias.sum()).backward()
                o.step(0.0005)
            self.assertTrue(
                torch.equal(copies[0].tokens.weight, copies[1].tokens.weight)
            )
            self.assertTrue(torch.equal(copies[0].bias, copies[1].bias))
            self.assertEqual(opt[1].state_bytes(), ((1030 * 5 + 5) * 8, 1030 * 5 * 4))
            self.assertEqual(
                opt[2].state_bytes(), ((1030 * 5 + 10 + 1030 + 5) * 4, (1030 + 5) * 4)
            )
        self.assertFalse(torch.equal(copies[0].tokens.weight, copies[2].tokens.weight))
        with self.assertRaises(ValueError):
            AlignedAdam(torch.nn.Linear(4, 5), table_mode="dense")
        with self.assertRaises(ValueError):
            AlignedAdam(model, table_mode="typo")

    def test_budget_counts_only_active_parameters(self):
        model = {
            "parameters": 2692736,
            "config": {"vocab_size": 40478, "width": 64, "rotary": True, "context": 32},
        }
        dense = budget(model, "dense", 1024)
        low = budget(model, "factored", 1024)
        self.assertEqual(dense["state_bytes"], (2692736 - 2048) * 8)
        self.assertEqual(dense["state_bytes"] - low["state_bytes"], 10200200)
        self.assertEqual(low["reconstruction_tile_bytes"], 262144)
        self.assertEqual(low["table_square_bytes"], 10362368)
        self.assertEqual(dense["reconstruction_tile_bytes"], 0)

    def test_subset_preserves_order(self):
        cfg = {
            "sources": ["a", "b"],
            "train_per_source": 2,
            "batch": 2,
            "context": 3,
            "steps": 2,
        }
        full = np.arange(32).reshape(4, 2, 4)
        slots = np.array([0, 0, 0, 1, 0, 1, 1, 1])
        values, indices = subset(full, slots, cfg)
        self.assertEqual(indices.tolist(), [0, 1, 3, 5])
        np.testing.assert_array_equal(values.reshape(4, 4), full.reshape(8, 4)[indices])
        with self.assertRaises(ValueError):
            subset(full, np.zeros(8), cfg)
        with self.assertRaises(ValueError):
            subset(full, slots[:-1], cfg)

    def test_selection_honors_trainer_mean_and_lower_seed_tie(self):
        cfg = {"families": ["gpt1"], "selection_seeds": [7, 3, 4]}
        losses = {
            f"gpt1-{s}-factored-{t}": x
            for s, a, b in ((7, 1, 3), (3, 2, 2), (4, 0, 6))
            for t, x in (("python", a), ("rust", b))
        }
        self.assertEqual(select_seeds(cfg, losses)["gpt1"]["seed"], 3)
        losses["gpt1-7-factored-python"] = float("nan")
        with self.assertRaises(ValueError):
            select_seeds(cfg, losses)

    def test_pair_coverage(self):
        cfg = json.loads(Path("configs/moment-001.json").read_text())
        pairs = list(contrasts(cfg))
        self.assertEqual(len(pairs), 120)
        self.assertEqual(len(set(pairs)), 120)
        self.assertEqual(len(history_keys(cfg)), 24)

    def test_parity_rejects_invalid_tensors(self):
        a = {"tokens.weight": np.array([1, 2], dtype=np.float32)}
        b = {"tokens.weight": np.array([1, 3], dtype=np.float32)}
        self.assertEqual(compare_tensors(a, b)["values_changed"], 1)
        with self.assertRaises(ValueError):
            compare_tensors(a, {})
        b["tokens.weight"][0] = np.nan
        with self.assertRaises(ValueError):
            compare_tensors(a, b)
