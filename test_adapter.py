"""Mechanics for the isolated Q/V experiments, using tiny deterministic fixtures."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from safetensors.torch import save_file

from gpt.fit_adapter import plan, predict
from gpt.aligned_adam import AlignedAdam
from gpt.model import Config, build_model
from gpt.qv import RANK, Update, active, attach, factors, merge, restore


def config(family):
    base = json.loads(Path("configs/gpt1-smoke.json").read_text())
    return Config(
        **dict(
            base,
            architecture=family,
            width=16,
            rotary=family == "gpt2",
            dropout=0.0,
            batch_size=8,
        )
    )


def tiny_inputs():
    rows = torch.arange(16 * 11).reshape(16, 11)
    rows[:, -3:-1] = torch.tensor([10, 11])
    rows[:, -1] = torch.arange(16) % 2
    return rows


class AdapterTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def test_low_rank_matches_explicit_matrix_and_preserves_keys(self):
        d = 8
        branch = Update(d, True)
        g = torch.Generator().manual_seed(937)
        w = torch.randn(3 * d, d, generator=g)
        x = torch.randn(3, 7, d, generator=g)
        with torch.no_grad():
            for p in branch.parameters():
                p.normal_(generator=g)
            packed = x @ w.T
            new = branch(x, packed)
            self.assertTrue(torch.equal(packed[:, :, d : 2 * d], new[:, :, d : 2 * d]))
            updated = w.clone()
            branch.merge(updated)
            self.assertTrue(torch.equal(w[d : 2 * d], updated[d : 2 * d]))
            torch.testing.assert_close(new, x @ updated.T, atol=1e-5, rtol=1e-5)

    def test_frozen_weights_and_patch_round_trip(self):
        for family in ("gpt1", "gpt2"):
            cfg = config(family)
            reference = build_model(cfg)
            batch = tiny_inputs()
            before = predict(reference, batch)
            for arm in ("body", "dense", "lora"):
                with self.subTest(family=family, arm=arm):
                    net = build_model(cfg)
                    net.load_state_dict(reference.state_dict())
                    initial = factors(cfg, 73) if arm == "lora" else None
                    attach(net, arm, initial)
                    self.assertTrue(torch.equal(before, predict(net, batch)))
                    trained = active(net)
                    self.assertNotIn("tokens.weight", trained)
                    if arm != "body":
                        expected = (
                            cfg.layers
                            * 2
                            * (cfg.width**2 if arm == "dense" else 2 * RANK * cfg.width)
                        )
                        self.assertEqual(
                            sum(p.numel() for p in trained.values()), expected
                        )
                    opt = AlignedAdam(net)
                    for _ in range(3):
                        opt.zero_grad()
                        predict(net, batch)[:, 0].sum().backward()
                        opt.step(0.002)
                    self.assertEqual(
                        opt.state_bytes()[0],
                        sum(p.numel() * 8 for p in trained.values()),
                    )
                    patch = {k: p.detach().clone() for k, p in trained.items()}
                    fresh = build_model(cfg)
                    fresh.load_state_dict(reference.state_dict())
                    restore(fresh, arm, patch)
                    branch = predict(net, batch)
                    self.assertFalse(torch.equal(before, branch))
                    if arm != "body":
                        merge(net)
                        with self.assertRaisesRegex(ValueError, "complete"):
                            merge(net)
                    torch.testing.assert_close(
                        predict(net, batch), branch, atol=1e-5, rtol=1e-5
                    )
                    for k, w in net.state_dict().items():
                        self.assertTrue(torch.equal(fresh.state_dict()[k], w))
                        old = reference.state_dict()[k]
                        if arm != "body" and k.endswith("qkv.weight"):
                            self.assertTrue(torch.equal(w.chunk(3)[1], old.chunk(3)[1]))
                            self.assertFalse(torch.equal(w, old))
                        elif arm != "body" or k == "tokens.weight":
                            self.assertTrue(torch.equal(w, old))
                    if arm == "lora":
                        self.assertTrue(
                            all(
                                not torch.equal(patch[k], v) for k, v in initial.items()
                            )
                        )

    def test_factor_seed_and_bad_state(self):
        cfg = config("gpt1")
        one = factors(cfg, 73)
        self.assertTrue(
            all(torch.equal(one[k], v) for k, v in factors(cfg, 73).items())
        )
        for failure in ("nonzero", "missing", "nan", "dtype", "shape"):
            broken = factors(cfg, 73)
            k = next(n for n in broken if n.endswith(".b"))
            if failure == "nonzero":
                broken[k].add_(1.0)
            if failure == "missing":
                del broken[k]
            if failure == "nan":
                broken[k].fill_(float("nan"))
            if failure == "dtype":
                broken[k] = broken[k].double()
            if failure == "shape":
                broken[k] = broken[k].T
            with self.assertRaises(ValueError):
                attach(build_model(cfg), "lora", broken)

    def test_order_and_choice_guards(self):
        cfg = config("gpt2")
        with TemporaryDirectory() as tmp:
            p = Path(tmp) / "plan.safetensors"
            for failure in (
                "",
                "label",
                "unpaired",
                "answer",
                "extra",
                "range",
                "batch",
            ):
                train = tiny_inputs()
                order = torch.arange(16).view(2, 8)
                spec = dict(train=train, validation=tiny_inputs(), order=order)
                if failure == "label":
                    train[0, -1] = 2
                if failure == "unpaired":
                    train[1, -1] = 0
                if failure == "answer":
                    train[1, -2] += 1
                if failure == "extra":
                    spec["test"] = tiny_inputs()
                if failure == "range":
                    order[0, 0] = 16
                if failure == "batch":
                    spec["order"] = order.T.contiguous()
                save_file(spec, p)
                if not failure:
                    self.assertTrue(torch.equal(plan(p, cfg, 2)[2], order))
                else:
                    with self.assertRaises(ValueError):
                        plan(p, cfg, 2)


if __name__ == "__main__":
    unittest.main()
