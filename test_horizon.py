import dataclasses
import math
import tempfile
import unittest
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

from gpt.horizon import Horizon
from gpt.model import Config, build_model


def tiny(rotary=False):
    return Config(
        architecture="gpt2" if rotary else "gpt1",
        vocab_size=64,
        context=8,
        layers=1,
        width=8,
        heads=2,
        dropout=0.0,
        peak_lr=0.001,
        warmup=2,
        batch_size=2,
        epochs=1,
        rotary=rotary,
    )


class HorizonTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(880)

    def test_scalar_path_matches_explicit_average_and_adamw(self):
        for arm in ("free", "cosine"):
            cfg = tiny()
            model = torch.nn.Linear(1, 1)
            model.weight.data.fill_(0.75)
            model.bias.data.fill_(0.75)
            opt = Horizon(model, cfg, arm, 6)
            w = [0.75, 0.75]
            z = w.copy()
            x = w.copy()
            v = m = weight_sum = 0.0
            for t, g in enumerate([0.25, 0.3, -0.6, 0.05, 0.5, -0.12], 1):
                for p in model.parameters():
                    p.grad = torch.full_like(p, g)
                metrics = opt.update()
                eta = 0.001 * (
                    min(1, t / 2)
                    if arm == "free" or t <= 2
                    else (1 + math.cos(math.pi * (t - 3) / 4)) / 2
                )
                self.assertEqual(metrics["lr"], eta)
                weight_sum += eta * eta
                c = eta**2 / weight_sum
                v = 0.999 * v + 0.001 * g * g
                denom = math.sqrt(v / (1 - 0.999**t)) + 1e-8
                m = 0.9 * m + 0.1 * g
                for i, wd in enumerate((0.01, 0)):
                    if arm == "free":
                        z[i] -= eta * (g / denom + wd * w[i])
                        x[i] = (1 - c) * x[i] + c * z[i]
                        w[i] = 0.9 * x[i] + 0.1 * z[i]
                    else:
                        w[i] = (1 - eta * wd) * w[i] - eta * m / (1 - 0.9**t) / denom
                        x[i] = w[i]
                saved = [p.detach().clone() for p in model.parameters()]
                with opt.evaluation():
                    for p, ref in zip(model.parameters(), x, strict=True):
                        self.assertAlmostEqual(p.item(), ref, places=6)
                    with self.assertRaises(ValueError):
                        opt.update()
                for p, ref, s in zip(model.parameters(), w, saved, strict=True):
                    self.assertAlmostEqual(p.item(), ref, places=6)
                    self.assertTrue(torch.equal(p, s))
                self.assertEqual(metrics["state_bytes"], 16)

    def test_restart_twice_matches_one_full_trajectory(self):
        def advance(opt, data):
            losses = []
            for batch in data:
                opt.zero_grad()
                loss = opt.model.loss(batch)
                loss.backward()
                opt.update()
                losses.append(loss.item())
            return losses

        for rotary in (False, True):
            for arm in ("free", "cosine"):
                cfg = tiny(rotary)
                data = torch.randint(
                    cfg.vocab_size, (6, cfg.batch_size, cfg.context + 1)
                )
                a = Horizon(build_model(cfg), cfg, arm, 6)
                advance(a, data[:3])
                with tempfile.TemporaryDirectory() as directory:
                    path = Path(directory) / "restart.safetensors"
                    a.save(path)
                    b = Horizon(build_model(cfg), cfg, arm, 6)
                    b.restore(path, 3)
                    self.assertEqual(a.clock(), b.clock())
                    self.assertEqual(advance(a, data[3:]), advance(b, data[3:]))
                    self.assertEqual(a.clock(), b.clock())
                    with a.evaluation(), b.evaluation():
                        for x, y in zip(
                            a.model.parameters(), b.model.parameters(), strict=True
                        ):
                            self.assertTrue(torch.equal(x, y))
                    for k in a.params:
                        for x, y in zip(a.buffers[k], b.buffers[k], strict=True):
                            self.assertTrue(torch.equal(x, y))

    def test_rejects_bad_clock_and_incomplete_state_before_mutating(self):
        cfg = tiny()
        model = build_model(cfg)
        opt = Horizon(model, cfg, "free", 6)
        model.loss(torch.randint(64, (2, 9))).backward()
        opt.update()
        with tempfile.TemporaryDirectory() as directory:
            p = Path(directory) / "restart.safetensors"
            opt.save(p)
            with self.assertRaises(ValueError):
                opt.save(p)
            with self.assertRaises(ValueError):
                Horizon(build_model(cfg), cfg, "cosine", 6).restore(p, 1)
            with self.assertRaises(ValueError):
                Horizon(
                    build_model(cfg), dataclasses.replace(cfg, peak_lr=0.002), "free", 6
                ).restore(p, 1)
            for invalid in ("clock", "missing", "variance", "unknown", "dtype"):
                d = load_file(p)
                if invalid == "clock":
                    d["clock"][-1] = 0.0
                if invalid == "missing":
                    del d["aux.tokens.weight"]
                if invalid == "variance":
                    d["var.tokens.weight"][0, 0] = -1
                if invalid == "unknown":
                    d["unreviewed"] = torch.ones(1)
                if invalid == "dtype":
                    d["aux.tokens.weight"] = d["aux.tokens.weight"].double()
                tmp = Path(directory) / (invalid + ".safetensors")
                save_file(d, tmp)
                new = Horizon(build_model(cfg), cfg, "free", 6)
                before = [p.detach().clone() for p in new.model.parameters()]
                with self.assertRaises(ValueError):
                    new.restore(tmp, 1)
                self.assertEqual(new.count, 0)
                self.assertTrue(
                    all(
                        torch.equal(x, y)
                        for x, y in zip(before, new.model.parameters(), strict=True)
                    )
                )

    def test_validation_exception_restores_training_point(self):
        cfg = tiny()
        m = build_model(cfg)
        opt = Horizon(m, cfg, "free", 6)
        for _ in range(3):
            opt.zero_grad()
            m.loss(torch.randint(64, (2, 9))).backward()
            opt.update()
        saved = [p.detach().clone() for p in m.parameters()]
        with self.assertRaisesRegex(RuntimeError, "artificial"), opt.evaluation():
            self.assertFalse(m.training)
            self.assertFalse(torch.is_grad_enabled())
            self.assertTrue(
                any(
                    not torch.equal(x, y)
                    for x, y in zip(saved, m.parameters(), strict=True)
                )
            )
            raise RuntimeError("artificial")
        self.assertTrue(m.training)
        self.assertTrue(
            all(torch.equal(x, y) for x, y in zip(saved, m.parameters(), strict=True))
        )


if __name__ == "__main__":
    unittest.main()
