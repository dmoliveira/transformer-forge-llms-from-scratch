"""Structural and numerical checks for the paired projection study."""

import copy
import json
import unittest
from pathlib import Path

import torch
from gpt.projection_design import (
    at_budget,
    check_probe,
    config_check,
    diagnose,
    trace_check,
    validation_pairs,
)

from gpt.aligned_adam import AlignedAdam
from gpt.moment_design import (
    budget,
    contrasts,
    history_keys,
    original_name,
    pair_key,
    select_seeds,
    summarize,
)


class ProjectionStudy(unittest.TestCase):
    def setUp(self):
        self.cfg = json.loads(
            (Path(__file__).parent / "configs/projection-001.json").read_text()
        )
        self.model = {
            "parameters": 2692608,
            "config": {
                "vocab_size": 40478,
                "width": 64,
                "rotary": False,
                "context": 32,
            },
        }
        self.plan = budget(self.model, "projected", 1024)
        self.steps = []
        for i in range(1, 49):
            refresh = i % 16 == 1
            self.steps.append(
                {
                    "step": i,
                    "train_ms": 250.0,
                    "train_cpu_ms": 150.0,
                    "optimizer_ms": 64.0,
                    "optimizer_cpu_ms": 35.0,
                    "refresh": refresh,
                    "captured": 0.75 if refresh else None,
                    "decomposition_ms": 32.0 if refresh else 0.0,
                    "decomposition_cpu_ms": 24.0 if refresh else 0.0,
                    "basis_bytes": 2048,
                    "table_first_bytes": 1295296,
                }
            )
        self.valid = [
            {"step": s, "val_loss": v}
            for s, v in zip((0, 16, 32, 48), (3.0, 2.0, 2.5, 1.75), strict=True)
        ]

    def test_shape_accounting_and_schedule(self):
        config_check(self.cfg)
        wrong = copy.deepcopy(self.cfg)
        wrong["projection"]["rank"] = 12
        with self.assertRaises(ValueError):
            config_check(wrong)
        dense = budget(self.model, "dense", 1024)
        self.assertEqual(self.plan["state_bytes"], 3408768)
        self.assertEqual(self.plan["table_first_bytes"], 1295296)
        self.assertEqual(self.plan["table_second_bytes"], 1295296)
        self.assertEqual(self.plan["basis_bytes"], 2048)
        self.assertEqual(dense["state_bytes"] - self.plan["state_bytes"], 18132096)
        self.assertEqual(self.plan["svd_output_bytes"], (40478 * 64 + 64 + 64 * 64) * 4)
        self.assertEqual(self.plan["reconstruction_tile_bytes"], 262144)
        self.model.update(parameters=2692736)
        self.model["config"]["rotary"] = True
        self.assertEqual(budget(self.model, "projected", 1024)["state_bytes"], 3393408)

    def test_control_and_reduced_state_on_real_optimizer(self):
        class Tiny(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.tokens = torch.nn.Embedding(18, 12)
                self.bias = torch.nn.Parameter(torch.zeros(3))
                self.positions = torch.nn.Parameter(torch.ones(3, 3))

        base = Tiny()
        dense = copy.deepcopy(base)
        low = AlignedAdam(base, table_mode="projected")
        control = AlignedAdam(dense, table_mode="dense")
        self.assertEqual(low.state_bytes(), (0, 0))
        self.assertFalse(low.projection_metrics())
        for i in range(1, 19):
            for m, o in ((base, low), (dense, control)):
                o.zero_grad()
                (m.tokens.weight.square().mean() + m.bias.sum()).backward()
                o.step(0.001)
            self.assertTrue(torch.equal(base.positions, dense.positions))
            self.assertTrue(torch.allclose(base.bias, dense.bias, atol=1e-7))
            self.assertEqual(
                low.state_bytes(), ((2 * 18 * 8 + 12 * 8 + 6) * 4, 18 * 8 * 4)
            )
            self.assertEqual(low.projection_metrics()["refresh"], i in (1, 17))
            self.assertEqual(low.projection_metrics()["basis_bytes"], 12 * 8 * 4)
        self.assertFalse(torch.equal(base.tokens.weight, dense.tokens.weight))

    def test_time_cutoffs_use_latest_completed_check(self):
        cuts = at_budget(self.steps, self.valid)
        self.assertEqual(
            [r["step"] for r in cuts], [0, 0, 16, 32, 48, 48, 48, 48, 48, 48]
        )
        self.assertEqual([r["loss"] for r in cuts[:5]], [3.0, 3.0, 2.0, 2.5, 1.75])
        self.assertEqual(sum(r["complete"] for r in cuts), 6)
        self.steps[0]["train_ms"] += 0.5
        self.assertEqual(at_budget(self.steps, self.valid)[2]["step"], 0)

    def test_capture_and_timing_checked(self):
        result = diagnose("projected", self.steps, self.valid, self.plan)
        self.assertEqual(result["mean_capture"], 0.75)
        self.assertEqual(result["scheduled"]["train_ms"]["n"], 3)
        self.assertEqual(result["ordinary"]["optimizer_cpu_ms"]["n"], 45)
        self.assertEqual(result["svd"]["decomposition_ms"]["total_ms"], 96)
        with self.assertRaises(ValueError):
            trace_check(self.steps[0], self.plan, False)
        for k, v in (
            ("captured", float("nan")),
            ("captured", 1.1),
            ("decomposition_ms", 67),
            ("refresh", False),
            ("basis_bytes", 0),
            ("train_cpu_ms", 5),
        ):
            with self.subTest(k=k), self.assertRaises(ValueError):
                trace_check({**self.steps[0], k: v}, self.plan, True)
        with self.assertRaises(ValueError):
            trace_check({**self.steps[1], "decomposition_ms": 0.02}, self.plan, True)

    def test_history_uses_unique_keys_and_same_trainer(self):
        older = history_keys(self.cfg)
        self.assertEqual(len({original_name(k) for k in older}), 48)
        pairs = list(contrasts(self.cfg))
        self.assertEqual(len(set(pair_key(*r) for r in pairs)), 168)
        for kind, a, b in pairs:
            if kind in ("trainer", "runtime"):
                continue
            self.assertEqual(a.split("-")[:2], b.split("-")[:2])
            self.assertEqual(a.split("-")[-2:], b.split("-")[-2:])
            if "prior_" in kind:
                self.assertIn(a, older)
                self.assertNotIn(b, older)

    def test_tied_validation_and_previous_curves(self):
        r = {
            "config_sha256": "a",
            "plan_sha256": "b",
            "validation": self.valid,
            "mean_loss": 1.0,
            "state_bytes": 11,
            "peak_rss_mib": 42.0,
        }
        runs = {
            f"{f}-{s}-{a}-{t}": r
            for f in self.cfg["families"]
            for s in self.cfg["selection_seeds"]
            for a in self.cfg["arms"]
            for t in ("python", "rust")
        }
        old = {k.replace("-projected-", "-factored-"): v for k, v in runs.items()}
        changes = validation_pairs(runs, old)
        self.assertEqual(len(changes), 192)
        self.assertTrue(all(q["delta"] == 0 for q in changes))
        loss = {k: 1.0 for k in runs if "-projected-" in k}
        selected = select_seeds(self.cfg, loss)
        self.assertEqual(selected["gpt1"]["seed"], 73)
        entries = list(history_keys(self.cfg)) + [
            k + "-" + e for k in runs for e in ("python", "rust")
        ]
        scores = {
            k: {
                "aggregate": {
                    "loss": 3.0 + int("-projected-" in k),
                    "top1": 0.31,
                    "top5": 0.71,
                },
                "original_four_loss": 2.0,
                "sources": {s: {"loss": 3.0} for s in self.cfg["sources"]},
            }
            for k in entries
        }
        summary = summarize({"settings": self.cfg}, runs, scores)
        self.assertEqual(summary["gpt2"]["delta"]["loss"], 1.0)
        self.assertEqual(summary["gpt1"]["mean"]["prior_dense"]["loss"], 3.0)
        old["gpt1-73-dense-rust"] = {**r, "plan_sha256": "c"}
        with self.assertRaises(ValueError):
            validation_pairs(runs, old)

    def test_bad_shared_basis_and_unmeasured_refresh_are_rejected(self):
        core = {
            "refresh": True,
            "first_bytes": 1295296,
            "table_second_bytes": 1295296,
            "basis_bytes": 2048,
            "max_abs": 0.0,
            "mean_abs": 0.0,
            "values_changed": 0,
        }
        item = {
            "shape": [40478, 64],
            "rank": 8,
            "max_orthogonality_error": 0.0,
            "input_sha256": "0" * 64,
            "output_sha256": "1" * 64,
            "basis_sha256": "2" * 64,
            "log_sha256": "3" * 64,
            "captured": 0.5,
            "direct_capture": 0.5,
            "vs_worker": 0.0,
            "shared": {
                **core,
                "mode": "shared",
                "captured": None,
                "decomposition_ms": 0.0,
                "decomposition_cpu_ms": 0.0,
            },
            "native": {
                **core,
                "mode": "native",
                "captured": 0.5,
                "decomposition_ms": 2.0,
                "decomposition_cpu_ms": 1.0,
            },
        }
        check_probe(item, self.plan)
        for field in ("max_orthogonality_error", "vs_worker", "direct_capture"):
            with self.assertRaises(ValueError):
                check_probe({**item, field: 0.1}, self.plan)
        for mode, changes in (
            ("shared", {"decomposition_ms": 0.1}),
            ("native", {"decomposition_cpu_ms": 0.0}),
            ("native", {"max_abs": 0.01}),
        ):
            with self.assertRaises(ValueError):
                check_probe({**item, mode: {**item[mode], **changes}}, self.plan)


if __name__ == "__main__":
    unittest.main()
