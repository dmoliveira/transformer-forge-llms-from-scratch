"""Selection and replay rules independent of any fitted language model."""

import json
import unittest
from itertools import product
from pathlib import Path

from gpt.horizon_design import (
    ARMS,
    ENGINES,
    inspect,
    points,
    protocol,
    search_jobs,
    select_rates,
    select_seeds,
)

CFG = json.loads(Path("configs/horizon-001.json").read_text())


class Design(unittest.TestCase):
    def test_no_tuned_order_in_held_out_choice(self):
        protocol(CFG, CFG)
        with self.assertRaises(ValueError):
            protocol(dict(CFG, rates={"low": 0.001}), CFG)
        entries = {k: 1.0 for k, *_ in search_jobs(CFG)}
        self.assertEqual(len(entries), 16)
        self.assertTrue(
            all(c["key"] == "low" for c in select_rates(CFG, entries).values())
        )
        entries["gpt1-high-free-python"] = 0.0
        self.assertEqual(select_rates(CFG, entries)["gpt1-free"]["key"], "high")
        entries.pop("gpt1-low-free-rust")
        with self.assertRaises(ValueError):
            select_rates(CFG, entries)
        losses = {
            f"{f}-{s}-{a}-{t}": float(s)
            for f, s, a, t in product(
                CFG["families"], CFG["selection_seeds"], ARMS, ENGINES
            )
        }
        verdict = select_seeds(CFG, losses)
        self.assertTrue(all(c["seed"] == 137 for c in verdict["by_arm"].values()))
        losses["gpt1-211-free-rust"] = 0.0
        self.assertEqual(select_seeds(CFG, losses)["selected"]["gpt1"]["seed"], 211)
        losses.pop("gpt2-73-free-python")
        with self.assertRaises(ValueError):
            select_seeds(CFG, losses)

    def test_schedule_and_averaging(self):
        a, b = (list(points(CFG, arm, 0.001)) for arm in ARMS)
        self.assertEqual(len(a), 48)
        self.assertEqual([i[0] for i in a[:25]], [i[0] for i in b[:25]])
        self.assertTrue(all(i[0] == 0.001 for i in b[23:]))
        self.assertTrue(all(i[1:] == (0.0, 0.0) for i in a))
        self.assertLess(a[-1][0], 0.0001)
        self.assertEqual(b[0][2], 1.0)
        self.assertGreater(b[-1][2], 1 / 48)
        self.assertAlmostEqual(b[-1][1], sum(r[0] * r[0] for r in b))

    def test_measured_crossing_and_controlled_restart(self):
        model = {"parameters": 100, "config": {"rotary": False}}
        plan = {"source_order": list(range(12)) * 32}
        records = []
        vals = {0: 5.0, 16: 5.1, 32: 4.985, 48: 4.988}

        def val(i):
            return {
                "step": i,
                "val_loss": vals[i],
                "ms": 10,
                "cpu_ms": 5,
                "window_losses": [vals[i]] * 192,
            }

        records.append(val(0))
        for i, (eta, weight, fraction) in enumerate(points(CFG, "free", 0.001), 1):
            records.append(
                {
                    "step": i,
                    "train_loss": 5,
                    "ms": 2,
                    "cpu_ms": 1,
                    "window_losses": [5] * 8,
                    "lr": eta,
                    "average_weight": weight,
                    "average_fraction": fraction,
                    "state_bytes": 800,
                    "optimizer_ms": 1,
                    "optimizer_cpu_ms": 0.5,
                }
            )
            if i in vals:
                records.append(val(i))
        measured = inspect(CFG, model, plan, "free", 0.001, records, "full")
        self.assertEqual(
            measured["crossing"], {"step": 32, "wall_ms": 94, "cpu_ms": 47}
        )
        self.assertEqual(measured["temporary_eval_bytes"], 400)
        self.assertEqual(len(measured["training_sources"]), 12)
        self.assertEqual(measured["tokens"], 12288)
        self.assertIsNone(
            inspect(
                dict(CFG, improvement_target=1.0),
                model,
                plan,
                "free",
                0.001,
                records,
                "full",
            )["crossing"]
        )
        later = [r for r in records if r["step"] > 24]
        self.assertEqual(
            inspect(CFG, model, plan, "free", 0.001, later, "restart")["steps"], 24
        )
        later[0]["average_weight"] = 0.0
        with self.assertRaises(ValueError):
            inspect(CFG, model, plan, "free", 0.001, later, "restart")


if __name__ == "__main__":
    unittest.main()
