"""Verify the moment-study integrity checks against deliberately corrupted records."""

import copy
import json
import unittest
from pathlib import Path

from gpt.model import Config
from gpt.moment_audit import validate_trace
from gpt.moment_design import budget
from gpt.report import timing
from gpt.train import rate


class TraceChecks(unittest.TestCase):
    def setUp(self):
        self.cfg = cfg = json.loads(Path("configs/moment-001.json").read_text())
        self.model = model = json.loads(
            Path("docs/studies/dsir-001/report.json").read_text()
        )["metadata"]["models"]["gpt1"]
        self.plan = {"sha256": "fixture", "source_order": list(range(12)) * 32}
        state = budget(model, "factored", cfg["optimizer"]["tile_rows"])
        trace = []
        valid = []
        for step in range(49):
            if step:
                trace.append(
                    {
                        "step": step,
                        "train_loss": 2.0,
                        "window_losses": [2.0] * 8,
                        "train_ms": 50.0,
                        "optimizer_ms": 10.0,
                        "optimizer_cpu_ms": 8.0,
                        "lr": rate(Config(**model["config"]), step, 48),
                        "state_bytes": state["state_bytes"],
                        "table_second_bytes": state["table_second_bytes"],
                    }
                )
            if not step % 16:
                record = {"step": step, "val_loss": 3.0, "validation_ms": 200.0}
                valid.append(record)
                trace.append({**record, "window_losses": [3.0] * 192})
        self.trace = trace
        self.info = {
            **state,
            "plan_sha256": "fixture",
            "config_sha256": model["config_sha256"],
            "weight_bytes": model["weight_bytes"],
            "steps": 48,
            "supervised_targets": 12288,
            "validation": valid,
            "latency": timing([50.0] * 48),
            "validation_latency": timing([200.0] * 4),
            "optimizer_latency": timing([10.0] * 48),
            "optimizer_cpu": timing([8.0] * 48),
            "steady_optimizer_cpu": timing([8.0] * 47),
            "targets_per_s": 5120.0,
            "first_optimizer_ms": 10.0,
            "first_loss": 2.0,
            "final_loss": 2.0,
            "mean_loss": 2.0,
            "last_25": 2.0,
            "sources": {
                s: {"train_windows": 32, "train_loss": 2.0, "validation": [3.0] * 4}
                for s in cfg["sources"]
            },
        }

    def verify(self, info, trace):
        return validate_trace(self.cfg, self.model, self.plan, "factored", info, trace)

    def test_complete_trace_and_corrupted_updates(self):
        self.assertEqual(self.verify(self.info, self.trace), [2.0] * 48)
        for field, change in (
            ("lr", 0.1),
            ("state_bytes", 4),
            ("optimizer_ms", 100),
            ("table_second_bytes", 4),
        ):
            with self.subTest(field=field), self.assertRaises(ValueError):
                trace = copy.deepcopy(self.trace)
                trace[3][field] += change
                self.verify(self.info, trace)

    def test_aggregate_can_hide_swapped_data(self):
        trace = copy.deepcopy(self.trace)
        trace[1]["window_losses"][0:2] = [1.0, 3.0]
        with self.assertRaisesRegex(ValueError, "Dataset means"):
            self.verify(self.info, trace)
        trace = copy.deepcopy(self.trace)
        trace[0]["window_losses"].pop()
        with self.assertRaisesRegex(ValueError, "Window loss"):
            self.verify(self.info, trace)

    def test_mutated_clock_and_training_budget(self):
        info = copy.deepcopy(self.info)
        info["optimizer_latency"]["p99"] += 0.01
        with self.assertRaisesRegex(ValueError, "nearest-rank"):
            self.verify(info, self.trace)
        with self.assertRaisesRegex(ValueError, "Training inputs"):
            self.verify({**self.info, "supervised_targets": 12287}, self.trace)
