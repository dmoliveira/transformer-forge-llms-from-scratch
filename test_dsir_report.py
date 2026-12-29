import io
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from gpt.benchmark import digest, write
from gpt.dsir_audit import audit_efficiency, check_clock
from gpt.dsir_data import read
from gpt.dsir_logits import compare_logits
from gpt.dsir_report import compare, contrasts, generate, score, summarize
from gpt.dsir_study import CONFIG, labels
from gpt.report import timing


class DSIREvidenceTests(unittest.TestCase):
    def test_coverage_loss_is_flagged_even_when_totals_match(self):
        before, after = [True, False], [False, True]
        verdict = {
            "extra_turns": 0,
            "passed": False,
            "gained": 1,
            "lost": 1,
            "flags": [{"code": "accuracy_regression", "lost_task_count": 1}],
        }
        audit_efficiency(verdict, before, after)
        for field in ({"extra_turns": 1}, {"lost": 0}, {"passed": True}, {"flags": []}):
            with self.assertRaises(ValueError):
                audit_efficiency({**verdict, **field}, before, after)

    def test_full_logit_changes_can_leave_top_token_unchanged(self):
        a = torch.tensor([[[2.0, 1.0], [0.0, 1.0]]])
        b = torch.tensor([[[2.0, 0.0], [1.0, 0.0]]])
        self.assertEqual(
            compare_logits(a, b),
            {
                "count": 4,
                "max_abs": 1.0,
                "mean_abs": 0.75,
                "top1_changed": 1,
                "nonidentical": 3,
            },
        )
        self.assertEqual(compare_logits(a, a)["nonidentical"], 0)
        with self.assertRaisesRegex(ValueError, "nonfinite"):
            compare_logits(a, b * torch.nan)
        with self.assertRaisesRegex(ValueError, "Incompatible"):
            compare_logits(a, b[:, :1])

    def test_contrasts_only_use_matching_family_and_seed(self):
        config = read(CONFIG)
        comparisons = list(contrasts(config))
        scored = {
            label + "-" + e for label in labels(config) for e in ("python", "rust")
        }
        self.assertEqual(len(comparisons), 394)
        self.assertEqual(len({k for k, _, _ in comparisons}), 394)
        for name, a, b in comparisons:
            self.assertIn(a, scored)
            self.assertIn(b, scored)
            self.assertEqual(a.split("-")[0], b.split("-")[0])
            if name.endswith("-runtimes"):
                self.assertEqual(a.rsplit("-", 1)[0], b.rsplit("-", 1)[0])
            if name.endswith("-trainers"):
                self.assertEqual(a.rsplit("-", 2)[0], b.rsplit("-", 2)[0])
                self.assertEqual(a.split("-")[-1], b.split("-")[-1])
            if name.endswith(("-vs-uniform", "-vs-dsir")):
                self.assertEqual(a.split("-")[1], b.split("-")[1])
                self.assertEqual(a.rsplit("-", 2)[1:], b.rsplit("-", 2)[1:])

    def test_equal_accuracy_can_conceal_changes(self):
        scores = np.array([[1.0, 2.0]])
        a = np.array([[True, False]])
        ranks = np.array([[[2, 4], [2, 4]]])
        changed = ranks.copy()
        changed[0, 1, :] = [4, 2]
        result = compare((scores, a, ranks), (scores, ~a, changed), a, ~a)
        self.assertEqual(result["lost"], 1)
        self.assertEqual(result["gained"], 1)
        self.assertEqual(result["top1_changed"], 1)
        self.assertEqual(result["generated_changed_rows"], 1)
        self.assertEqual(result["generated_changed_positions"], 2)

    def test_seeds_arent_duplicated_by_backends(self):
        config = read(CONFIG)
        rows = {}
        for name in labels(config):
            delta = 1 if "-dsir-" in name else 0
            for engine in ("python", "rust"):
                val = delta + float(engine == "rust")
                rows[name + "-" + engine] = {
                    "aggregate": {"loss": val, "top1": 3, "top5": 4},
                    "sources": {s: {"loss": val} for s in config["sources"]},
                    "worst_loss": val,
                    "original_four_loss": val,
                }
        report = summarize(config, rows)
        for family in config["families"]:
            result = report[family]["contrasts"]["dsir_vs_uniform"]
            self.assertEqual(len(result["seeds"]), 4)
            self.assertEqual(result["loss"], 1)
            self.assertEqual(result["sources_improved"], 0)
            self.assertEqual(result["seeds_improved"], 0)
            self.assertEqual(report[family]["policies"]["dsir"]["loss"], 1.5)

    def test_latency_recomputed_without_rounding(self):
        samples = [0.4, 0.8, 0.7, 0.5, 0.6, 0.1]
        clock = timing(samples)
        self.assertEqual([clock[k] for k in ("p50", "p95", "p99")], [0.5, 0.8, 0.8])
        check_clock({"latency": clock}, samples)
        with self.assertRaisesRegex(ValueError, "nearest-rank"):
            check_clock({"latency": {**clock, "p95": 0.79}}, samples)

    def test_warmup_and_token_privacy(self):
        cfg = {**read(CONFIG), "sources": ["a", "b"], "batch": 1}
        meta = {
            "settings": cfg,
            "prompts_sha256": "prompts",
            "evaluation": {"test": {"sha256": "inputs"}},
        }
        rows = np.array([np.arange(33), np.arange(33, 66)])

        def log(folder, key, items, sha):
            path = folder / (key + ".jsonl")
            path.write_text("".join(json.dumps(x) + "\n" for x in items))
            write(
                folder / (key + ".json"),
                {"log_sha256": digest(path), "input_sha256": sha},
            )

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            scores = []
            for i in range(3):
                scores.append(
                    {
                        "warmup": i == 0,
                        "rows": 1,
                        "ms": 100 if i == 0 else 5 * i,
                        "cpu_ms": 3,
                        "losses": [i + 1.0] * 32,
                        "ranks": [1, 2, 3, 4, 5] * 32,
                    }
                )
            log(root, "mini-score-python", scores, "inputs")
            info = io.BytesIO()
            result, _ = score(root, meta, "mini-score-python", rows, io.BytesIO(), info)
            self.assertEqual(result["latency"]["total_ms"], 15)
            self.assertEqual(result["aggregate"]["loss"], 2.5)
            self.assertEqual(result["sources"]["a"]["hits5"], 5)
            self.assertNotIn(b'"ranks"', info.getvalue())
            out = io.BytesIO()
            log(
                root,
                "mini-generate-rust",
                [
                    {
                        "index": i,
                        "tokens": [r[8:24].tolist()],
                        "ms": 6,
                        "first_ms": 1,
                        "cpu_ms": 5,
                    }
                    for i, r in enumerate(rows)
                ],
                "prompts",
            )
            gen, _ = generate(root, meta, "mini-generate-rust", rows, io.BytesIO(), out)
            self.assertEqual(
                (gen["input_tokens"], gen["output_tokens"], gen["exact_sequences"]),
                (16, 32, 2),
            )
            self.assertNotIn(b'"tokens"', out.getvalue())
            self.assertEqual(
                len(json.loads(out.getvalue().splitlines()[0])["sha256"]), 64
            )
            with self.assertRaisesRegex(ValueError, "Mismatched split"):
                score(
                    root,
                    {**meta, "evaluation": {"test": {"sha256": "other"}}},
                    "mini-score-python",
                    rows,
                    io.BytesIO(),
                )
