"""Check split isolation and exact numeric targets for arithmetic practice."""

import json
import unittest
from pathlib import Path

from gpt.practice_study import splits, window
from gpt.prompt_study import questions
from gpt.tokenizer import load_tokenizer


class Practice(unittest.TestCase):
    def test_operand_pairs_are_disjoint_and_target_is_correct(self):
        cfg = json.loads(Path("configs/practice-001.json").read_text())
        heldout = questions(json.loads(Path("configs/prompt-002.json").read_text()))
        train, valid = splits(cfg, heldout)
        self.assertEqual((len(train), len(valid), len(heldout)), (692, 64, 64))
        tok = load_tokenizer(Path("datasets"))
        for a, b, _ in train + valid:
            row = window(tok, a, b, cfg)
            self.assertEqual(len(row), 33)
            self.assertEqual(row[28], tok.encode(str(a + b)).ids[0])
        train_pairs = {tuple(sorted((a, b))) for a, b, _ in train}
        validation_pairs = {tuple(sorted((a, b))) for a, b, _ in valid}
        test_pairs = {tuple(sorted((r["a"], r["b"]))) for r in heldout}
        self.assertFalse(train_pairs & validation_pairs)
        self.assertFalse(train_pairs & test_pairs)
        self.assertFalse(validation_pairs & test_pairs)


    def test_public_report_and_baselines(self):
        from gpt.practice_audit import audit

        site = Path("docs/studies/practice-001")
        audit(site)
        checks = json.loads((site / "audit.json").read_text())
        self.assertEqual(checks["training_updates"], 3200)
        self.assertEqual(checks["generation_outcomes"], 1536)
        self.assertEqual(checks["runtime_sequence_changes"], 0)
        report = json.loads((site / "report.json").read_text())
        self.assertEqual(report["constant_baseline"]["correct"], 2)
        self.assertEqual(report["constant_baseline"]["model_calls"], 0)
        for model, expected, loss in (("gpt1", 2, 1.0527), ("gpt2", 3, 1.1508)):
            for trainer in ("python", "rust"):
                for engine in ("python", "rust"):
                    row = report["generation"][f"{model}-{trainer}-direct-{engine}"]
                    self.assertEqual((row["baseline_correct"], row["correct"], row["parsed"]), (0, expected, 64))
                    self.assertAlmostEqual(report["language"][f"{model}-{trainer}-language-{engine}"]["delta"], loss, places=3)
        efficiency = json.loads((site / "efficiency.json").read_text())
        self.assertEqual(len(efficiency["results"]), 56)
        self.assertEqual(sum(not item["passed"] for item in efficiency["results"].values()), 8)


if __name__ == "__main__":
    unittest.main()
