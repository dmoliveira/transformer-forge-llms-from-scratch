"""Check arithmetic evaluation and fixed-budget prompts before a measured run."""

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

from safetensors.torch import load_file

from gpt.prompt_study import CONFIG, judge, prepare, questions
from gpt.tokenizer import load_tokenizer


class PromptStudy(unittest.TestCase):
    def setUp(self):
        self.cfg = json.loads(CONFIG.read_text())
        self.row = {"a": 13, "b": 15, "expected": 28}

    def test_balanced_distinct_questions(self):
        rows = questions(self.cfg)
        self.assertEqual(len(rows), 64)
        self.assertEqual([x["id"] for x in rows], list(range(64)))
        self.assertEqual(len({tuple(sorted((x["a"], x["b"]))) for x in rows}), 64)
        self.assertEqual(sum(x["group"] == "carry" for x in rows), 32)
        self.assertTrue(all(x["expected"] == x["a"] + x["b"] for x in rows))
        self.assertTrue(all(min(x["a"], x["b"]) >= 10 for x in rows))

    def test_answer_and_steps_are_scored_separately(self):
        examples = [
            ("28.", True, False),
            ("answer: 28", True, False),
            ("13+15=28", True, True),
            ("13+7=20, 20+8=28", True, True),
            ("13+7=21, 21+8=29. answer: 29", False, False),
            ("2+3=5. answer: 28", True, False),
            ("13+15=27", False, False),
            ("28.5", False, False),
            ("28,000", False, False),
            ("28 + 1", False, False),
            ("There is no answer.", False, False),
        ]
        for text, correct, proof in examples:
            with self.subTest(text=text):
                got = judge(text, self.row)
                self.assertEqual(got["correct"], correct)
                self.assertEqual(got["complete_proof"], proof)
        self.assertFalse(judge("28.5", self.row)["parsed"])
        self.assertFalse(judge("28,000", self.row)["parsed"])
        self.assertFalse(judge("13+7=21", self.row)["valid_steps"])

    def test_published_outcomes_and_backend_agreement(self):
        from gpt.prompt_audit import audit

        for study in ("prompt-001", "prompt-002"):
            folder = Path("docs/studies") / study
            with contextlib.redirect_stdout(io.StringIO()):
                audit(folder)
            report = json.loads((folder / "report.json").read_text())
            self.assertTrue(all(v["changed_outputs"] == 0 for v in report["parity"].values()))
            self.assertTrue(all(v["correct"] == 0 for v in report["runs"].values()))
        later = json.loads(Path("docs/studies/prompt-002/report.json").read_text())
        self.assertEqual(later["runs"]["gpt2-73-direct-python"]["parsed"], 29)
        self.assertEqual(later["runs"]["gpt2-73-worked-python"]["parsed"], 0)
        self.assertEqual(later["comparisons"]["gpt2-73-direct-to-worked-python"]["changed_outputs"], 64)

    def test_equal_tokens_without_truncation(self):
        tok = load_tokenizer(Path("datasets"))
        with tempfile.TemporaryDirectory() as folder:
            rows, width, counts = prepare(Path(folder), self.cfg, tok)
            self.assertEqual(len(rows), 64)
            self.assertLessEqual(width + self.cfg["generated_tokens"], 256)
            for condition in self.cfg["conditions"]:
                ids = load_file(str(Path(folder) / (condition + ".safetensors")))["ids"]
                self.assertEqual(tuple(ids.shape), (64, width))
                self.assertLessEqual(counts[condition]["max_tokens"], width)
                self.assertEqual(len(counts[condition]["sha256"]), 64)
                self.assertEqual((Path(folder) / (condition + ".safetensors")).stat().st_mode & 0o777, 0o600)


if __name__ == "__main__":
    unittest.main()
