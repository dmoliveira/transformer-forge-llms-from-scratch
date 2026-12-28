"""Check split construction and held-out screening before rehearsal runs."""

import json
import unittest
from pathlib import Path

import numpy as np

from gpt.practice_study import splits
from gpt.prompt_study import questions
from gpt.rehearsal_study import (
    POOL,
    fingerprints,
    fresh_questions,
    sampled_language,
    source_map,
)
from gpt.tokenizer import load_tokenizer


class Rehearsal(unittest.TestCase):
    def test_fresh_bank_is_balanced_deterministic_and_outside_training(self):
        cfg = json.loads(Path("configs/rehearsal-001.json").read_text())
        tokenizer = load_tokenizer(Path("datasets"))
        fresh = fresh_questions(cfg["fresh_question_seed"], tokenizer, cfg["prompt_tokens"])
        self.assertEqual(fresh, fresh_questions(cfg["fresh_question_seed"], tokenizer, cfg["prompt_tokens"]))
        self.assertEqual(len(fresh), 64)
        self.assertEqual(sum(q["group"] == "carry" for q in fresh), 32)
        practice = json.loads(Path("configs/practice-001.json").read_text())
        old = questions(json.loads(Path("configs/prompt-002.json").read_text()))
        train, valid = splits(practice, old)
        pairs = {tuple(sorted((q["a"], q["b"]))) for q in fresh}
        earlier = {tuple(sorted((a, b))) for a, b, _ in train + valid}
        earlier |= {tuple(sorted((q["a"], q["b"]))) for q in old}
        self.assertEqual(len(pairs), 64)
        self.assertFalse(pairs & earlier)
        for q in fresh:
            a, b = sorted((q["a"], q["b"]))
            self.assertTrue(10 <= a < 30 and 50 <= b < 70)
            self.assertEqual(len(tokenizer.encode(str(q["expected"])).ids), 1)

    def test_screen_checks_all_overlapping_token_spans(self):
        pool = np.arange(200, dtype="<u2")
        sources = np.asarray([0] * 100 + [1] * 100, dtype=np.uint8)
        banned = fingerprints([pool[10:43]])
        rows, starts, rejected = sampled_language(pool, sources, banned, 30, 19)
        self.assertEqual(len(rows), 30)
        for row, start in zip(rows, starts, strict=True):
            self.assertFalse(fingerprints([row]) & banned)
            self.assertEqual(sources[start], sources[start + 32])
        self.assertGreater(sum(rejected.values()), 0)

    def test_source_reconstruction_matches_manifest(self):
        manifest = json.loads(Path("runs/paired-006/pools/logic/packed/blend/v1/manifest.json").read_text())
        names, sources = source_map(manifest)
        self.assertEqual(len(sources), POOL)
        self.assertEqual(dict(zip(names, np.bincount(sources, minlength=len(names)).tolist(), strict=True)),
                         manifest["tokens"])


if __name__ == "__main__":
    unittest.main()
