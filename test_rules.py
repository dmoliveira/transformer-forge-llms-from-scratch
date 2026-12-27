import math
import random
import unittest
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from safetensors.numpy import save_file

from gpt.choice_report import weight_difference
from gpt.deduction import SOURCE, pairs, partition, theory_id
from gpt.rule_report import evaluated, paired_interval, training


class RuleDataTests(unittest.TestCase):
    def test_sources_are_pinned(self):
        self.assertRegex(SOURCE["revision"], r"^[0-9a-f]{40}$")
        self.assertIn("train-", SOURCE["shard"]["rfilename"])
        self.assertRegex(SOURCE["shard"]["lfs"]["sha256"], r"^[0-9a-f]{64}$")

    def test_theory_normalization(self):
        group = theory_id("Kai is tall. Kai is tall.   Rain is heavy.")
        other = theory_id("RAIN is Heavy. kai is tall.")
        self.assertEqual(group, other)
        self.assertEqual(partition(group), partition(other))
        self.assertNotEqual(theory_id("Rain is heavy."), group)
        with self.assertRaises(ValueError):
            theory_id(". .   ")

    def test_deduplication_and_conflicts(self):
        a = dict(context="A is big. A is red.", question="A is red.", label="entailment")
        b = dict(context="A is RED. a is big.", question="a IS  red.", label="entailment")
        c = dict(context=a["context"], question="A is blue.", label="not entailment")
        with TemporaryDirectory() as d:
            path = Path(d) / "train.parquet"
            pq.write_table(pa.Table.from_pylist([a, b, c]), path)
            stats = dict(rows=0, duplicates=0, theories=Counter())
            unique = list(pairs(path, stats))
            self.assertEqual([x[-1] for x in unique], ["yes", "no"])
            self.assertEqual(stats["duplicates"], 1)
            self.assertEqual(sum(stats["theories"].values()), 1)
            self.assertEqual(unique[0][0], unique[1][0])
            pq.write_table(pa.Table.from_pylist([a, dict(b, label="not entailment")]), path)
            with self.assertRaisesRegex(ValueError, "Conflicting"):
                list(pairs(path, stats))

    def test_selection_does_not_leak_answers(self):
        from gpt.rule_study import sample_pairs

        # A small synthetic token stream isolates marker and label handling.
        codes = {"Claim:": [80, 81], "Follows?": [90, 91], "yes": [685], "no": [664]}
        tokenizer = SimpleNamespace(
            encode=lambda w: SimpleNamespace(ids=codes[w]), token_to_id=lambda w: 239
        )
        header = [101, 81, 41, 42, 239, 40, 38, 239, 80, 81]
        yes = header + [41, 42, 239, 90, 91, 685, 239, 40477]
        # A suffix of an existing fact is not a complete literal match.
        no = header + [42, 239, 90, 91, 664, 239, 40477]
        source = np.array(yes + no, dtype="<u2")
        rows, groups, literal, lengths = sample_pairs(source, tokenizer, 1, 32, random.Random(0))
        self.assertEqual(rows.shape, (2, 35))
        self.assertEqual(len(groups), 1)
        self.assertEqual(sorted(lengths), [14, 15])
        self.assertFalse(np.isin(rows[:, :-3].numpy(), [685, 664]).any())
        self.assertEqual(rows[:, -5:-1].tolist(), [[90, 91, 685, 664]] * 2)
        self.assertEqual(literal.astype(int).tolist(), rows[:, -1].tolist())
        with self.assertRaises(ValueError):
            sample_pairs(source[:-1], tokenizer, 1, 32, random.Random(0))
        with self.assertRaises(ValueError):
            sample_pairs(source, tokenizer, 1, 14, random.Random(0))


class AuditTests(unittest.TestCase):
    def test_theory_bootstrap(self):
        c = np.array([True, False, False, True])
        result = paired_interval(c, ~c)
        self.assertEqual(result["delta_pp"], 0)
        self.assertEqual(result["interval_pp"], [0, 0])
        self.assertEqual(paired_interval(c, np.ones_like(c))["interval_pp"], [50, 50])
        with self.assertRaises(ValueError):
            paired_interval(c[:3], c[:3])

    def test_strata(self):
        labels = np.array([True, False, False, True])
        matches = np.array([True, False, False, False])
        record = dict(index=0, task="ruletaker", margins=[0.0] * 4, loss=math.log(2), ms=5.0)
        metrics, _, correct = evaluated([record], labels, matches, 4, np.ones_like(matches))
        self.assertEqual(metrics["both"], 0)
        self.assertEqual(metrics["decisions_per_s"], 800)
        self.assertEqual(metrics["negative"]["accuracy"], 0)
        self.assertEqual(metrics["other_positive"]["accuracy"], 100)
        self.assertEqual(metrics["explicit"]["n"], 1)
        self.assertIsNone(metrics["cropped"]["accuracy"])
        self.assertEqual(correct.tolist(), labels.tolist())
        for bad in (dict(record, comment="extra"), dict(record, index=4), dict(record, loss=0.0)):
            with self.assertRaises(ValueError):
                evaluated([bad], labels, matches, 4, matches)

    def test_training_trace_integrity(self):
        cfg = dict(steps=2, eval_every=2, batch=8)
        v = dict(step=0, task="ruletaker", validation_ms=6, val_loss=0.7, correct=7, n=16)
        t = dict(step=1, task="ruletaker", train_ms=2, train_loss=0.8, lr=0.001)
        data = [v, t, dict(t, step=2), dict(v, step=2)]
        self.assertEqual(training(data, cfg, 16)["examples_per_s"], 4000)
        with self.assertRaises(ValueError):
            training(data[:-1], cfg, 16)
        with self.assertRaises(ValueError):
            training(data, cfg, 8)

    def test_restored_model_audit(self):
        with TemporaryDirectory() as d:
            a, b = Path(d) / "a.safetensors", Path(d) / "b.safetensors"
            arr = np.array([1, 2, 3], np.float32)
            save_file({"w": arr}, a)
            self.assertEqual(weight_difference(a, a), dict(max_abs=0, changed=0, parameters=3))
            save_file({"w": arr + np.array([0, 0.5, 0], np.float32)}, b)
            self.assertEqual(weight_difference(a, b), dict(max_abs=0.5, changed=1, parameters=3))
            save_file({"w": arr[:2]}, b)
            with self.assertRaises(ValueError):
                weight_difference(a, b)


if __name__ == "__main__":
    unittest.main()
