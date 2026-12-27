import itertools
import unittest

from gpt.proof import PROPERTIES, ground
from gpt.proof_data import antecedents
from gpt.step_study import (
    BLOCK,
    METHODS,
    SPLITS,
    canonical,
    cases,
    examples,
    split_goals,
)


class EvidenceTests(unittest.TestCase):
    def setUp(self):
        keys = [(*k, 1) for k in itertools.combinations(sorted(PROPERTIES), 2)]
        self.goals = split_goals(keys, {"data_seed": 1627, "held_out": 16})

    def test_disjoint_required_sets(self):
        parts = [set(self.goals[s]) for s in SPLITS]
        self.assertEqual([len(s) for s in parts], [73, 16, 16])
        self.assertEqual(len(set.union(*parts)), 105)

    def test_only_unary_conjunctions(self):
        self.assertEqual(
            antecedents(next(ground("If Bob is green and Bob is blue then Bob is smart."))),
            ("blue", "green"),
        )
        self.assertIsNone(
            antecedents(next(ground("If Bob is green and Anne is red then Bob is smart.")))
        )
        self.assertIsNone(
            antecedents(next(ground("If Bob is green and Bob is not red then Bob is smart.")))
        )

    def test_balanced_labels_and_aliases(self):
        generated = examples(self.goals, 902)
        baseline = generated["words", "test"]
        self.assertEqual(len(baseline), 16 * BLOCK * 2)
        for m in METHODS:
            test = generated[m, "test"]
            self.assertEqual([y for _, y in test], [y for _, y in baseline])
            self.assertEqual([y for _, y in test[:256]], [y for _, y in test[256:]])
            self.assertTrue(
                all({a[1], b[1]} == {"yes", "no"} for a, b in zip(test[::2], test[1::2], strict=True))
            )
            self.assertTrue(all("empty" in q for q, _ in test[:256]))
            self.assertTrue(all("empty" not in q for q, _ in test[256:]))
        self.assertEqual(generated["rename", "test"], generated["distractors", "test"])

    def test_renaming_never_changes_membership(self):
        import random

        for extra in (True, False):
            for facts, need in cases(self.goals["train"], random.Random(2), extra):
                mapped = canonical([*facts, *need])
                self.assertEqual(set(need) <= set(facts), set(mapped[3:]) <= set(mapped[:3]))


class StepReportTests(unittest.TestCase):
    def test_every_evidence_set(self):
        import numpy as np

        from gpt.step_report import evaluation

        truth = np.tile([True, False], 16)
        records = [
            {
                "task": "ruletaker",
                "index": i,
                "ms": 1.0,
                "margins": [1.0, -1.0] * 8,
                "loss": np.logaddexp(0.0, -1.0),
            }
            for i in (0, 16)
        ]
        result, _ = evaluation(records, truth, 16, 14)
        for kind in ("test", "extra"):
            self.assertEqual(result[kind]["all_correct"], 100)
            self.assertEqual(result[kind]["both"], 100)
        self.assertEqual(result["input_tokens"], 448)
        records[0]["index"] = 2
        with self.assertRaises(ValueError):
            evaluation(records, truth, 16, 14)

    def test_inactive_rows_stay_frozen(self):
        import numpy as np

        from gpt.adapt import KEY
        from gpt.step_report import check_restoration

        base = {KEY: np.array([[1], [2], [3]])}
        compact = {KEY: np.array([[4]])}
        final = {KEY: np.array([[1], [4], [3]])}
        check_restoration(base, compact, final, np.array([1]))
        final[KEY][0, 0] = 7
        with self.assertRaises(ValueError):
            check_restoration(base, compact, final, np.array([1]))
