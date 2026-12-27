"""Check headline failures against the archived numeric observations."""

import json
import unittest

from gpt.lessons import SITE, audit
from gpt.review_samples import answer_changes, as_csv, probe, records, review


class Evidence(unittest.TestCase):
    def test_log_and_all_embedded_views(self):
        audit(SITE)

    def test_sampling_records_and_download_agree(self):
        root = SITE / "studies"
        measurements = review(root)
        self.assertEqual(len(measurements), 36)
        self.assertEqual(as_csv(measurements), (root / "sampling.csv").read_text())
        self.assertEqual(sum(r["steps"] for r in measurements), 2016)
        self.assertEqual(sum(r["requests"] for r in measurements), 3600)
        paired = [r for r in measurements if r["runtime"] == "rust"]
        self.assertEqual(len(paired), 18)
        for row in paired:
            self.assertEqual((row["ordering_lost_vs_python"], row["ordering_gained_vs_python"]), (0, 0))

    def test_accuracy_hides_changed_answers(self):
        def score(policy, engine):
            name = f"gpt2-137-{policy}-{engine}"
            study = "whole-001" if policy == "whole" else "sampling-001"
            return probe(records(SITE / "studies" / study / name / "ordering.jsonl"))

        for engine in ("python", "rust"):
            before = score("proportional", engine)
            after = score("balanced", engine)
            self.assertEqual(before, ([1] * 256, 128, 0))
            self.assertEqual(after, ([0] * 256, 128, 0))
            self.assertEqual(answer_changes(before[0], after[0]), (128, 128))
            whole = score("whole", engine)
            self.assertEqual(whole, before)
            self.assertEqual(answer_changes(after[0], whole[0]), (128, 128))

    def test_original_optimizer_disagreement_and_fix(self):
        data = json.loads((SITE / "studies/arithmetic-comparison.json").read_text())
        self.assertEqual(set(data["baseline"]), set(data["candidate"]))
        changes = [v["changed"] for v in data["baseline"].values()]
        self.assertEqual((len(changes), sum(changes), sum(map(bool, changes))), (12, 622, 7))
        for row in data["candidate"].values():
            self.assertEqual((row["changed"], row["weights"]["changed"]), (0, 0))

    def test_more_context_and_premise_order(self):
        def load(key):
            return json.loads((SITE / "studies" / key / "report.json").read_text())["runs"]

        rules = load("rules-001")
        choices = load("decisions-002")
        for engine in ("python", "rust"):
            self.assertEqual(rules["32-" + engine]["test"]["visible"]["n"], 13)
            wide = rules["256-" + engine]["test"]
            self.assertEqual((wide["visible"]["n"], wide["correct"], wide["both"]), (512, 256, 0))
            self.assertEqual(wide["negative"]["correct"], 256)
            for seed in (73, 137, 211):
                regular, varied = (
                    choices[f"{method}-{seed}-{engine}"]["test"]["tasks"]
                    for method in ("regular", "varied")
                )
                self.assertEqual(regular["ordering"]["correct"], 256)
                self.assertEqual(regular["reversed"]["correct"], 0)
                self.assertEqual(varied["reversed"]["correct"], 256)
