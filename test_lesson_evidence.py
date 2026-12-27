"""Check headline failures against the archived numeric observations."""

import json
import unittest
from statistics import median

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

    def test_batch_58_wall_and_cpu_times(self):
        root = SITE / "studies/scoring-001"
        report = json.loads((root / "report.json").read_bytes())
        lines = records(root / "observations.jsonl")
        for engine, q50, wall, cpu in (("python", 8.08, 9.73, 5.91), ("rust", 8.46, 233.61, 6.13)):
            key = f"gpt2-4-single-{engine}"
            timed = [v for v in lines if v["run"] == key and not v["warmup"]]
            self.assertEqual(len(timed), 96)
            self.assertEqual(round(report["runs"][key]["ms_percentiles"]["p50"], 2), q50)
            self.assertEqual(round(timed[57]["ms"], 2), wall)
            self.assertEqual(round(timed[57]["cpu_ms"], 2), cpu)

    def test_cost_and_loss_lessons(self):
        """Recompute the paired effects described in the three cost and precision notes."""
        short, full = [
            json.loads((SITE / "studies" / folder / "report.json").read_bytes())
            for folder in ("scoring-001", "scoring-002")
        ]

        def ratios(report, family, engine, metric, old, new):
            runs = report["runs"]
            return [
                runs[f"{family}-{i}-{old}-{engine}"][metric]
                / runs[f"{family}-{i}-{new}-{engine}"][metric]
                for i in range(1, 5)
            ]

        rss = []
        for family, moved, savings in (("gpt1", 1984, (16.8, 14.6)), ("gpt2", 673, (19.7, 17.0))):
            for engine, saving in zip(("python", "rust"), savings, strict=True):
                cpu = ratios(full, family, engine, "cpu_ms", "batch", "single")
                memory = ratios(full, family, engine, "peak_rss_mib", "batch", "single")
                self.assertLess(max(cpu), 1)
                self.assertEqual(round(100 * (1 - median(cpu)), 1), saving)
                rss.append(round(100 * (median(memory) - 1)))
                change = full["changes"][f"{family}-metal-{engine}"]["previous"]
                self.assertEqual(change["tokens_over_limit"], moved)
                self.assertEqual(change["windows_over_limit"], 0)
                self.assertEqual(change["changed_top5_windows"], 0)
        self.assertEqual((min(rss), max(rss)), (30, 58))
        elapsed = ratios(full, "gpt1", "python", "ms", "batch", "single")
        self.assertEqual(sum(r > 1 for r in elapsed), 3)
        for study, expected in ((short, (0.92, 0.89)), (full, (2.64, 3.64))):
            for engine, value in zip(("python", "rust"), expected, strict=True):
                worker = ratios(study, "gpt2", engine, "wall_s", "batch", "metal")
                self.assertEqual(round(median(worker), 2), value)
