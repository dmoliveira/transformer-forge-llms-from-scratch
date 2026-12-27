"""Offline consistency checks for the public research pages. Run with python3 -m unittest test_atlas."""

import hashlib
import json
import re
import unittest
from collections import Counter
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

ROOT = Path(__file__).resolve().parent
SITE = ROOT / "docs"


def load(stem):
    return json.loads((SITE / (stem + ".json")).read_text(encoding="utf-8"))


class Anchors(HTMLParser):
    def __init__(self, file):
        super().__init__()
        self.ids = []
        self.urls = []
        self.feed(file.read_text(encoding="utf-8"))

    def handle_starttag(self, tag, attrs):
        for name, value in attrs:
            if name == "id":
                self.ids.append(value)
            if name in ("src", "href"):
                self.urls.append(value)


class ResearchAtlas(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.methods = load("research/techniques")
        cls.groups = load("research/work")
        cls.refs = load("research/references")
        cls.sources = load("research/sources")
        cls.index = load("experiments/index")
        cls.plan_ids = {k for path in load("research/strategies").values() for k in path["steps"]}

    def local_link(self, url):
        parts = urlsplit(url)
        self.assertFalse(parts.scheme or parts.netloc, url)
        page = SITE / parts.path
        self.assertTrue(page.is_file(), url)
        if parts.path == "techniques.html" and parts.fragment.startswith("t-"):
            self.assertIn(parts.fragment[2:], self.methods)
        elif parts.path == "techniques.html" and parts.fragment.startswith("work-"):
            self.assertIn(parts.fragment[5:], self.groups)
        elif parts.path == "strategies.html" and parts.fragment.startswith("plan-"):
            key = parts.fragment.removeprefix("plan-")
            self.assertIn(key, self.plan_ids, url)
            self.assertTrue(self.methods[key]["plan"], url)
        elif parts.fragment:
            self.assertIn(parts.fragment, Anchors(page).ids, url)
        for name in parse_qs(parts.query).get("experiment", []):
            self.assertIn(name, self.index)

    def test_navigation_and_assets(self):
        for name in ("index", "guide", "references", "data", "techniques", "corpora", "strategies"):
            page = Anchors(SITE / (name + ".html"))
            self.assertIn("techniques.html", page.urls)
            if name in {"techniques", "corpora", "strategies"}:
                self.assertEqual(len(page.ids), len(set(page.ids)))
                for href in page.urls:
                    if urlsplit(href).scheme:
                        self.assertTrue(href.startswith("https://"), href)
                    else:
                        self.local_link(name + ".html" + href if href.startswith("#") else href)

    def test_method_evidence_and_reading(self):
        self.assertTrue({f"B{i:02}" for i in range(1, 41)} <= self.methods.keys())
        for key, record in self.methods.items():
            with self.subTest(method=key):
                self.assertTrue(record["papers"])
                for paper in record["papers"]:
                    self.assertTrue(self.refs[paper]["url"].startswith("https://"))
                self.assertTrue(record["check"] and record["explanation"])
                if key.startswith("B"):
                    self.assertIn(record["status"], ["measured", "implemented"])
                    self.local_link(record["evidence"])
                    self.assertTrue(record["code"])
                    for file in record["code"]:
                        self.assertTrue((ROOT / file).is_file(), file)
                else:
                    self.assertIn(record["status"], ["pilot", "proposed"])
                    if record["status"] == "pilot" or "basis" in record:
                        self.assertIn(record["basis"], self.methods)
                        self.assertTrue(record["basis"].startswith("B"))
                    self.assertIn(key, self.groups[record["work"]]["steps"])

    def test_every_experiment_has_one_prioritized_issue(self):
        seen, issues, counts = set(), set(), Counter()
        for name, group in self.groups.items():
            self.assertIn(group["priority"], ["P0", "P1", "P2", "P3"])
            self.assertTrue(group["steps"] and group["question"] and group["acceptance"])
            self.assertGreater(group["issue"], 0)
            self.assertNotIn(group["issue"], issues)
            issues.add(group["issue"])
            # A prerequisite must appear before its dependents. This also rules out cycles.
            for dep in group["requires"]:
                self.assertIn(dep, seen)
                self.assertLessEqual(self.groups[dep]["priority"], group["priority"])
            seen.add(name)
            for key in group["steps"]:
                self.assertEqual(self.methods[key]["work"], name)
                self.assertEqual(group["area"], self.methods[key]["area"])
                counts[key] += 1
        self.assertTrue({f"{i:02}" for i in range(1, 101)} <= counts.keys())
        self.assertEqual(set(counts), {key for key in self.methods if not key.startswith("B")})
        self.assertEqual(set(counts.values()), {1})

    def test_chart_contracts(self):
        for name in self.index:
            report = load(f"experiments/{name}/report")
            self.assertEqual(report["id"], name)
            stages = [item["name"] for item in report["metadata"]["settings"]["iterations"]]
            for item in stages:
                py, rs = (report["runs"][f"{item}-{b}"] for b in ("python", "rust"))
                self.assertEqual(py["train_tokens"], rs["train_tokens"])
                self.assertEqual(py["test"]["tokens"], rs["test"]["tokens"])
                for side in [py, rs]:
                    self.assertGreater(side["test"]["loss"], 0)
                    if name in ("paired-005", "paired-006"):
                        self.assertEqual(stages, ["base", "literature", "math", "logic"])
                        self.assertTrue(set(side["datasets"]) <= self.sources["streams"].keys())
                        self.assertEqual(len(side["datasets"]), 12)
                        self.assertEqual(
                            sum(v["tokens"] for v in side["datasets"].values()), side["test"]["tokens"]
                        )
        self.assertEqual(load("experiments/paired-001/report")["metadata"]["parameters"], 2692608)

    def test_inventory_and_proof_split(self):
        inventory, proofs = load("combined"), load("proofs")
        self.assertEqual(inventory["sources"].keys(), self.sources["streams"].keys())
        self.assertNotIn("proofs", inventory["sources"])
        self.assertEqual(
            sum(v["tokens"]["train"] for v in inventory["sources"].values()),
            inventory["training_tokens"],
        )
        stats = proofs["sampling"]["train"]
        self.assertEqual(sum(stats["depth"].values()), stats["steps"])
        for record in [
            *self.sources["streams"].values(),
            *self.sources["expansion"].values(),
            *self.sources["candidates"],
        ]:
            self.assertTrue(record["steps"])
            self.assertTrue(set(record["steps"]) <= self.methods.keys())
        for source in self.sources["streams"].values():
            self.assertIn(source["paper"], self.refs)
        for source in self.sources["candidates"]:
            self.assertIn(source["role"], ["Pretraining", "Supervision", "Evaluation only"])
            self.assertIn(source["paper"], self.refs)
            self.assertTrue(source["url"].startswith("https://"))
            self.assertTrue(source["source"].startswith("https://"))
            self.assertTrue(source["scope"])

    def test_expansion_is_a_separate_dated_snapshot(self):
        snapshot, plan = load("research/packed"), load("mix-10b")
        self.assertEqual(plan.keys(), self.sources["expansion"].keys())
        self.assertEqual(sum(v["target"] for v in plan.values()), 10_000_000_000)
        self.assertEqual(
            snapshot["plan_sha256"], hashlib.sha256((SITE / "mix-10b.json").read_bytes()).hexdigest()
        )
        self.assertLessEqual(snapshot["began"], snapshot["ended"])
        keys = set()
        counts = Counter()
        for row in snapshot["rows"]:
            key = (row["source"], row["index"])
            self.assertIn(key[0], plan)
            self.assertNotIn(key, keys)
            keys.add(key)
            self.assertRegex(row["manifest_sha256"], r"^[0-9a-f]{64}$")
            self.assertGreater(row["train"], 0)
            counts[key[0]] += row["train"]
        data = (SITE / "data.html").read_text()
        self.assertIn(f"{sum(counts.values()):,}", data)
        for key, src in plan.items():
            tag = f"{counts[key]:,} training IDs packed · {counts[key] / src['target']:.2%} of source target"
            self.assertIn(tag, data)
        for file in (SITE / "research").glob("*.json"):
            self.assertIsNone(
                re.search(r"/Users/|/Volumes/|/private/tmp/|hf_[A-Za-z0-9]{25,}", file.read_text())
            )


if __name__ == "__main__":
    unittest.main()
