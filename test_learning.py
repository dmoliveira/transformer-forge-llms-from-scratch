"""Offline checks for the public workshop, syllabus and research cross-references."""

import json
import re
import unittest
from collections import Counter
from statistics import mean
from urllib.parse import parse_qs, urlsplit

from test_atlas import SITE, Anchors, load


class LearningMaterial(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pages = {f.name: Anchors(f) for f in SITE.glob("*.html")}
        cls.methods = load("research/techniques")
        cls.refs = load("research/references")
        cls.sources = load("research/sources")
        cls.work = load("research/work")
        cls.paths = load("research/strategies")

    def test_site_navigation(self):
        """Check the paths in rendered HTML, including the IDs created by the atlas scripts."""
        dynamic = {
            "techniques.html": {"t-" + k for k in self.methods}
            | {"work-" + k for k in self.work},
            "references.html": {"ref-" + k for k in self.refs},
            "strategies.html": set(self.paths) | {
                "plan-" + k for k, item in self.methods.items() if "plan" in item
            },
            "corpora.html": {"source-" + k for k in self.sources["streams"]},
        }
        for name, page in self.pages.items():
            with self.subTest(page=name):
                self.assertEqual(len(page.ids), len(set(page.ids)))
                self.assertIn("main", page.ids)
                self.assertIn("#main", page.urls)
                for url in page.urls:
                    if not url:
                        continue
                    parts = urlsplit(url)
                    if parts.scheme or parts.netloc:
                        continue
                    dest = parts.path or name
                    self.assertTrue((SITE / dest).is_file(), (name, url))
                    if parts.fragment and dest in self.pages:
                        legal = set(self.pages[dest].ids) | dynamic.get(dest, set())
                        self.assertIn(parts.fragment, legal, (name, url))

    def test_strategy_paths_and_proceedings(self):
        planned = {k for k, v in self.methods.items() if "plan" in v}
        papers = {k for k, r in self.refs.items() if "venue" in r}
        visits, required = Counter(), set()
        for name, path in self.paths.items():
            with self.subTest(goal=name):
                self.assertEqual(len(path["steps"]), 4)
                self.assertIn(path["example"], path["steps"])
                self.assertTrue(path["challenge"])
                target = urlsplit(path["related"])
                self.assertIn(target.path, self.pages)
                if target.fragment:
                    self.assertIn(target.fragment, self.pages[target.path].ids)
                visits.update(path["steps"])
                required.add(path["counterpoint"])
                self.assertTrue(
                    any(
                        path["counterpoint"] in self.methods[k]["papers"]
                        for k in path["steps"]
                    )
                )
        self.assertEqual(visits, Counter({k: 1 for k in planned}))
        for k in planned:
            item = self.methods[k]
            self.assertEqual(item["status"], "pilot" if k in {"81", "82", "83", "84", "85", "86", "87", "97"} else "proposed")
            self.assertIn(item["basis"], self.methods)
            if item["status"] == "pilot":
                self.assertTrue(item["measured_methods"], k)
                for method_id in item["measured_methods"]:
                    measured = self.methods[method_id]
                    self.assertEqual(measured["status"], "measured")
                    self.assertTrue(measured["records"])
                    self.assertNotEqual(item["basis"], method_id, k)
            self.assertEqual(len(item["methodSources"]), 1)
            required.update(item["methodSources"])
            for key in ["read", "finding", "control", "metric", "parity"]:
                self.assertTrue(item["plan"][key].strip(), (k, key))
        self.assertLessEqual(required, papers)
        self.assertEqual(len(required), len(planned) + len(self.paths))
        for key in required:
            ref = self.refs[key]
            self.assertEqual(ref["kind"], "Paper")
            self.assertTrue(ref["fullText"].startswith("https://"))
            self.assertTrue(ref["venue"] and ref["title"])
            if "doi" in ref:
                self.assertRegex(ref["doi"], r"^10[.]\d+/\S+$")

    def test_catalog_totals_and_numbering(self):
        counts = Counter(v["status"] for v in self.methods.values())
        n = counts["proposed"] + counts["pilot"]
        self.assertEqual(
            {f"{i:02d}" for i in range(1, n + 1)},
            {k for k in self.methods if not k.startswith("B")},
        )
        names = (SITE / "index.html").read_text()
        self.assertIn(f"{n} experiments to try", names)
        self.assertIn(f"{len(self.methods) - n} techniques in code", names)
        readme = (SITE.parent / "README.md").read_text()
        self.assertIn(f"Search {len(self.refs)} sources", readme)
        self.assertIn(f"{counts['measured']} measured entries", readme)
        self.assertIn(f"{counts['implemented']} other components", readme)
        self.assertIn(f"{n} planned experiments", readme)
        planner = (SITE / "strategies.html").read_text()
        plans = sum(len(item["steps"]) for item in self.paths.values())
        self.assertIn(f"The {plans} plans include proposals and early pilots", planner)
        self.assertIn(f"Read the {plans + len(self.paths)} papers", planner)

    def test_balanced_sampling_claim_uses_each_seed_and_runtime(self):
        report = load("studies/sampling-001/report")
        entry = self.methods["B31"]
        self.assertEqual(entry["status"], "measured")
        self.assertIn("studies/sampling-001/report.json", entry["records"])
        meta, runs = report["metadata"], report["runs"]
        seeds = meta["settings"]["seeds"]
        self.assertEqual(seeds, [73, 137, 211])
        self.assertEqual(meta["settings"]["steps"], 56)
        for seed in seeds:
            windows = meta["plans"][f"balanced-{seed}"]["windows"]
            self.assertEqual(Counter(windows.values()), {4: 14})
        for family in ("gpt1", "gpt2"):
            for engine in ("python", "rust"):
                changes = {"loss": [], "top1": []}
                for seed in seeds:
                    a, b = [
                        runs[f"{family}-{seed}-{policy}-{engine}"]
                        for policy in ["proportional", "balanced"]
                    ]
                    for run in (a, b):
                        self.assertEqual(run["train"]["targets"], 14336)
                        self.assertEqual(len(run["test"]["datasets"]), 12)
                    self.assertEqual(
                        a["test"]["datasets"].keys(), b["test"]["datasets"].keys()
                    )
                    for metric, deltas in changes.items():
                        scores = [
                            mean(t[metric] for t in run["test"]["datasets"].values())
                            for run in (a, b)
                        ]
                        deltas.append(scores[1] - scores[0])
                for metric, digits in [("loss", 4), ("top1", 3)]:
                    delta = mean(changes[metric])
                    self.assertLess(delta, 0)
                    self.assertIn(f"{-delta:.{digits}f}", entry["check"])

    def test_lesson_targets_and_links(self):
        directory = self.pages["references.html"]
        lessons = {a[6:] for a in directory.ids if a.startswith("watch-")}
        videos = [
            parse_qs(url.query).get("v", [""])[0]
            for url in map(urlsplit, directory.urls)
            if url.hostname == "www.youtube.com" and url.path == "/watch"
        ]
        self.assertEqual(len(videos), len(lessons))
        self.assertEqual(len(videos), len(set(videos)))
        self.assertTrue(all(re.fullmatch(r"[\w-]{11}", video) for video in videos))
        self.assertTrue(lessons)
        for key, item in self.methods.items():
            self.assertIn(item["lesson"], lessons, key)

    def test_each_source_has_a_route_back(self):
        used = {paper for entry in self.methods.values() for paper in entry["papers"]}
        used.update(s["paper"] for s in self.sources["streams"].values())
        used.update(s["paper"] for s in self.sources["candidates"])
        self.assertEqual(used, set(self.refs))
        self.assertEqual(len(self.refs), len({s["url"] for s in self.refs.values()}))
        for key, source in self.refs.items():
            with self.subTest(source=key):
                self.assertIn(source["kind"], ("Paper", "Report", "Guide"))
                self.assertTrue(source.get("title", source["name"]).strip())
                self.assertTrue(source["url"].startswith("https://"))
                if source["url"].startswith("https://arxiv.org/abs/"):
                    self.assertEqual(source["url"].split("/")[-1], key)
        slugs = [
            re.sub("[^a-z0-9]+", "-", v["name"].lower()).rstrip("-")
            for v in self.sources["candidates"]
        ]
        self.assertEqual(len(slugs), len(set(slugs)))

    def test_reference_metadata_and_roles(self):
        for name, ref in self.refs.items():
            with self.subTest(reference=name):
                self.assertTrue(ref["publisher"])
                if ref["kind"] == "Guide":
                    continue
                self.assertTrue(ref["authors"])
                self.assertTrue(all(a.strip() for a in ref["authors"]))
                self.assertIsInstance(ref["year"], int)
                if ref["publisher"] == "arXiv":
                    self.assertEqual(ref["year"], 2000 + int(name[:2]))
                    self.assertEqual(ref["url"], "https://arxiv.org/abs/" + name)
        for method in self.methods.values():
            self.assertEqual(len(method["papers"]), len(set(method["papers"])))
            self.assertLessEqual(set(method["methodSources"]), set(method["papers"]))
            for key in method["methodSources"]:
                self.assertNotEqual(self.refs[key]["kind"], "Guide")
        for source in [*self.sources["streams"].values(), *self.sources["candidates"]]:
            self.assertTrue(source["readingRole"])
        for key, paper in {
            "B10": "1211.5063",
            "B12": "1807.03819",
            "B21": "1805.04833",
            "20": "2405.04434",
            "31": "2509.14252",
            "41": "1503.02531",
        }.items():
            self.assertIn(paper, self.methods[key]["methodSources"])
        self.assertNotIn("subq", self.methods["28"]["methodSources"])

    def test_method_evidence_and_limitations(self):
        for name, item in self.methods.items():
            with self.subTest(method=name):
                self.assertTrue(item["scope"].strip())
                if item["status"] in ("pilot", "proposed"):
                    self.assertFalse(item.get("records"))
                    self.assertFalse(item.get("trace"))
                    continue
                self.assertTrue(item["implementation"])
                self.assertRegex(item["revision"], r"^[0-9a-f]{40}$")
                self.assertTrue(item["trace"])
                for loc in item["trace"]:
                    self.assertIn(loc["path"], item["code"])
                    self.assertGreater(loc["first"], 0)
                    self.assertGreaterEqual(loc["last"], loc["first"])
                if item["status"] == "measured":
                    self.assertTrue(item["records"])
                for path in item.get("records", []):
                    resolved = (SITE / path).resolve()
                    self.assertTrue(resolved.is_relative_to(SITE))
                    self.assertTrue(resolved.is_file())
                    self.assertTrue(json.loads(resolved.read_text()))

    def test_reading_notes_resolve_to_bibliography(self):
        sources = {ref["url"] for ref in self.refs.values()}
        for name, page in self.pages.items():
            if name in {"techniques.html", "references.html"}:
                continue
            with self.subTest(page=name):
                self.assertIn("interpretation", page.ids)
                body = (SITE / name).read_text().split('id="interpretation"', 1)[1]
                box = body.split("</aside>", 1)[0]
                cited = re.findall(r'href="([^"]+)"', box)
                self.assertGreaterEqual(len(sources.intersection(cited)), 2)
                self.assertTrue(any(".html#" in link for link in cited))

    def test_position_comparison_uses_matched_controls(self):
        control = load("experiments/paired-003/report")["metadata"]
        for suite, higher in [("paired-003", True), ("paired-004", False)]:
            data = load(f"experiments/{suite}/report")
            meta = data["metadata"]
            self.assertEqual(meta["tokenizer_sha256"], control["tokenizer_sha256"])
            self.assertEqual(set(meta["datasets"]), set(control["datasets"]))
            for key, src in meta["datasets"].items():
                self.assertEqual(
                    src["test_sha256"], control["datasets"][key]["test_sha256"]
                )
                self.assertEqual(
                    src["train_tokens"], 2_000_000 if higher else 3_000_000
                )
            settings = data["metadata"]["settings"]
            self.assertEqual((settings["steps"], settings["seed"]), (400, 73))
            for engine in ("python", "rust"):
                a, b = [data["runs"][k + "-" + engine] for k in ("control", "rotary")]
                self.assertFalse(a["config"]["rotary"])
                self.assertEqual({**a["config"], "rotary": True}, b["config"])
                for variant, run in (("control", a), ("rotary", b)):
                    self.assertEqual(
                        run["config"],
                        load(f"experiments/{suite}/{variant}-{engine}/config"),
                    )
                    self.assertEqual(run["train_tokens"], 51_200)
                    self.assertEqual(run["test"]["tokens"], 16_384)
                    self.assertIn(
                        f"{run['test']['loss']:.4f}", self.methods["B06"]["check"]
                    )
                delta = b["test"]["loss"] - a["test"]["loss"]
                self.assertGreater(delta if higher else -delta, 0)
                self.assertEqual(set(a["datasets"]), set(b["datasets"]))
            if suite == "paired-004":
                starts = data["metadata"]["starts"]
                self.assertEqual(
                    starts["control"]["init_sha256"], starts["rotary"]["init_sha256"]
                )

    def test_negative_results_and_controls(self):
        decisions = load("studies/decisions-001/report")
        later = load("studies/decisions-002/report")
        for backend in ("python", "rust"):
            for seed in (73, 137, 211):
                suffix = f"-{seed}-{backend}"
                for method in ("alias", "compact", "regular", "varied"):
                    study = decisions if method == "alias" else later
                    scores = study["runs"][method + suffix]["test"]["tasks"]
                    self.assertEqual(scores["ordering"]["accuracy"], 100)
                    self.assertEqual(
                        scores["reversed"]["accuracy"], 100 if method == "varied" else 0
                    )
        for run in load("studies/active-001/report")["runs"].values():
            result = run["test"]["tasks"]["ordering"]
            self.assertEqual(
                [result[k] for k in ("accuracy", "both", "joint")], [50, 0, 100]
            )
        for study, changed in (("001", 622), ("002", 0)):
            parity = load(f"studies/arithmetic-{study}/report")["parity"]
            self.assertEqual(sum(v["changed"] for v in parity.values()), changed)
            self.assertEqual(sum(v["n"] for v in parity.values()), 6_144)
        for record in load("studies/decoding-002/report")["summary"].values():
            for runtime in record.values():
                for mode in runtime.values():
                    self.assertEqual(mode["changed_tokens"], 0)
        rows = load("studies/steps-001/report")["metadata"]["inputs"]["rename"]["test"]
        self.assertEqual((rows["rows"], rows["unique"]), (512, 18))

    def test_movie_chapters_and_captions(self):
        lesson = (SITE / "workshop.html").read_text()
        renderer = (SITE.parent / "media/prediction.cjs").read_text()
        scenes = json.loads(
            renderer.split("const scenes = ", 1)[1].split("];", 1)[0] + "]"
        )
        self.assertEqual(len(scenes), 6)
        jumps = [int(v) for v in re.findall(r'data-seek="([0-9]+)"', lesson)]
        self.assertEqual(jumps, list(range(0, 48, 8)))
        captions = (
            (SITE / "lessons/one-prediction.vtt").read_text().strip().split("\n\n")
        )
        self.assertEqual(captions.pop(0), "WEBVTT")
        texts = [caption for _, first, second in scenes for caption in (first, second)]
        self.assertEqual(len(captions), len(texts))
        for i, (cue, text) in enumerate(zip(captions, texts)):
            time, payload = cue.split("\n", 1)
            self.assertEqual(payload, text)
            self.assertTrue(
                time.startswith(f"00:00:{i * 4:02}.000 --> 00:00:{i * 4 + 4:02}.000")
            )
        with (SITE / "lessons/one-prediction.mp4").open("rb") as movie:
            self.assertEqual(movie.read(8)[4:], b"ftyp")

    def test_worked_comparisons(self):
        """Guard the lesson's sign claims against silent changes to the selected reports."""
        for suite in ("paired-005", "paired-006"):
            runs = load(f"experiments/{suite}/report")["runs"]
            for backend in ("python", "rust"):
                first, last = [runs[f"{v}-{backend}"] for v in ("base", "logic")]
                self.assertEqual(first["train_tokens"], last["train_tokens"])
                self.assertEqual(first["test"]["tokens"], last["test"]["tokens"])
                self.assertLess(last["test"]["loss"], first["test"]["loss"])
                self.assertEqual(first["datasets"].keys(), last["datasets"].keys())
                self.assertEqual(len(first["datasets"]), 12)
                for k in first["datasets"]:
                    self.assertEqual(
                        first["datasets"][k]["tokens"], last["datasets"][k]["tokens"]
                    )
                self.assertLess(
                    last["datasets"]["gsm8k"]["loss"],
                    first["datasets"]["gsm8k"]["loss"],
                )
                self.assertGreater(
                    last["datasets"]["tinystories"]["loss"],
                    first["datasets"]["tinystories"]["loss"],
                )

    def test_screened_weights_and_equal_source_mean(self):
        audit = load("studies/window-audit-001/report")
        screen = load("studies/rescore-001/report")
        self.assertEqual((audit["original"], audit["eligible"]), (1536, 1421))
        for family, suite in screen["metadata"]["families"].items():
            runs = load(f"experiments/{suite}/report")["runs"]
            for key, original in runs.items():
                with self.subTest(family=family, run=key):
                    view = screen["runs"][family + "-" + key]
                    self.assertEqual(view["weights_sha256"], original["weights_sha256"])
                    by_source = view["datasets"]
                    macro = sum(v["loss"] for v in by_source.values()) / len(by_source)
                    self.assertAlmostEqual(view["macro"]["loss"], macro)
                    self.assertEqual(
                        view["pooled"]["tokens"],
                        audit["eligible"] * (audit["width"] - 1),
                    )
                    for source, result in by_source.items():
                        expected = len(audit["sources"][source]["keep"]) * (
                            audit["width"] - 1
                        )
                        self.assertEqual(result["tokens"], expected)
            for backend in ("python", "rust"):
                a, b = [
                    screen["runs"][f"{family}-{step}-{backend}"]
                    for step in ("base", "logic")
                ]
                self.assertLess(b["macro"]["loss"], a["macro"]["loss"])
                self.assertGreater(
                    b["datasets"]["tinystories"]["loss"],
                    a["datasets"]["tinystories"]["loss"],
                )
                self.assertLess(
                    b["datasets"]["gsm8k"]["loss"], a["datasets"]["gsm8k"]["loss"]
                )

    def test_benchmark_views_match_the_shared_template(self):
        template = (SITE / "benchmarks.html").read_text()
        for key in ("rust", "python"):
            title = key.title()
            expected = (
                template.replace(
                    '<body data-view="compare">', f'<body data-view="{key}">'
                )
                .replace("<title>GPT", f"<title>{title} · GPT")
                .replace(
                    "Compare Python and Rust training", f"Explore {title} training"
                )
            )
            self.assertEqual((SITE / f"benchmarks-{key}.html").read_text(), expected)


if __name__ == "__main__":
    unittest.main()
