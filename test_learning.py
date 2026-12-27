"""Offline checks for the public workshop, syllabus and research cross-references."""

import json
import re
import unittest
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

    def test_site_navigation(self):
        """Check the paths in rendered HTML, including the IDs created by the atlas scripts."""
        dynamic = {
            "techniques.html": {"t-" + k for k in self.methods}
            | {"work-" + k for k in self.work},
            "references.html": {"ref-" + k for k in self.refs},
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
