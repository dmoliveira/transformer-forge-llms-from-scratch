import hashlib
import json
import re
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from gpt.checkpoints import (
    SITE,
    STUDY_IMPORTS,
    catalog,
    published_selection,
    study_imports,
)
from gpt.download import CHECKPOINTS, HASHES, download


class Checkpoints(unittest.TestCase):
    def test_browser_pins_match_the_native_clients(self):
        spec = catalog()
        self.assertEqual(spec, json.loads(SITE.read_text()))
        aliases = [a for m in spec["models"] for a in m.get("aliases", [])]
        self.assertEqual(len(spec["models"]) + len(aliases), len(CHECKPOINTS))
        for row in aliases:
            self.assertIn(row["name"], CHECKPOINTS)
            self.assertIn(row["config"], HASHES)
        for entry in spec["models"]:
            self.assertTrue(re.fullmatch("[a-z0-9-]+", entry["name"]))
            self.assertEqual(entry["rotary"], "rotary" in entry["name"])
            self.assertIn(entry["config"], HASHES)
            section = (
                "studies"
                if not entry["experiment"].startswith("paired-")
                else "experiments"
            )
            self.assertTrue(
                (Path("docs") / section / entry["experiment"] / "report.json").is_file()
            )
            if section == "studies":
                self.assertIn("Experimental", entry["description"])
                if entry["experiment"] in {"practice-001", "rehearsal-001"}:
                    self.assertIn("language loss increased", entry["description"])
                else:
                    self.assertEqual(entry["run"].split("-")[1], str(entry["seed"]))
                    self.assertEqual(
                        entry["sha256"], HASHES[entry["name"] + ".safetensors"]
                    )
            self.assertTrue(entry["hub"].startswith("https://huggingface.co/"))

    def test_imports_are_selected_by_digest_and_separate_from_downloads(self):
        spec = catalog()
        public = {x["sha256"] for x in spec["models"]}
        local = {x["sha256"] for x in spec["imports"]}
        self.assertTrue(public.isdisjoint(local))
        self.assertEqual(len(local), len(spec["imports"]))
        self.assertTrue(all("hub" not in item for item in spec["imports"]))
        candidates = study_imports([])
        identities = [
            {**entry, **alias}
            for entry in candidates
            for alias in [{}, *entry.get("aliases", [])]
        ]
        self.assertEqual(
            len({row["name"] for row in identities}), 4 * len(STUDY_IMPORTS)
        )
        self.assertEqual(len(identities), 4 * len(STUDY_IMPORTS))
        self.assertEqual(len({row["sha256"] for row in candidates}), len(candidates))
        for entry in identities:
            if entry.get("aliases"):
                self.assertIn(
                    "Python and Rust saved identical weights", entry["description"]
                )
                self.assertIn("Python + Rust", entry["title"])
            self.assertIn(entry["sha256"], public | local)
            folder = SITE.parent / "studies" / entry["experiment"]
            study = json.loads((folder / "report.json").read_text())
            family = entry["architecture"]
            seed = study["selection"]["selected"][family]["seed"]
            self.assertTrue(entry["name"].startswith(f"{family}-{seed}-"))
            self.assertEqual(entry["seed"], seed)
            self.assertTrue(entry["name"].endswith("-" + entry["trainer"]))
            self.assertEqual(
                entry["sha256"], study["training"][entry["name"]]["weights_sha256"]
            )
            self.assertEqual(
                entry["config_sha256"],
                study["metadata"]["models"][family]["config_sha256"],
            )
        self.assertEqual(study_imports(candidates), [])

    def test_incomplete_selection_cannot_be_offered_for_download(self):
        model = {
            "architecture": "gpt1",
            "experiment": "moment-001",
            "name": "one",
            "trainer": "python",
            "config_sha256": "a" * 64,
            "sha256": "b" * 64,
            "aliases": [{"name": "two", "trainer": "rust"}],
        }
        file = "adam-factored-python"
        self.assertIsNone(published_selection(model, {}))
        hashes = {file + ".json": "a" * 64}
        with self.assertRaisesRegex(ValueError, "Hub selection"):
            published_selection(model, hashes)
        hashes[file + ".safetensors"] = "b" * 64
        with self.assertRaisesRegex(ValueError, "Incomplete trainer"):
            published_selection(model, hashes)
        hashes.update({k.replace("python", "rust"): v for k, v in hashes.items()})
        record = published_selection(model, hashes)
        self.assertEqual(record["aliases"][0]["run"], "two")
        self.assertEqual(record["run"], "one")

    def test_unverified_study_config_cannot_be_imported(self):
        with TemporaryDirectory() as folder:
            site = Path(folder) / "checkpoints.json"
            fixture = site.parent / "studies" / "trial"
            fixture.mkdir(parents=True)
            report = json.loads(
                (SITE.parent / "studies/bpe-001/report.json").read_text()
            )
            report["metadata"]["models"]["gpt1"]["config"]["context"] += 1
            (fixture / "report.json").write_text(json.dumps(report))
            with (
                patch("gpt.checkpoints.SITE", site),
                self.assertRaisesRegex(ValueError, "configuration digest"),
            ):
                study_imports([], [("trial", "equal_targets-dropout", "Trial")])

    def test_local_listing_hashes_the_actual_files_and_omits_the_path(self):
        from gpt.playground import local_model

        with TemporaryDirectory() as folder:
            root = Path(folder)
            model = json.loads(
                (SITE.parent / "studies/bpe-001/report.json").read_text()
            )["metadata"]["models"]["gpt1"]
            config = root / "config.json"
            config.write_text(json.dumps(model["config"], indent=2) + "\n")
            (root / "weights.safetensors").write_bytes(b"weights")
            listing = local_model("renamed", root)
            self.assertEqual(listing["name"], "renamed")
            self.assertEqual(listing["config_sha256"], model["config_sha256"])
            self.assertEqual(listing["sha256"], hashlib.sha256(b"weights").hexdigest())
            self.assertNotIn(folder, json.dumps(listing))
            config.write_text(config.read_text() + " ")
            self.assertNotEqual(
                local_model("renamed", root)["config_sha256"], listing["config_sha256"]
            )

    @patch("gpt.download.requests.get")
    def test_all_resolved_paths(self, get):
        old = catalog()
        data = b"fixture"
        get.return_value.content = data
        digest = hashlib.sha256(data).hexdigest()
        with (
            TemporaryDirectory() as folder,
            patch.dict(HASHES, {name: digest for name in HASHES}),
        ):
            for entry in old["models"]:
                name = entry["name"]
                get.reset_mock()
                download(name, Path(folder))
                self.assertEqual(
                    [call.args[0] for call in get.call_args_list],
                    [
                        entry["hub"] + entry["config"],
                        entry["hub"] + name + ".safetensors",
                    ],
                )
