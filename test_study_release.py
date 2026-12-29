import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from gpt import study_release as hub


class ReviewedRelease(unittest.TestCase):
    def test_model_families_and_unique_names(self):
        picks = set()
        for family in ("gpt1", "gpt2"):
            model, rev = hub.identity(family)
            self.assertTrue(model.startswith("dmztheone/transformer-forge-gpt"))
            self.assertRegex(rev, r"^[0-9a-f]{40}$")
            for study in hub.STUDIES:
                for language in ("python", "rust"):
                    name = hub.filename(family, study, language)
                    self.assertEqual(name.startswith("gpt2-rotary-"), family == "gpt2")
                    picks.add(name)
        self.assertEqual(len(picks), 4 * len(hub.STUDIES))

    def test_manifest_rejects_unreviewed_paths_and_duplicate_keys(self):
        valid = (b"e" * 64) + b"  test.json\n"
        self.assertEqual(hub.manifest(valid), {"test.json": "e" * 64})
        for record in (
            b"",
            valid * 2,
            valid.replace(b"test", b"../test"),
            valid.replace(b"json", b"pem"),
        ):
            with self.assertRaises(ValueError):
                hub.manifest(record)

    def test_base_revision_is_a_precondition(self):
        model, revision = hub.identity("gpt2")
        for data in (
            {"id": model, "private": True, "sha": revision},
            {"id": model, "private": False, "sha": "0" * 40},
            {"id": "other/repo", "private": False, "sha": revision},
        ):
            with (
                patch.object(hub, "fetch", return_value=json.dumps(data).encode()),
                self.assertRaises(ValueError),
            ):
                hub.existing("gpt2")

    def test_modified_or_extra_files_block_release(self):
        with tempfile.TemporaryDirectory() as tmp:
            draft = Path(tmp) / "gpt1"
            draft.mkdir()
            staged = {"README.md": b"model"}
            path = draft / "README.md"
            path.write_bytes(staged["README.md"])
            receipt = {"model": "test"}
            draft.with_suffix(".json").write_text(json.dumps(receipt))
            hub.compare_local(draft, staged, receipt)
            path.write_bytes(b"changed")
            with self.assertRaises(ValueError):
                hub.compare_local(draft, staged, receipt)
            path.write_bytes(b"model")
            (draft / "private.txt").write_text("not allowed")
            with self.assertRaises(ValueError):
                hub.compare_local(draft, staged, receipt)

    def test_identical_symlink_is_not_a_regular_staged_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "a"
            path.write_bytes(b"ok")
            linked = Path(tmp) / "b"
            linked.symlink_to(path)
            with self.assertRaises(ValueError):
                hub.safe_load(linked)
