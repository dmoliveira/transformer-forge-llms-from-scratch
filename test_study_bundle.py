import hashlib
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from gpt.study_bundle import CORE, SOURCES, include, package, private_inputs, publish


class LocalStudy(unittest.TestCase):
    def test_inline_and_navigation(self):
        doc = '<head></head><a href="sampling.html#quality">Read</a><a href="data.html?lesson=test#sample">Start</a>'
        tables = {"example": "</script><script>oops</script>"}
        result = include(doc, tables)
        self.assertEqual(result.count("</script>"), 1)
        self.assertEqual(json.loads(result.split('id="study-data">')[1].split("</script>")[0]), tables)
        self.assertIn('href="sampling.html#quality"', result)
        self.assertIn('from-scratch/data.html?lesson=test#sample"', result)
        with self.assertRaises(ValueError):
            include("no marker", tables)

    def test_reject_overwrite_and_invalid_drive(self):
        with TemporaryDirectory() as root:
            folder = Path(root)
            with self.assertRaises(FileExistsError):
                package(Path("docs"), folder)
            with self.assertRaises(ValueError):
                publish(folder, folder / "other")

    def test_only_pinned_private_inputs_are_copied(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            reference = root / "paired"
            reference.mkdir()

            def mock(name):
                raw = name.encode()
                (reference / (name + ".safetensors")).write_bytes(raw)
                return hashlib.sha256(raw).hexdigest()

            datasets = {k: {"test_sha256": mock(k)} for k in (*CORE, *SOURCES)}
            mock("initial")
            report = root / "report.json"
            meta = dict(
                datasets=datasets, ordering_sha256=mock("ordering"), prompts_sha256=mock("prompts")
            )
            report.write_text(json.dumps({"metadata": meta}))
            private_inputs(root, reference, report)
            files = {p.stem for p in (root / "evaluation").iterdir()}
            self.assertEqual(files, set(datasets) | {"ordering", "prompts"})
            for name in ("changed", "linked"):
                stage = root / name
                stage.mkdir()
                target = reference / "pg19.safetensors"
                if name == "changed":
                    target.write_bytes(b"different")
                else:
                    target.rename(reference / "bad")
                    target.symlink_to(root / "evaluation/pg19.safetensors")
                with self.assertRaises(ValueError):
                    private_inputs(stage, reference, report)
