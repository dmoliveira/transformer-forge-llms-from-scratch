import hashlib
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from zipfile import ZipFile

from gpt.study_bundle import (
    CORE,
    SOURCES,
    archive,
    include,
    package,
    private_inputs,
    publish,
)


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

    def test_pack_and_validate_the_replay_archive(self):
        with TemporaryDirectory() as tmp:
            packages = []
            root = Path(tmp)
            for name in ("first", "second"):
                src = root / name
                src.mkdir()
                data = b"<html>Offline</html>"
                (src / "index.html").write_bytes(data)
                (src / "SHA256SUMS").write_text(hashlib.sha256(data).hexdigest() + "  index.html\n")
                folder = archive(src)
                path = folder / "transformer-forge.zip"
                packages.append(path.read_bytes())
                with ZipFile(path) as z:
                    self.assertEqual(
                        z.namelist(), ["transformer-forge/SHA256SUMS", "transformer-forge/index.html"]
                    )
                    self.assertEqual(z.read("transformer-forge/index.html"), data)
                self.assertEqual(
                    (folder / "SHA256SUMS").read_text(),
                    hashlib.sha256(packages[-1]).hexdigest() + "  transformer-forge.zip\n",
                )
                with self.assertRaises(FileExistsError):
                    archive(src)
            self.assertEqual(*packages)
            bad = root / "bad"
            bad.mkdir()
            (bad / "SHA256SUMS").write_text("")
            (bad / "untracked").write_text("changed")
            with self.assertRaises(ValueError):
                archive(bad)
            (bad / "link").symlink_to(root / "first/index.html")
            with self.assertRaises(ValueError):
                archive(bad)

    @patch("gpt.library.shutil.disk_usage")
    def test_resume_stops_at_a_changed_file_and_keeps_earlier_editions(self, usage):
        usage.return_value.free = 32 * 1024**3
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            library = root / "library"
            source = root / "bundle"
            library.mkdir()
            source.mkdir()
            (library / "inventory.json").write_text("{}")
            for page in ("index", "sampling", "scoring"):
                (source / (page + ".html")).write_text("Report " + page)

            def sign():
                lines = [
                    hashlib.sha256(f.read_bytes()).hexdigest() + "  " + f.name + "\n"
                    for f in sorted(source.glob("*.html"))
                ]
                (source / "SHA256SUMS").write_text("".join(lines))

            sign()
            target = library / "lessons/scoring-002"
            target.mkdir(parents=True)
            (target / "SHA256SUMS").write_bytes((source / "SHA256SUMS").read_bytes())
            first = target / "index.html"
            first.write_bytes((source / "index.html").read_bytes())
            stamp = first.stat().st_mtime_ns
            publish(source, library)
            self.assertEqual(first.stat().st_mtime_ns, stamp)
            self.assertEqual((target / "sampling.html").read_text(), "Report sampling")
            damaged = target / "scoring.html"
            damaged.write_text("Different")
            with self.assertRaises(FileExistsError):
                publish(source, library)
            self.assertEqual(damaged.read_text(), "Different")
            (source / "sampling.html").write_text("New study")
            with self.assertRaises(ValueError):
                publish(source, library)
            sign()
            with self.assertRaises(FileExistsError):
                publish(source, library)
            self.assertEqual(first.stat().st_mtime_ns, stamp)
            packed = archive(source)
            publish(packed, library)
            publish(packed, library)
            self.assertEqual(
                (library / "lessons/scoring-002-archive/transformer-forge.zip").read_bytes(),
                (packed / "transformer-forge.zip").read_bytes(),
            )
