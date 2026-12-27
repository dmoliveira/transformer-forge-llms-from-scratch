import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from gpt.lesson import ASSETS, package
from gpt.link_data import NAMES
from gpt.pack_windows import checksum, pack
from gpt.model import Config
from gpt.tokenizer import SHA256


class LessonTest(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.plan = self.root / "plan"
        self.dest = self.root / "lesson"
        names = [*NAMES, "proofs"]
        sources = {}
        for i, name in enumerate(names):
            folder = self.root / "packed" / name / "v1"
            folder.mkdir(parents=True)
            (folder / "manifest.json").write_text("{}")
            record = dict(tokenizer_sha256=SHA256, tokens={}, checksums={})
            for split in ("train", "validation"):
                path = folder / (split + ".bin")
                np.full(512, i, dtype="<u2").tofile(path)
                record["tokens"][split] = 512
                record["checksums"][split] = checksum(path)
            sources[name] = record
        sources["proofs"]["derived_from"] = "ruletaker"
        inventory = dict(sources=sources, training_tokens=512 * len(names), derived_training_tokens=512)
        (self.root / "inventory.json").write_text(json.dumps(inventory))
        cfg = Config.load(Path("configs/gpt2-256.json"))
        pack(self.root, names, cfg, self.plan, 56, 73, 14, balanced=True)

    def build(self):
        package(self.root, self.plan, self.dest)

    def test_offline_page_and_integrity(self):
        self.build()
        self.assertEqual({p.name for p in self.dest.iterdir()}, set(ASSETS))
        page = (self.dest / "index.html").read_text()
        self.assertNotIn("[[", page)
        self.assertEqual(page.count('class="stream"'), 14)
        self.assertIn("../../proofs/packed/proofs/v1/manifest.json", page)
        self.assertIn("../../deduction/packed/ruletaker/v1/manifest.json", page)
        self.assertIn("../../core/packed/wiki/v1/manifest.json", page)
        checks = (self.dest / "SHA256SUMS").read_text().splitlines()
        self.assertEqual(len(checks), 4)
        for line in checks:
            expected, name = line.split()
            self.assertEqual(expected, checksum(self.dest / name))
        with self.assertRaises(FileExistsError):
            self.build()

    def test_reject_changed_plan_or_provenance(self):
        path = self.root / "inventory.json"
        info = json.loads(path.read_text())
        proof = info["sources"]["proofs"]
        del proof["derived_from"]
        path.write_text(json.dumps(info))
        with self.assertRaisesRegex(ValueError, "provenance"):
            self.build()
        proof["derived_from"] = "ruletaker"
        path.write_text(json.dumps(info))
        (self.plan / "windows.safetensors").write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "do not match"):
            self.build()
        self.assertFalse(self.dest.exists())
