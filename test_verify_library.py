import hashlib
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from gpt.verify_library import ARCHIVE, digest, inspect_group, inspect_links


class LibraryReviewTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.data = self.root / "train.bin"
        self.data.write_bytes(b"1234")
        self.listing = self.root / "SHA256SUMS"
        self.listing.write_text(f"{digest(self.data)}  train.bin\n")
        self.pin = digest(self.listing), 1, 4

    def test_full_hash_detects_same_size_substitution(self):
        entries, size = inspect_group(self.root, self.pin)
        self.assertEqual(size, 4 + self.listing.stat().st_size)
        self.assertEqual(entries[self.data], digest(self.data))
        self.data.write_bytes(b"abcd")
        inspect_group(self.root, self.pin, quick=True)
        with self.assertRaisesRegex(ValueError, "Changed file"):
            inspect_group(self.root, self.pin)
        self.data.write_bytes(b"123")
        with self.assertRaisesRegex(ValueError, "byte total"):
            inspect_group(self.root, self.pin, quick=True)

    def test_pins_prevent_substitution_and_escape(self):
        self.listing.write_text(f"{digest(self.data)}  ../train.bin\n")
        with self.assertRaisesRegex(ValueError, "checksum list"):
            inspect_group(self.root, self.pin)
        with self.assertRaisesRegex(ValueError, "Invalid archive entry"):
            inspect_group(self.root, (digest(self.listing), 1, 4))
        self.assertEqual(sum(p[1] + 1 for p in ARCHIVE.values()), 92)

    def test_broken_training_link_and_changed_validation(self):
        directory = self.root / "links"
        target = directory / "packed" / "test" / "v1"
        target.mkdir(parents=True)
        link = target / "train.bin"
        link.symlink_to(self.data)
        valid = target / "validation.bin"
        valid.write_bytes(b"12")
        item = dict(
            tokens=dict(train=2), checksums=dict(train=digest(self.data), validation=digest(valid))
        )
        (target / "manifest.json").write_text(json.dumps(item))
        inv = directory / "inventory.json"
        inv.write_text(json.dumps(dict(sources={"test": item}, training_tokens=2)))
        entries, _ = inspect_group(self.root, self.pin)
        with patch.dict(
            "gpt.verify_library.INVENTORIES", {hashlib.sha256(inv.read_bytes()).hexdigest(): 1}
        ):
            self.assertEqual(inspect_links(directory, entries), (1, 2))
            valid.write_bytes(b"aa")
            with self.assertRaisesRegex(ValueError, "linked files"):
                inspect_links(directory, entries)
            valid.write_bytes(b"12")
            link.unlink()
            link.symlink_to(valid)
            with self.assertRaisesRegex(ValueError, "linked files"):
                inspect_links(directory, entries)
