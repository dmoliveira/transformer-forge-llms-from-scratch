import hashlib
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from gpt.checked_plans import SEEDS, verify


class PublishedPlans(unittest.TestCase):
    def test_require_all_three_and_reject_mismatches_and_links(self):
        with TemporaryDirectory() as d:
            root = Path(d)
            profile = root / "report.json"
            plans = {}
            for seed in SEEDS:
                name = f"whole-{seed}"
                value = str(seed).encode()
                (root / (name + ".safetensors")).write_bytes(value)
                plans[name] = {"sha256": hashlib.sha256(value).hexdigest()}
            profile.write_text(json.dumps({"plans": plans}))
            self.assertEqual(len(verify(root, profile)), 3)
            wrong = root / "whole-211.safetensors"
            wrong.write_bytes(b"11")
            with self.assertRaises(ValueError):
                verify(root, profile)
            moved = root / "stored.bin"
            wrong.rename(moved)
            with self.assertRaises(ValueError):
                verify(root, profile)
            moved.write_bytes(b"211")
            wrong.symlink_to(moved)
            with self.assertRaises(ValueError):
                verify(root, profile)
