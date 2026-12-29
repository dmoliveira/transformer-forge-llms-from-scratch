import hashlib
import subprocess
import unittest
from pathlib import Path
from unittest.mock import patch

from gpt.source_pins import pin_sources


class Pins(unittest.TestCase):
    def test_single_snapshot_of_actual_sources(self):
        paths = [
            Path("gpt/benchmark.py"),
            Path("gpt/data.py"),
            Path("rust/Cargo.lock"),
        ]
        with patch(
            "gpt.source_pins.subprocess.check_output", wraps=subprocess.check_output
        ) as git:
            rev, hashes = pin_sources(paths + [paths[0]])
        self.assertEqual(git.call_count, 2)
        self.assertEqual(len(hashes), 3)
        for path in paths:
            blob = subprocess.check_output(["git", "show", f"{rev}:{path}"])
            self.assertEqual(hashes[str(path)], hashlib.sha256(blob).hexdigest())

    def test_untracked_dirty_and_nonlocal_sources_are_rejected(self):
        for paths in (
            [],
            [Path("/outside")],
            [Path("../outside")],
            [Path("a\nb")],
            [Path("not-a-real-forge-source.py")],
            [Path("gpt")],
        ):
            with self.assertRaises(ValueError):
                pin_sources(paths)
        with (
            patch("pathlib.Path.read_bytes", return_value=b"different"),
            self.assertRaisesRegex(ValueError, "Working copy differs"),
        ):
            pin_sources([Path("gpt/benchmark.py")])

    def test_incomplete_batch_fails_closed(self):
        for raw in (b"abc blob 12\nshort\n", b"abc blob 3\nabc\ntrailing"):
            with (
                patch(
                    "gpt.source_pins.subprocess.check_output",
                    side_effect=["a" * 40, raw],
                ),
                self.assertRaises(ValueError),
            ):
                pin_sources([Path("gpt/benchmark.py")])
