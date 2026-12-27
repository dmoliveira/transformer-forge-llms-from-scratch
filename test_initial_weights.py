import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from safetensors.torch import load_file

from gpt.initial_weights import initialize
from gpt.model import Config, build_model


class CommonStart(unittest.TestCase):
    def test_same_initialization_and_unchanged_rng(self):
        with TemporaryDirectory() as temp:
            for family in ("gpt1", "gpt2"):
                cfg = replace(Config.load(f"configs/{family}-256.json"), width=16, layers=1)
                output = Path(temp) / family / "start.safetensors"
                before = torch.get_rng_state()
                h = initialize(cfg, 73, output)
                self.assertTrue(torch.equal(before, torch.get_rng_state()))
                with torch.random.fork_rng(devices=[]):
                    torch.manual_seed(73)
                    expected = build_model(cfg).state_dict()
                actual = load_file(output)
                self.assertEqual(set(expected), set(actual))
                for k, v in actual.items():
                    self.assertTrue(torch.equal(v, expected[k]))
                self.assertEqual(h, initialize(cfg, 73, output))
                with self.assertRaises(FileExistsError):
                    initialize(cfg, 74, output)
                self.assertEqual(h, initialize(cfg, 73, output))

    def test_never_overwrite_a_link_or_corrupt_file(self):
        with TemporaryDirectory() as folder:
            target = Path(folder) / "incomplete.safetensors"
            link = Path(folder) / "linked.safetensors"
            target.write_bytes(b"truncated")
            link.symlink_to(target)
            cfg = Config.load("configs/gpt1-256.json")
            with self.assertRaises(ValueError):
                initialize(cfg, 73, link)
            with self.assertRaises(FileExistsError):
                initialize(cfg, 73, target)
            self.assertEqual(target.read_bytes(), b"truncated")
