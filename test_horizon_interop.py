"""Reload each short trajectory in the other language, without a corpus or Hub connection."""

import contextlib
import dataclasses
import json
import subprocess
import tempfile
import unittest
from argparse import Namespace
from pathlib import Path

import torch
from gpt.fit_horizon import train
from safetensors.torch import load_file, save_file
from test_horizon import tiny

from gpt.model import build_model

BINARY = Path("rust/target/debug/transformer-forge")


@unittest.skipUnless(
    BINARY.is_file(), "Build the Rust worker for portable optimizer checks"
)
class PortableSnapshots(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.config = self.root / "config.json"
        self.input = self.root / "plan.safetensors"
        self.base = self.root / "parent.safetensors"
        torch.set_num_threads(1)
        torch.manual_seed(732)

    def fit(self, engine, method, dest, restart=None):
        opts = Namespace(
            config=self.config,
            steps=6,
            eval_windows=4,
            input=self.input,
            method=method,
            save_restart=restart is None,
            preflight=False,
            output=dest,
            restart=restart,
        )
        log = dest.with_suffix(".jsonl")
        with log.open("x") as out:
            if engine == "python":
                m = build_model(self.cfg)
                m.load_state_dict(load_file(self.base))
                with contextlib.redirect_stdout(out):
                    train(self.cfg, m, opts)
            else:
                args = [
                    BINARY,
                    "--config",
                    self.config,
                    "--threads",
                    "1",
                    "--weights",
                    self.base,
                    "horizon",
                    "--method",
                    method,
                    "--input",
                    self.input,
                    "--output",
                    dest,
                    "--steps",
                    "6",
                    "--eval-windows",
                    "4",
                ]
                args += ["--restart", restart] if restart else ["--save-restart"]
                subprocess.run(args, stdout=out, check=True, timeout=240)
        return [
            {k: v for k, v in json.loads(x).items() if not k.endswith("ms")}
            for x in log.read_text().splitlines()
        ]

    def compare(self, a, b, file):
        x = load_file(a / (file + ".safetensors"))
        y = load_file(b / (file + ".safetensors"))
        self.assertEqual(set(x), set(y))
        for k, v in x.items():
            self.assertEqual(v.dtype, y[k].dtype)
            self.assertTrue(torch.equal(v, y[k]), (a.name, b.name, file, k))

    def test_all_methods_and_families(self):
        for rotary in (False, True):
            self.cfg = dataclasses.replace(
                tiny(rotary), width=4, heads=1, vocab_size=40478
            )
            self.config.write_text(json.dumps(dataclasses.asdict(self.cfg)))
            save_file(build_model(self.cfg).state_dict(), self.base)
            save_file(
                {
                    "train": torch.randint(self.cfg.vocab_size, (6, 2, 9)),
                    "validation": torch.randint(self.cfg.vocab_size, (4, 9)),
                },
                self.input,
            )
            for method in ("cosine", "free"):
                label = self.cfg.architecture + "-" + method
                with self.subTest(label=label):
                    full = self.root / (label + "-python")
                    rust = self.root / (label + "-rust")
                    first = self.fit("python", method, full)
                    self.assertEqual(first, self.fit("rust", method, rust))
                    for name in ("weights", "restart", "next", "last"):
                        self.compare(full, rust, name)
                    for engine, source in (("python", rust), ("rust", full)):
                        dest = self.root / (label + "-" + engine + "-restart")
                        tail = self.fit(
                            engine, method, dest, source / "restart.safetensors"
                        )
                        self.assertEqual(tail, [r for r in first if r["step"] > 3])
                        for name in ("weights", "next", "last"):
                            self.compare(full, dest, name)
