from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import numpy as np
from safetensors.torch import save_file
import torch

from gpt.benchmark import digest, write
from gpt.device_report import aggregate, observations, validate_sources
from gpt.device_study import make_plan, schedule
from gpt.plan import load_plan
from gpt.tokenizer import SHA256


class Devices(unittest.TestCase):
    def setUp(self):
        self.model = SimpleNamespace(batch_size=2, context=2, vocab_size=100, warmup=1, peak_lr=0.01)
        self.cfg = dict(
            seed=1,
            context=2,
            batch_size=2,
            steps=2,
            eval_windows=4,
            exclude_first=1,
            eval_every=2,
            sources=["books", "math"],
        )

    def test_plan(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            sources = {}
            for i, name in enumerate(self.cfg["sources"]):
                path = root / "packed" / name / "v1"
                path.mkdir(parents=True)
                info = dict(tokenizer_sha256=SHA256, checksums={}, tokens={})
                for j, split in enumerate(["train", "validation"]):
                    values = np.arange(12, dtype="<u2") + i * 20 + j * 50
                    file = path / (split + ".bin")
                    values.tofile(file)
                    info["tokens"][split] = len(values)
                    info["checksums"][split] = digest(file)
                sources[name] = info
            write(root / "inventory.json", dict(sources=sources))
            file = root / "plan.safetensors"
            make_plan(root, self.cfg, file)
            a, b = load_plan(file, self.model, 2, 4)
            self.assertEqual(a.size(), (2, 2, 3))
            self.assertTrue(bool((a < 50).all()))
            self.assertEqual(int((a[:, :, 0] < 20).sum()), 2)
            self.assertTrue(bool((b >= 50).all()))
            self.assertTrue(bool((b[:2] < 70).all() and (b[2:] >= 70).all()))
            make_plan(root, self.cfg, file)
            self.assertTrue(torch.equal(load_plan(file, self.model, 2, 4)[0], a))
            with self.assertRaises(ValueError):
                load_plan(file, self.model, 3, 4)
            a[0, 0, 0] = 100
            save_file(dict(train=a, validation=b), file)
            with self.assertRaises(ValueError):
                load_plan(file, self.model, 2, 4)
            with self.assertRaises(ValueError):
                make_plan(root, dict(self.cfg, eval_windows=3), file)
            (path / "train.bin").write_bytes(b"bad")
            with self.assertRaises(ValueError):
                make_plan(root, self.cfg, file)

    def test_rotation(self):
        commands = list(schedule(dict(models={"a": 1, "b": 2}, trials=3)))
        self.assertEqual(len(commands), 48)
        self.assertEqual(len(set(commands)), 48)
        self.assertEqual([x[-1] for x in commands[:4]], ["python", "rust", "rust", "python"])

    def test_summary(self):
        data = [
            dict(step=0, val_loss=5, validation_ms=10),
            dict(step=1, train_loss=4, train_ms=100, lr=0.01),
            dict(step=2, train_loss=3, train_ms=20, lr=0.01),
            dict(step=2, val_loss=3, validation_ms=5),
        ]
        info = observations(data, self.cfg, self.model)
        self.assertEqual(info["tokens_per_s"], 200)
        self.assertEqual(info["timed"]["n"], 1)
        self.assertEqual(info["all_steps"]["total_ms"], 120)
        for bad in [data[:-1], [*data, data[-1]], [*data[:2], dict(data[2], lr=0.02), data[3]]]:
            with self.assertRaises(ValueError):
                observations(bad, self.cfg, self.model)
        info.update(by_source={"test": 2}, peak_rss_mib=42)
        other = deepcopy(info)
        other["tokens_per_s"] = 10000
        self.assertEqual(aggregate([info, info, other])["rate"], 200)

    def test_rescore(self):
        model = SimpleNamespace(eval=lambda: None, loss=lambda sample: sample.mean())
        data = torch.tensor([[2.0], [3.0], [4.0], [5.0]])
        self.assertEqual(validate_sources(model, data, ["a", "b"], 3.5), {"a": 2.5, "b": 4.5})
        with self.assertRaises(ValueError):
            validate_sources(model, data, ["a", "b"], 3.4)
