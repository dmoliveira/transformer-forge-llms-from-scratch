import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import numpy as np
from safetensors.numpy import load_file
import torch

from gpt.data import Windows
from gpt.pack_windows import checksum, extract, pack, select
from gpt.tokenizer import SHA256


class PackWindows(unittest.TestCase):
    def test_balancing(self):
        streams = [{"tokens": {"train": n, "validation": n}} for n in [30, 10000, 350000]]
        a = select(streams, "train", [10, 2, 4], 73, True)
        self.assertEqual([len(v) for v in a.values()], [7, 7, 6])
        self.assertEqual(sorted(j for group in a.values() for _, j in group), list(range(20)))
        self.assertEqual(a, select(streams, "train", [10, 2, 4], 73, True))
        self.assertNotEqual(a, select(streams, "train", [10, 2, 4], 137, True))
        self.assertTrue(
            all(0 <= i <= streams[k]["tokens"]["train"] - 4 for k, v in a.items() for i, _ in v)
        )
        b = select(streams, "validation", [6, 4], 73, True)
        self.assertEqual([len(x) for x in b.values()], [2, 2, 2])
        self.assertEqual(b[0], [(0, 0), (13, 3)])
        with self.assertRaises(ValueError):
            select(streams, "train", [1, 2, 4], 73, True)

    def test_boundaries_and_digest(self):
        with TemporaryDirectory() as folder:
            file = Path(folder) / "train.bin"
            data = np.arange(37, dtype="<u2")
            data.tofile(file)
            windows = np.empty((6, 5), dtype=np.int64)
            selection = [(k, i) for i, k in enumerate([32, 6, 8, 0, 16, 6])]
            extract(file, checksum(file), len(data), windows, selection, chunk_bytes=16)
            for k, i in selection:
                np.testing.assert_array_equal(windows[i], data[k : k + 5])
            with self.assertRaises(ValueError):
                extract(file, "0" * 64, len(data), windows, selection)

    def test_matches_sampling_and_safe_reuse(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            records = {}
            for i, k in enumerate(["a", "b"]):
                path = root / "packed" / k / "v1"
                path.mkdir(parents=True)
                (path / "manifest.json").write_text("{}")
                meta = dict(tokenizer_sha256=SHA256, tokens={}, checksums={})
                for j, split in enumerate(["train", "validation"]):
                    file = path / (split + ".bin")
                    values = np.arange((i + 1) * 19, dtype="<u2") + 50 * i + 100 * j
                    values.tofile(file)
                    meta["tokens"][split] = len(values)
                    meta["checksums"][split] = checksum(file)
                records[k] = meta
            (root / "inventory.json").write_text(json.dumps({"sources": records}))
            cfg = SimpleNamespace(vocab_size=40478, context=4, batch_size=3)
            out = root / "retained"
            names = ["b", "a"]

            def build(seed):
                return pack(root, names, cfg, out, 10, seed, 8)

            meta = build(73)
            self.assertEqual(meta, build(73))
            arrays = load_file(out / "windows.safetensors")
            normal = Windows(root, names, "train", 4)
            with torch.random.fork_rng(devices=[]):
                for step, actual in enumerate(arrays["train"], start=1):
                    torch.manual_seed(73 + step)
                    np.testing.assert_array_equal(actual, normal.batch(3, "cpu").numpy())
            validation = Windows(root, names, "validation", 4)
            np.testing.assert_array_equal(
                arrays["validation"], validation.batch(8, "cpu", fixed=True).numpy()
            )
            self.assertEqual(sum(meta["windows"]["train"].values()), 30)
            with self.assertRaises(FileExistsError):
                build(74)
            with self.assertRaises(ValueError):
                pack(root, ["../a"], cfg, out, 10, 73, 8)
            (out / "windows.safetensors").write_bytes(b"changed")
            with self.assertRaises(FileExistsError):
                build(73)
