import json
import subprocess
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import torch
from safetensors.torch import save_file

from gpt.model import Config, build_model
from gpt.score_windows import score, windows
from gpt.scoring_study import schedule


class Scoring(unittest.TestCase):
    def test_invalid_rows_and_warmup(self):
        ids = torch.arange(30).reshape(5, 6)
        cfg = SimpleNamespace(context=5, vocab_size=30)
        self.assertEqual(
            [(warm, len(part)) for warm, part in windows(ids, cfg, 2, 2)],
            [(True, 2), (False, 2), (False, 2), (False, 1)],
        )
        for data, width, warm in (
            (ids, 2, 3),
            (ids, 2, 6),
            (ids, 0, 0),
            (ids + 1, 1, 0),
            (ids[:, :1], 1, 0),
            (ids.float(), 1, 0),
            (-ids, 1, 0),
        ):
            with self.assertRaises(ValueError):
                list(windows(data, cfg, width, warm))

    def test_batched_scores_and_individual_rankings(self):
        torch.set_num_threads(1)
        torch.manual_seed(73)
        model = build_model(Config.load(Path("configs/gpt1-smoke.json"))).eval()
        ids = torch.arange(18).reshape(3, 6)
        record = score(model, ids, "cpu")
        self.assertAlmostEqual(sum(record["losses"]) / 15, model.loss(ids).item(), places=5)
        self.assertEqual(len(record["ranks"]), 75)
        for i, group in enumerate(ids.split(1)):
            one = score(model, group, "cpu")
            self.assertEqual(record["ranks"][i * 25 : i * 25 + 25], one["ranks"])
            for x, y in zip(record["losses"][i * 5 : i * 5 + 5], one["losses"], strict=True):
                self.assertAlmostEqual(x, y, places=5)

    def test_balanced_order(self):
        families = ["gpt1", "gpt2"]
        policies = ["single", "batch", "metal"]
        items = list(schedule(4, families, policies))
        self.assertEqual(len(items), 48)
        self.assertEqual(len(set(items)), 48)
        for model in families:
            for p in policies:
                subset = [s for s in items if s.startswith(model + "-") and ("-" + p + "-") in s]
                self.assertEqual(sum(s.endswith("rust") for s in subset[::2]), 2)
        self.assertEqual(len(list(schedule(4, families, policies[:2]))), 32)
        with self.assertRaises(ValueError):
            list(schedule(3, families, policies))

    @unittest.skipUnless(
        Path("rust/target/debug/transformer-forge").is_file(), "Build the Rust worker for parity"
    )
    def test_paired_warmup_and_partial_batch(self):
        torch.set_num_threads(1)
        for config in ("configs/gpt1-smoke.json", "configs/gpt2-rotary.json"):
            with self.subTest(config=config), TemporaryDirectory() as td:
                root = Path(td)
                cfg = Config.load(config)
                torch.manual_seed(73)
                model = build_model(cfg).eval()
                weights = root / "weights.safetensors"
                data = root / "windows.safetensors"
                save_file(model.state_dict(), weights)
                ids = torch.arange(13 * 33).reshape(13, 33)
                save_file({"ids": ids}, data)
                command = [
                    "rust/target/debug/transformer-forge",
                    "--config",
                    config,
                    "--weights",
                    weights,
                    "--threads",
                    "1",
                    "--device",
                    "cpu",
                    "score",
                    "--input",
                    data,
                    "--batch",
                    "8",
                    "--warmup-rows",
                ]
                output = subprocess.check_output([*command, "8"], text=True, timeout=180)
                seen = [json.loads(line) for line in output.splitlines()]
                self.assertEqual([r["rows"] for r in seen], [8, 8, 5])
                for (warm, x), r in zip(windows(ids, cfg, 8, 8), seen, strict=True):
                    py = score(model, x, "cpu")
                    self.assertEqual(warm, r["warmup"])
                    self.assertEqual(py["ranks"], r["ranks"])
                    torch.testing.assert_close(
                        torch.tensor(py["losses"]), torch.tensor(r["losses"]), rtol=0, atol=1e-5
                    )
                    self.assertGreater(r["ms"], 0)
                    self.assertGreater(r["cpu_ms"], 0)
                invalid = subprocess.run([*command, "7"], capture_output=True, text=True, timeout=180)
                self.assertNotEqual(invalid.returncode, 0)
                self.assertIn("warmup", invalid.stderr)
