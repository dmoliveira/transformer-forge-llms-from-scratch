import json
import subprocess
import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from safetensors.torch import save_file

from gpt.model import Config, build_model


class DecodingTest(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(73)

    def test_prefix_incremental_and_eviction(self):
        for config in ("configs/gpt1-smoke.json", "configs/gpt2-rotary.json"):
            for repeat in (1, 2):
                with self.subTest(config=config, repeat=repeat):
                    c = replace(Config.load(config), passes=repeat)
                    model = build_model(c).eval()
                    tokens = torch.randint(c.vocab_size, (3, c.context + 3))
                    cache = []
                    for i in (6, 7, 8, 9):
                        prefix = tokens[:, :i]
                        a = model.next_logits(prefix)
                        b = model.next_logits(prefix, cache)
                        torch.testing.assert_close(a, b, rtol=1e-5, atol=1e-5)
                        self.assertEqual(len(cache), c.layers * repeat)
                    with self.assertRaises(ValueError):
                        model.next_logits(tokens[:, :15], cache)
                    cache = []
                    for i in range(c.context - 1, c.context + 4):
                        prefix = tokens[:, :i]
                        torch.testing.assert_close(
                            model.next_logits(prefix),
                            model.next_logits(prefix, cache),
                            rtol=1e-5,
                            atol=1e-5,
                        )
                    self.assertFalse(cache)

    def test_reject_training_mode(self):
        model = build_model(Config.load("configs/gpt1-smoke.json"))
        with self.assertRaises(ValueError):
            model.next_logits(torch.tensor([[1, 2]]), [])

    def test_greedy_and_sampling(self):
        for name in ("configs/gpt1-smoke.json", "configs/gpt2-rotary.json"):
            model = build_model(Config.load(name)).eval()
            seed = torch.tensor([[13, 408, 5, 8]])
            for k in (1, 40):
                torch.manual_seed(73)
                ordinary = model.sample(seed, 34, top_k=k)
                torch.manual_seed(73)
                cached = model.sample(seed, 34, top_k=k, cache=[])
                self.assertTrue(torch.equal(cached, ordinary))

    @unittest.skipUnless(Path("rust/target/debug/transformer-forge").is_file(), "build Rust for parity")
    def test_rust_streamed_and_greedy(self):
        for name in ("configs/gpt1-smoke.json", "configs/gpt2-rotary.json"):
            cfg = replace(Config.load(name), passes=2)
            model = build_model(cfg).eval()
            with TemporaryDirectory() as td:
                root = Path(td)
                (root / "config.json").write_text(json.dumps(vars(cfg)))
                save_file(model.state_dict(), root / "weights.safetensors")
                command = [
                    "rust/target/debug/transformer-forge",
                    "--config",
                    root / "config.json",
                    "--weights",
                    root / "weights.safetensors",
                    "--seed",
                    "73",
                    "--threads",
                    "1",
                ]
                ids = torch.tensor([[1, 8, 13, 203], [4, 15, 16, 889]])
                save_file({"ids": ids}, root / "prompts.safetensors")
                request = [
                    "bench",
                    "--greedy",
                    "--batch",
                    "2",
                    "--generate",
                    "32",
                    "--input",
                    root / "prompts.safetensors",
                ]
                output = json.loads(subprocess.check_output([*command, *request, "--kv-cache"]))
                expected = model.sample(ids, 32, top_k=1)[:, 4:].tolist()
                self.assertEqual(output["tokens"], expected)
                self.assertGreater(output["ms"], output["first_ms"])
                sample = ["sample", "--stream", "--ids", "1,8,13,203", "--length", "34", "--kv-cache"]
                result = subprocess.check_output([*command, *sample], text=True).splitlines()
                self.assertEqual(result[0], "ready")
                torch.manual_seed(73)
                self.assertEqual([int(i) for i in result[1:]], model.sample(ids[:1], 34)[0, 4:].tolist())
