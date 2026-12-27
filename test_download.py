import hashlib
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from gpt.download import HASHES, download, resolve_run


class DownloadTests(unittest.TestCase):
    def test_local_paths_and_unknown_names(self):
        self.assertEqual(resolve_run("runs/local"), Path("runs/local"))
        with self.assertRaises(ValueError):
            resolve_run("hf:../unknown")

    @patch("gpt.download.requests.get")
    def test_cached_weights_are_verified_before_reuse(self, get):
        digest = hashlib.sha256(b"fixture").hexdigest()
        get.return_value.content = b"fixture"
        with TemporaryDirectory() as folder, patch.dict(HASHES, {
            "lower-lr.json": digest, "lower-lr-rust.safetensors": digest
        }):
            root = download("lower-lr-rust", Path(folder))
            self.assertIn("lower-lr.json", get.call_args_list[0].args[0])
            self.assertEqual(root, download("lower-lr-rust", Path(folder)))
            self.assertEqual(get.call_count, 2)
            weights = root / "weights.safetensors"
            weights.write_bytes(b"changed")
            with self.assertRaises(ValueError):
                download("lower-lr-rust", Path(folder))
            self.assertEqual(weights.read_bytes(), b"changed")

    @patch("gpt.download.requests.get")
    def test_rotary_download_uses_gpt2_and_matching_config(self, get):
        name = "gpt2-rotary-python"
        get.return_value.content = b"fixture"
        digest = hashlib.sha256(b"fixture").hexdigest()
        with TemporaryDirectory() as folder, patch.dict(HASHES, {
            name + ".json": digest, name + ".safetensors": digest
        }):
            download(name, Path(folder))
            config, weights = [call.args[0] for call in get.call_args_list]
            self.assertIn("/transformer-forge-gpt2-mini/resolve/", config)
            self.assertTrue(config.endswith("/" + name + ".json"))
            self.assertEqual(config[:-5] + ".safetensors", weights)

    @patch("gpt.download.requests.get")
    def test_invalid_response_is_never_saved(self, get):
        get.return_value.content = b"wrong"
        with TemporaryDirectory() as folder, self.assertRaises(ValueError):
            download("stories-10k", Path(folder))
        self.assertFalse(Path(folder, "stories-10k/config.json").exists())
