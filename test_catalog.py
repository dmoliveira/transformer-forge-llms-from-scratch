import hashlib
import json
import re
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from gpt.checkpoints import SITE, catalog
from gpt.download import CHECKPOINTS, HASHES, download


class Checkpoints(unittest.TestCase):
    def test_browser_pins_match_the_native_clients(self):
        spec = catalog()
        self.assertEqual(spec, json.loads(SITE.read_text()))
        self.assertEqual(len(spec["models"]), len(CHECKPOINTS))
        for entry in spec["models"]:
            self.assertTrue(re.fullmatch("[a-z0-9-]+", entry["name"]))
            self.assertEqual(entry["rotary"], "rotary" in entry["name"])
            self.assertIn(entry["config"], HASHES)
            section = "studies" if entry["experiment"] in {"practice-001", "rehearsal-001"} else "experiments"
            self.assertTrue((Path("docs") / section / entry["experiment"] / "report.json").is_file())
            if section == "studies":
                self.assertIn("Experimental", entry["description"])
                self.assertIn("language loss increased", entry["description"])
            self.assertTrue(entry["hub"].startswith("https://huggingface.co/"))

    @patch("gpt.download.requests.get")
    def test_all_resolved_paths(self, get):
        old = catalog()
        data = b"fixture"
        get.return_value.content = data
        digest = hashlib.sha256(data).hexdigest()
        with TemporaryDirectory() as folder, patch.dict(HASHES, {name: digest for name in HASHES}):
            for entry in old["models"]:
                name = entry["name"]
                get.reset_mock()
                download(name, Path(folder))
                self.assertEqual(
                    [call.args[0] for call in get.call_args_list],
                    [entry["hub"] + entry["config"], entry["hub"] + name + ".safetensors"],
                )
