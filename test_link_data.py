import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from gpt.link_data import CORE, NAMES, build, keep_validation


class CombinedData(unittest.TestCase):
    def test_split_after_last_allowed_record(self):
        data = np.array([3, 4, 40477, 2, 40477, 9, 9, 40477, 1, 40477], dtype="<u2")
        np.testing.assert_array_equal(keep_validation(data, 4), data[:5])
        with self.assertRaises(ValueError):
            keep_validation(data, 2)
        with self.assertRaises(ValueError):
            keep_validation(data[:-1], 4)

    def test_core_recipe_and_protected_output(self):
        self.assertEqual(len(NAMES), 13)
        self.assertEqual(sum(item["train_tokens"] for item in CORE.values()), 12_000_000)
        with TemporaryDirectory() as d:
            out = Path(d) / "existing"
            out.mkdir()
            with self.assertRaises(FileExistsError):
                build(Path(d), out)


if __name__ == "__main__":
    unittest.main()
