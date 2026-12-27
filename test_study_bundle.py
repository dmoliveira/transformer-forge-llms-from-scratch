import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from gpt.study_bundle import include, package, publish


class LocalStudy(unittest.TestCase):
    def test_inline_and_navigation(self):
        doc = '<head></head><a href="sampling.html#quality">Read</a><a href="data.html?lesson=test#sample">Start</a>'
        tables = {"example": "</script><script>oops</script>"}
        result = include(doc, tables)
        self.assertEqual(result.count("</script>"), 1)
        self.assertEqual(json.loads(result.split('id="study-data">')[1].split("</script>")[0]), tables)
        self.assertIn('href="sampling.html#quality"', result)
        self.assertIn('from-scratch/data.html?lesson=test#sample"', result)
        with self.assertRaises(ValueError):
            include("no marker", tables)

    def test_reject_overwrite_and_invalid_drive(self):
        with TemporaryDirectory() as root:
            folder = Path(root)
            with self.assertRaises(FileExistsError):
                package(Path("docs"), folder)
            with self.assertRaises(ValueError):
                publish(folder, folder / "other")
