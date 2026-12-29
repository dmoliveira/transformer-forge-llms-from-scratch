"""Recompute the released screen, including the complete timing log."""

import copy
import json
import unittest

from gpt.context_inputs import settings
from gpt.context_report import SITE, audit, check_decisions, spread, validate


class ContextEvidenceTest(unittest.TestCase):
    def test_statistics(self):
        r = spread([18, 2, 1, 7])
        self.assertEqual(r["p50"], 4.5)
        self.assertAlmostEqual(r["p95"], 16.35)
        self.assertAlmostEqual(r["p99"], 17.67)
        self.assertEqual(r["total"], 28)

    def test_released_screen(self):
        audit()
        _, _, rows, logs = validate(SITE)
        self.assertEqual(len(logs), 88)
        self.assertEqual((rows["logic"]["blocked"], rows["logic"]["clear"]), (1013, 0))
        self.assertEqual(rows["logic"]["multiple"], 368)
        self.assertEqual(rows["overall"]["targets"], 3968)
        self.assertEqual(rows["overall"]["used_records"], 23)
        self.assertEqual(rows["reasoning"]["other_selected"], 14)
        self.assertEqual(rows["overall"]["direct_lookups"], 3083934)
        self.assertEqual(rows["overall"]["rolling_lookups"], 35134)

    def test_detect_tampering(self):
        raw = json.loads((SITE / "decisions.json").read_bytes())
        for key, bad in [
            ("ranges", lambda d: d[0].__setitem__(1, d[0][1] - 1)),
            ("centered", lambda d: d[0].__setitem__("mask", 1)),
            ("centered", lambda d: d[-1].__setitem__("decision", "kept")),
            ("bounds", lambda d: d[0].__setitem__(0, 1)),
        ]:
            manifest = copy.deepcopy(raw)
            bad(manifest["sources"]["books"][key])
            with self.assertRaises(ValueError):
                check_decisions(manifest, settings())


if __name__ == "__main__":
    unittest.main()
