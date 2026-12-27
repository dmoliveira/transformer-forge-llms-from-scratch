import csv
import io
import unittest

from gpt.lessons import END, START, as_csv, card, excerpt, replace, validate


class Publication(unittest.TestCase):
    def setUp(self):
        self.note = dict(
            id="first-try",
            topic="Data",
            status="Open",
            title="First <try>",
            observed="1,000 trials",
            response="Our <result>",
            next="Recheck",
            studies=["one"],
        )

    def test_coverage_and_valid_ids(self):
        validate([self.note], {"one"})
        for notes, refs in (
            ([self.note, self.note], {"one"}),
            ([self.note], {"two"}),
            ([self.note], {"one", "two"}),
            ([{**self.note, "next": ""}], {"one"}),
            ([{**self.note, "observed": "=formula"}], {"one"}),
        ):
            with self.assertRaises(ValueError):
                validate(notes, refs)

    def test_reports_are_safe_and_reproducible(self):
        sample = card(self.note, {"one": {"page": "report.html"}})
        self.assertIn("&lt;try&gt;", sample)
        note = excerpt([self.note], "one")
        self.assertNotIn("<result>", note)
        self.assertIn('data-lesson-suite="one"', note)
        html = "before" + START + "old" + END + "after"
        out = replace(html, note)
        self.assertEqual(out, replace(out, note))
        self.assertTrue(out.startswith("before") and out.endswith("after"))
        with self.assertRaises(ValueError):
            replace(out + out, "broken")
        rows = list(csv.DictReader(io.StringIO(as_csv([self.note]))))
        self.assertEqual(rows[0]["observed"], "1,000 trials")
