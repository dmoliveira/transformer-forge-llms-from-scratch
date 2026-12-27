import io
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from gpt.review_holdouts import audited_rows, loss_and_hits, read, review


class PublishedScreen(unittest.TestCase):
    def test_public_table(self):
        out = io.StringIO()
        with redirect_stdout(out):
            review(Path("docs/studies"))
        self.assertIn("30,720", out.getvalue())

    def test_reject_changed_screen(self):
        screen = read(Path("docs/studies/window-audit-001/report.json"))
        screen["sources"]["books"]["keep"].append(9)
        with self.assertRaises(ValueError):
            audited_rows(screen)

    def test_bad_observation(self):
        with self.assertRaises(ValueError):
            loss_and_hits([{"loss": 2.0, "tokens": 32, "top1": 4, "top5": 3}])
