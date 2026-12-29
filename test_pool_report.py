import random
import unittest

import numpy as np

from gpt.context_scan import SOURCES
from gpt.pool_queries import plan
from gpt.pool_report import check_fragments, ordered_matches
from gpt.pool_stats import combine, new_offsets, old_offsets, panels, screen, stats


class Review(unittest.TestCase):
    def test_new_windows(self):
        _, _, previous, _ = plan()
        before = old_offsets(previous)
        fields = {}
        p = 0
        for src in SOURCES:
            coords = []
            for a, b in previous["sources"][src]["bounds"]:
                n = max(0, b - a - 28)
                coords.append((p, p + n, b - a))
                p += n
            fields["extra_test/" + src] = coords
        for n in [0, 1, 350, p]:
            matched = set(random.Random(872).sample(range(p), n))
            result = new_offsets(fields, previous, matched)
            for src in SOURCES:
                oracle = set()
                for (k, _, length), (a, b) in zip(
                    fields["extra_test/" + src],
                    previous["sources"][src]["bounds"],
                    strict=True,
                ):
                    for start in range(length - 129 + 1):
                        if any(j in matched for j in range(k + start, k + start + 101)):
                            oracle.add(a + start)
                self.assertEqual(oracle, result[src])
            summary = screen(before, result)["total"]
            self.assertEqual(
                summary["clear"] + summary["prior"] + summary["added"], 30534
            )
            self.assertEqual(summary["retained"], 124)
            if n == p:
                self.assertEqual(summary["survive"], 0)

    def test_panels_and_ranges(self):
        positions = combine([[[0, 4], [7, 10]], [[2, 9]]])
        self.assertEqual(positions, set(range(10)))
        report = panels(
            {"k": [(0, 0, 18), (0, 5, 33), (5, 11, 34), (11, 16, 33)]}, positions
        )
        self.assertEqual(report["k"], dict(records=4, affected=2, spans=16, matched=10))

    def test_exact_pairs(self):
        data = np.arange(120, dtype="<u2").tobytes()
        query = data[2:60] + data[-58:]
        ordered_matches(np.array([[1, 0], [91, 1]]), data, query)
        self.assertRaises(ValueError, ordered_matches, np.array([[0, 0]]), data, query)

    def test_statistics(self):
        self.assertEqual(stats([0, 50, 100])["p95"], 95)
        self.assertEqual(stats([0, 50, 100])["p99"], 99)

    def test_accounting(self):
        rows = [
            dict(
                source=s,
                fragments=1,
                withheld=0,
                accepted_tokens=34,
                delimiters=1,
                tokens=35,
                withheld_tokens=0,
                quarantine_sha256="a" * 64,
                starts_33=2,
                accepted_33=2,
                starts_129=0,
                accepted_129=0,
            )
            for s in SOURCES
        ]
        table = {(s, 0): dict(train=35) for s in SOURCES}
        hits = [dict(source=s, protected=0, ranges=[]) for s in SOURCES]
        check_fragments(rows, hits, table, 5)
        rows[-1]["accepted_tokens"] += 1
        self.assertRaises(ValueError, check_fragments, rows, hits, table, 5)
