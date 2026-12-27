import json
import unittest
from pathlib import Path

import numpy as np

from gpt.window_audit import WIDTH, WindowIndex, select_rows


class TestWindowChecks(unittest.TestCase):
    def test_candidate_is_compared_in_full(self):
        sample = np.arange(WIDTH, dtype="<u2")
        similar = sample.copy()
        similar[20] += 7
        table = WindowIndex([sample, similar, sample])
        self.assertEqual(table.scan(sample), {0, 2})
        self.assertEqual(table.scan(sample[:-1]), set())
        self.assertEqual(table.scan(similar), {1})
        different = sample.copy()
        different[0] += 1
        self.assertEqual(table.scan(different), set())
        for chunk in (1, 2, 5, 33, 49, 1000):
            with self.subTest(chunk=chunk):
                data = np.concatenate([np.full(chunk - 1, 40477, dtype="<u2"), sample, similar])
                self.assertEqual(table.scan(data, chunk=chunk), {0, 1, 2})

    def test_vectorized_matches_equal_direct_comparisons(self):
        rng = np.random.default_rng(73)
        data = rng.integers(0, 40478, size=10000, dtype="<u2")
        choices = [data[i : i + WIDTH] for i in (0, 3, 821, 822, 5103, 9967, 37, 999, 371)]
        choices.append(choices[1])
        choices.extend([rng.integers(0, 40478, WIDTH, dtype="<u2") for _ in range(16)])
        truth = {i for i, a in enumerate(choices) if a.tobytes() in data.tobytes()}
        self.assertEqual(WindowIndex(choices).scan(data, 83), truth)
        self.assertEqual(WindowIndex(choices).scan(data.astype(np.int64)), truth)

    def test_selection_handles_overlapping_reasons(self):
        examples = [np.full(WIDTH, n) for n in (1, 2, 3, 3, 5, 6, 7, 8)]
        result = select_rows(
            ["a", "b"], WindowIndex(examples), {"training": {0, 4}, "validation": {0, 7}}, 4
        )
        self.assertEqual(result["a"]["keep"], [1, 2])
        self.assertEqual(result["a"]["removed"], [0, 3])
        self.assertEqual(result["b"]["keep"], [1, 2])

    def test_published_screen_records_are_disjoint(self):
        d = json.loads(Path("docs/studies/window-audit-001/report.json").read_text())
        self.assertEqual(d["original"], 1536)
        self.assertEqual(d["unique"], 1498)
        self.assertEqual(d["eligible"], 1421)
        self.assertEqual(d["matching_validation_windows"], 1)
        for section in d["sources"].values():
            rejected = set(section["training"] + section["validation"] + section["repeated"])
            self.assertEqual(set(section["removed"]), rejected)
            self.assertEqual(set(section["keep"]), set(range(128)) - rejected)
        for draws in d["draws"].values():
            self.assertEqual(draws["windows"], 6400)
            self.assertEqual(draws["matching_windows"], 0)
