import unittest

import numpy as np

from gpt.whole_windows import EOT, Boundaries


class CompleteRecords(unittest.TestCase):
    def test_nearest_legal_window_matches_bruteforce(self):
        rng = np.random.default_rng(73)
        for _ in range(40):
            sizes = rng.integers(2, 20, size=10)
            stops = np.cumsum(sizes)
            stream = np.zeros(sum(sizes) + int(rng.integers(10)), dtype="<u2")
            stream[stops - 1] = EOT
            for width in (3, 13, 25):
                record = Boundaries(stream, width)
                valid = []
                for start in range(len(stream) - width + 1):
                    expected = [
                        i for i, n in enumerate(stops) if start <= n - sizes[i] and n <= start + width
                    ]
                    self.assertEqual(list(record.inside(start)), expected)
                    if expected:
                        valid.append(start)
                if not valid:
                    with self.assertRaises(ValueError):
                        record.nearest(0)
                else:
                    for offset in range(len(stream) - width + 1):
                        want = min(valid, key=lambda x: (abs(x - offset), x))
                        self.assertEqual(record.nearest(offset), want)

    def test_document_ending_at_last_target_and_trailing_fragment(self):
        tracker = Boundaries(np.array([3, 4, EOT, 5, 6, 7, EOT, 8, 9]), 4)
        self.assertEqual(tracker.describe()["tail"], 2)
        self.assertEqual(list(tracker.inside(3)), [1])
        self.assertEqual(tracker.nearest(5), 3)
        with self.assertRaises(ValueError):
            tracker.inside(6)
        with self.assertRaises(ValueError):
            tracker.nearest(-1)
        with self.assertRaises(ValueError):
            Boundaries(np.array([EOT, 1, EOT]), 2)

    def test_tie_prefers_earlier_and_existing_offsets_stay_fixed(self):
        tracker = Boundaries(np.array([3, 4, EOT, 5, 6, 7, EOT, 8, 9, 10, EOT]), 4)
        self.assertEqual(tracker.nearest(5), 3)
        self.assertEqual(tracker.nearest(3), 3)
        self.assertEqual(tracker.nearest(6), 7)
