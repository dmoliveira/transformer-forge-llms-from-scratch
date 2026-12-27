import unittest

from gpt.packing_study import summarize, work


class Scans(unittest.TestCase):
    def test_verified_read_volume(self):
        counts = [{"a": 4, "b": 2}, {"a": 0, "b": 1}]
        self.assertEqual(work(counts, {"a": 100, "b": 50}), {"train_reads": 3, "train_bytes": 400})

    def test_order_and_hashes_required(self):
        order = ["separate", "combined", "combined", "separate"] + [
            "combined",
            "separate",
            "separate",
            "combined",
        ]
        expected = {"plan": "1e"}
        trials = []
        for method in order:
            n = 2 if method == "separate" else 1
            trials.append(
                dict(
                    method=method,
                    train_bytes=n * 16,
                    train_reads=n,
                    ms=n,
                    cpu_ms=n * 2,
                    peak_rss_mib=9,
                    hashes=expected,
                )
            )
        results, ratios = summarize(trials, expected)
        self.assertEqual(ratios["cpu_ms"], 2)
        self.assertEqual(results["combined"]["train_reads"], 1)
        with self.assertRaises(ValueError):
            summarize(trials[:-1], expected)
        trials[3]["hashes"] = {}
        with self.assertRaises(ValueError):
            summarize(trials, expected)
