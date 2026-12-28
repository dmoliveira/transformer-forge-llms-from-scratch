import tempfile
import unittest
from pathlib import Path

import numpy as np

from gpt.dsir import (
    draw,
    effective,
    features,
    log_distribution,
    ordered_plan,
    select,
    soften,
    weights,
)
from gpt.dsir_data import SpanIndex, allocate, check, read
from gpt.dsir_study import CONFIG, candidates, labels, save_tensors, validation_choices


class SelectionTests(unittest.TestCase):
    def test_hashes_include_order_and_repetitions(self):
        values = np.array([[1, 1, 2], [2, 1, 1]])
        a, b = features(values, 10000)
        self.assertEqual(len(a), 5)
        self.assertEqual(a[0], a[1])
        self.assertEqual(a[3], b[4])
        self.assertNotEqual(a[4], b[3])
        self.assertEqual(len(set(a)), 4)
        logp = log_distribution(np.array([[0, 0, 1]]), 3, 0.5)
        np.testing.assert_allclose(np.exp(logp), [2.5 / 4.5, 1.5 / 4.5, 0.5 / 4.5])

    def test_stable_weights_and_capped_ess(self):
        scores = np.array([10000.0, -10000.0, 10.0, 5.0])
        self.assertAlmostEqual(effective(scores), 1)
        np.testing.assert_allclose(weights(scores), weights(scores - 1e5))
        alpha = soften(scores, 0.5)
        self.assertAlmostEqual(effective(scores * alpha), 2)
        self.assertLess(effective(scores * (alpha + 1e-6)), 2)
        self.assertEqual(soften(np.zeros(4), 0.5), 1)
        self.assertEqual(soften(scores, 1), 0)
        with self.assertRaises(ValueError):
            weights([0, np.inf])

    def test_no_replacement_or_shortfall(self):
        noise = np.array([1.0, 2.0, 3.0, 4.0])
        scores = np.array([9e3, 0.0, -900.0, -1e3])
        np.testing.assert_array_equal(draw(scores, noise, 3), [0, 1, 2])
        np.testing.assert_array_equal(draw(np.zeros(4), noise, 2), [3, 2])
        with self.assertRaises(ValueError):
            draw(scores, noise, 5)

    def test_independent_diagnostic_and_seeded_slots(self):
        cfg = {
            **read(CONFIG),
            "sources": ["a", "b"],
            "selection_seeds": [73],
            "draws_per_source": 4,
            "candidates_per_source": 8,
            "steps": 1,
        }
        rng = np.random.default_rng(2026)
        pool = {k: rng.integers(0, 80, (8, 33)) for k in cfg["sources"]}
        target, diagnostic = rng.integers(0, 80, (2, 8, 33))
        p, exposure, chosen = select(pool, pool, target, diagnostic, cfg)
        _, other, again = select(pool, pool, target, diagnostic + 3000, cfg)
        self.assertEqual(chosen, again)
        self.assertNotEqual(exposure, other)
        for s in cfg["sources"]:
            self.assertGreaterEqual(p[s]["policies"]["softened"]["initial_ess"], 4)
        slots = []
        for arm in cfg["arms"]:
            rows, order = ordered_plan(pool, chosen["73-" + arm], 73, cfg)
            self.assertEqual(rows.shape, (1, 8, 33))
            self.assertEqual(len({r.tobytes() for r in rows[0]}), 8)
            slots.append(order.tolist())
        self.assertEqual(slots[0], slots[1])
        self.assertEqual(slots[0], slots[2])
        with self.assertRaises(ValueError):
            ordered_plan(pool, {"a": [1, 2, 2, 3], "b": [1, 2, 3, 4]}, 73, cfg)

    def test_straddling_match_and_bucket_collision(self):
        data = np.arange(50, dtype="<u2")
        hit = data[7:36].tobytes()
        other = data[7:36].copy()
        other[0] += 1
        self.assertEqual(list(SpanIndex({hit}).matches(data, chunk=4)), [(7, hit)])
        self.assertEqual(list(SpanIndex({other.tobytes()}).matches(data, chunk=4)), [])

    def test_no_repeated_spans_or_unfinished_records(self):
        row = np.arange(33, dtype="<u2")
        stream = np.r_[
            row, 40477, row, 40477, row + 100, 40477, row + 200, 40477, row + 300
        ]
        cfg = {
            **read(CONFIG),
            "sources": ["a"],
            "source_fit_documents": 1,
            "candidates_per_source": 2,
        }
        data, stats, private = allocate(cfg, {"a": stream}, {"a": set()}, set())
        self.assertEqual(stats["a"]["unfinished_tokens"], 33)
        self.assertEqual(data["a"]["candidates"].shape, (2, 33))
        self.assertEqual(
            len({r["sha256"] for group in private["a"].values() for r in group}), 3
        )
        with self.assertRaisesRegex(ValueError, "shortfall"):
            allocate(cfg, {"a": stream}, {"a": {2}}, set())

    def test_validation_selection_and_tie(self):
        cfg = read(CONFIG)
        losses = {
            k + "-validation-" + e: float("100" if "-dsir-" in k else "0")
            for k in candidates(cfg)
            for e in ("rust", "python")
        }
        self.assertEqual(len(losses), 96)
        self.assertEqual(len(set(labels(cfg))), 54)
        losses["gpt1-211-dsir-rust-validation-python"] = 99
        result = validation_choices(losses, cfg)
        self.assertEqual(result["gpt1"]["seed"], 211)
        self.assertEqual(result["gpt2"]["seed"], 73)
        losses["gpt1-211-dsir-rust-validation-python"] = float("nan")
        with self.assertRaises(ValueError):
            validation_choices(losses, cfg)

    def test_replay_and_checksum(self):
        with tempfile.TemporaryDirectory() as folder:
            a, b = [Path(folder) / name for name in ("a", "b")]
            arr = np.arange(33, dtype=np.uint16)
            sha = save_tensors(a, train=arr, validation=arr)
            self.assertEqual(sha, save_tensors(b, train=arr, validation=arr))
            save_tensors(b, train=arr + 1, validation=arr)
            with self.assertRaisesRegex(ValueError, "Changed input"):
                check(b, sha)
