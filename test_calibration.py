import json
import math
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

from gpt.calibration import fit, predict, sigmoid, transform
from gpt.calibration_data import select, unique_theory
from gpt.calibration_study import extract, measure, seal, sealed


class Temperature(unittest.TestCase):
    def test_closed_form_solution_and_bounds(self):
        rows = [(1, 1)] * 3 + [(1, 0)]
        inverse, n = fit(rows)
        self.assertEqual(n, 64)
        self.assertAlmostEqual(inverse, math.log(3), places=12)
        self.assertAlmostEqual(sigmoid(inverse), 0.75)
        self.assertEqual(fit([(1.0, 1), (-1.0, 0)]), (100.0, 0))
        self.assertEqual(fit([(1.0, 0), (-1.0, 1)]), (0.01, 0))
        self.assertEqual(fit([(0.0, 1), (0.0, 0)]), (1.0, 0))

    def test_scores_remain_finite_on_extreme_logits(self):
        rows = [(-1000.0, 1), (0.0, 0), (1000.0, 0)]
        self.assertEqual(
            transform(rows, 10),
            [[0.0, 10000.0, 1.0], [0.5, math.log(2), 0.25], [1.0, 10000.0, 1.0]],
        )
        for value in (0, -1, math.nan, math.inf):
            with self.assertRaises(ValueError):
                transform(rows, value)
        for bad in ([], [(math.nan, 1)], [(2.0, 2)]):
            with self.assertRaises(ValueError):
                fit(bad)

    def test_warmup_does_not_enter_the_timed_population(self):
        record = predict([(0.2, 0), (-0.1, 1)], 0.4, 2, 7)
        self.assertEqual(len(record["values"]), 2)
        self.assertEqual(len(record["latency_ms"]), 7)
        self.assertTrue(all(ms > 0 for ms in record["latency_ms"]))

    def test_paired_screening_rejects_reused_theory_or_suffix(self):
        self.assertEqual(
            unique_theory([1, 9, 2, 3, 9, 1, 9], 9), unique_theory([2, 3, 9, 1, 9], 9)
        )
        groups = {
            n: [[(n, np.array([n, 2, 3, 4]))], [(n + 4, np.array([n, 3, 4, 5]))]]
            for n in (1, 2, 3)
        }
        seen = {(2, 2, 3, 4)}
        cfg = {"widths": [4, 8], "test_theories": 1, "seed": 7}
        data, _, lengths, meta = select(
            groups, {1}, seen, cfg, "test", {"answers": [7, 8]}
        )
        self.assertEqual(data.shape, (2, 11))
        self.assertEqual(sorted(data[:, -1]), [0, 1])
        self.assertEqual(data[:, 4].tolist(), [3, 3])
        self.assertEqual(meta["previous_or_reserved"], 1)
        self.assertEqual(lengths, [4, 4])
        with self.assertRaisesRegex(ValueError, "after screening"):
            select(groups, {1}, seen, cfg, "test", {"answers": [7, 8]})

    def test_decision_log_reproduces_margin_order(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "margins.jsonl"
            row = {
                "index": 0,
                "margins": [0.2, -0.2],
                "ms": 1.0,
                "task": "ruletaker",
                "loss": math.log1p(math.exp(-0.2)),
            }
            path.write_text(json.dumps(row))
            values, _ = extract(path, [1, 0], 2)
            self.assertEqual(values[0], (float(np.float32(0.2)), 1))
            with self.assertRaisesRegex(ValueError, "candidate order"):
                extract(path, [0, 1], 2)

    def test_selection_seal_and_worker_logging(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            seal(root, "temperatures", {"temperature": 2.0})
            self.assertEqual(sealed(root, "temperatures"), {"temperature": 2.0})
            with self.assertRaises(FileExistsError):
                seal(root, "temperatures", {})
            (root / "temperatures.json").write_text("{}")
            with self.assertRaisesRegex(ValueError, "Input changed"):
                sealed(root, "temperatures")
            path = root / "out.log"
            result = measure([sys.executable, "-S", "-c", "print('OK')"], path)
            self.assertEqual(path.read_text(), "OK\n")
            self.assertGreater(result["peak_rss_mib"], 0)
            self.assertGreater(result["wall_s"], 0)
            self.assertGreater(result["cpu_s"], 0)
            with self.assertRaises(FileExistsError):
                measure([sys.executable, "-S", "-c", "print('again')"], path)

    @unittest.skipUnless(shutil.which("rustc"), "Optional Rust parity check")
    def test_native_scalar_fit_probabilities_and_losses(self):
        with tempfile.TemporaryDirectory() as folder:
            tool = Path(folder) / "calibration"
            path = Path(folder) / "examples.tsv"
            subprocess.run(
                ["rustc", "--edition=2021", "rust/src/bin/calibration.rs", "-o", tool],
                check=True,
            )

            def native(action, *args):
                return json.loads(
                    subprocess.check_output([tool, action, path, *map(str, args)])
                )

            for rows in (
                [(1.0, 1)] * 3 + [(1.0, 0)],
                [(1000.0, 0), (-1000.0, 1), (0.0, 1)],
                [(0.0, 1), (0.0, 0)],
            ):
                path.write_text("".join(f"{m} {y}\n" for m, y in rows))
                scalar, steps = fit(rows)
                result = native("fit", 0.01, 100, 64)
                self.assertAlmostEqual(result["inverse"], scalar, places=12)
                self.assertEqual(result["steps"], steps)
                for b in (0.01, 1.0, scalar, 100.0):
                    values = native("apply", b, 3, 4)
                    np.testing.assert_allclose(
                        values["values"], transform(rows, b), rtol=1e-12, atol=1e-12
                    )
                    self.assertEqual(len(values["latency_ms"]), 4)
