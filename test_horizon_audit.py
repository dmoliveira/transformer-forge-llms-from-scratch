"""Keep checkpoint selection, costs and restart evidence distinct from test quality."""

import copy
import json
import unittest
from itertools import product
from pathlib import Path

from gpt.horizon_audit import restart_errors, valid_delta, validate_selection
from gpt.horizon_design import ARMS, ENGINES, search_jobs, select_rates, select_seeds
from gpt.horizon_tables import keys, totals

CFG = json.loads(Path("configs/horizon-001.json").read_text())


def fixture():
    def worker(steps):
        return dict(wall_s=2.0, cpu_s=1.0, peak_rss_mib=24.0, steps=steps)

    search = {}
    for k, f, a, r, t in search_jobs(CFG):
        search[k] = dict(
            **worker(48),
            family=f,
            arm=a,
            trainer=t,
            seed=73,
            peak_lr=CFG["rates"][r],
            validation_loss=5.0 if r == "low" else 5.5,
        )
    choices = select_rates(CFG, {k: x["validation_loss"] for k, x in search.items()})
    training = {}
    reused = {}
    for f, a, s, t in product(CFG["families"], ARMS, CFG["selection_seeds"], ENGINES):
        k = f"{f}-{s}-{a}-{t}"
        name = f"{f}-low-{a}-{t}"
        training[k] = dict(search[name], seed=s)
        if s == CFG["search_seed"]:
            reused[k] = name
    losses = {k: r["validation_loss"] for k, r in training.items()}
    models = {f: {"config": {"peak_lr": 0.0005}} for f in CFG["families"]}
    rates = {
        f + "-" + tag: {"config": {"peak_lr": r}}
        for f in models
        for tag, r in CFG["rates"].items()
    }
    return dict(
        metadata=dict(settings=CFG, rates=rates, models=models),
        preflight={"workers": {i: worker(1) for i in range(8)}},
        rate_choice=dict(workers=search, rates=choices),
        training=training,
        restarts={i: {"worker": worker(24)} for i in range(16)},
        scoring={i: worker(0) for i in range(48)},
        generation={i: worker(0) for i in range(48)},
        selection=dict(
            reused=reused,
            receipts=dict.fromkeys(training, "dummy"),
            validation_loss=losses,
            **select_seeds(CFG, losses),
        ),
    )


class AuditRules(unittest.TestCase):
    def test_accounting(self):
        d = fixture()
        validate_selection(d)
        ledger = totals(d)
        self.assertEqual(ledger["selected_updates"], 1152)
        self.assertEqual(ledger["total_updates"], 1928)
        self.assertEqual(ledger["total_cpu_s"], 152.0)
        self.assertEqual(ledger["total_worker_s"], 304.0)
        self.assertEqual(len(keys(CFG)), 168)
        d["selection"]["reused"].popitem()
        with self.assertRaisesRegex(ValueError, "twice"):
            validate_selection(d)

    def test_reject_contamination_or_mislabeling(self):
        d = fixture()
        for path, key, v in [
            (("rate_choice", "rates", "gpt2-free"), "key", "high"),
            (("selection", "selected", "gpt1"), "seed", 73),
            (("training", "gpt1-137-cosine-python"), "seed", 211),
            (("training", "gpt1-73-free-rust"), "wall_s", 1.0),
            (("metadata", "models", "gpt2", "config"), "peak_lr", 0.001),
        ]:
            changed = copy.deepcopy(d)
            obj = changed
            for label in path:
                obj = obj[label]
            obj[key] = v
            with self.subTest(path=path), self.assertRaises(ValueError):
                validate_selection(changed)

    def test_look_past_identical_means(self):
        full = [
            dict(step=25, train_loss=2.0, window_losses=[2.0, 2.0]),
            dict(step=32, val_loss=2.0, window_losses=[1.0, 3.0]),
        ]
        swapped = [full[0], dict(full[1], window_losses=[3.0, 1.0])]
        self.assertEqual(
            restart_errors(full, swapped, 24),
            dict(train_loss=0.0, val_loss=0.0, windows=2.0),
        )
        with self.assertRaisesRegex(ValueError, "segment"):
            restart_errors(full, swapped[:1], 24)
        for changed, delta in [(1, 0.0), (0, 0.5), (3, 1.0), (1, float("nan"))]:
            self.assertFalse(
                valid_delta(dict(values=2, values_changed=changed, max_abs=delta))
            )
