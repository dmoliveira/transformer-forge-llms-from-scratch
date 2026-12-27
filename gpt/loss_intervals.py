"""Estimate paired loss differences from matched test batches, stratified by dataset."""

import json

import numpy as np

from .benchmark import digest
from .blend import CORE, REPLACEMENTS

TOPICS = {"core": CORE, **{tag: tuple(group) for tag, group in REPLACEMENTS.items()}}
DRAWS = 4000
SEED = 73


def intervals(before, after, indices, names, topics):
    """Keep the same batch for both checkpoints. Resample each source independently."""
    if (
        before.ndim != 2
        or before.shape != after.shape
        or len(before) != len(names)
        or indices.ndim != 3
        or indices.shape[0] != len(names)
        or indices.shape[2] != before.shape[1]
        or not np.isfinite(before).all()
        or not np.isfinite(after).all()
    ):
        raise ValueError("Expected finite loss arrays and complete paired resamples")
    delta = after - before
    simulated = delta[np.arange(len(names))[:, None, None], indices].mean(axis=2)
    changes = {}
    targets = {"all": names, **topics, **{n: [n] for n in names}}
    if len(targets) != 1 + len(names) + len(topics):
        raise ValueError("Ambiguous topic and source names")
    for name, group in targets.items():
        ids = [names.index(n) for n in group]
        changes[name] = dict(
            before=float(before[ids].mean()),
            after=float(after[ids].mean()),
            delta=float(delta[ids].mean()),
            interval=np.quantile(simulated[ids].mean(axis=0), [0.025, 0.975]).tolist(),
        )
    return changes


def summarize_changes(folder, meta, results):
    cfg = meta["settings"]
    names = cfg["sources"]
    batch = cfg["micro_batch"]
    n, rem = divmod(cfg["test_windows_per_source"], batch)
    if rem or n < 2 or sorted(names) != sorted(v for group in TOPICS.values() for v in group):
        raise ValueError("The mixture comparison expects the matched twelve-source test")
    for name in names:
        if digest(folder / (name + ".safetensors")) != meta["datasets"][name]["test_sha256"]:
            raise ValueError("Changed test inputs")
    indices = np.random.default_rng(SEED).integers(n, size=(len(names), DRAWS, n))
    candidates = [item["name"] for item in cfg["iterations"]]
    keys = [*(["parent"] if "parent" in meta else []), *candidates]
    values = {}
    for method in keys:
        for engine in ("python", "rust"):
            key = method + "-" + engine
            per_source = []
            for name in names:
                lines = (folder / key / (name + ".jsonl")).read_text().splitlines()
                records = [json.loads(row) for row in lines]
                if len(records) != n or any(
                    r["tokens"] != batch * results["base-" + engine]["config"]["context"]
                    for r in records
                ):
                    raise ValueError("Incomplete or unequal test batches")
                per_source.append([r["loss"] for r in records])
            values[key] = np.array(per_source)
    changes = {}
    for engine in ("python", "rust"):
        pairs = list(zip(keys, keys[1:])) + [(candidates[0], candidates[-1])]
        for start, end in pairs:
            a, b = start + "-" + engine, end + "-" + engine
            changes[a + ".." + b] = intervals(values[a], values[b], indices, names, TOPICS)
    for stage in keys:
        a, b = stage + "-python", stage + "-rust"
        changes[a + ".." + b] = intervals(values[a], values[b], indices, names, TOPICS)
    return dict(
        groups=TOPICS,
        unit="paired test batch",
        draws=DRAWS,
        seed=SEED,
        batch_windows=batch,
        batches_per_source=n,
        comparisons=changes,
    )
