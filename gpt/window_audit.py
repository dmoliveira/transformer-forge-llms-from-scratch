"""Screen the historical 33-token test rows before any scoring, independent of model output."""

import argparse
import hashlib
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from safetensors.numpy import load_file

from .benchmark import digest, write
from .data import Windows
from .report import read

WIDTH = 33
TAGS = ("training", "validation")
INDEX_SIZE = 1 << 21


def bucket(a, b, c):
    """Fast rejection only. Every candidate is checked against all 33 token IDs."""
    return ((a.astype(np.uint32) << 12) ^ (b.astype(np.uint32) << 6) ^ c) & (INDEX_SIZE - 1)


class WindowIndex:
    def __init__(self, windows):
        self.candidates = defaultdict(list)
        self.used = np.zeros(INDEX_SIZE, dtype=bool)
        for i, row in enumerate(windows):
            a = np.ascontiguousarray(row, dtype="<u2")
            if a.shape != (WIDTH,):
                raise ValueError("Expected exactly 33 IDs per historical example")
            self.used[bucket(a[2:3], a[11:12], a[23:24])] = True
            self.candidates[a.tobytes()].append(i)

    def scan(self, data, chunk=1 << 20):
        """Split by window start. A window can straddle chunk boundaries, never file boundaries."""
        if chunk <= 0 or data.ndim != 1:
            raise ValueError("Expected a flat token array and a positive chunk size")
        found = set()
        for start in range(0, len(data) - WIDTH + 1, chunk):
            block = np.ascontiguousarray(data[start : start + chunk + WIDTH - 1], dtype="<u2")
            n = len(block) - WIDTH + 1
            keys = bucket(block[2 : 2 + n], block[11 : 11 + n], block[23 : 23 + n])
            for offset in np.flatnonzero(self.used[keys]):
                found.update(self.candidates.get(block[offset : offset + WIDTH].tobytes(), ()))
        return found


def select_rows(names, index, excluded, size=128):
    """Keep one occurrence of each exact row. Do not rank rows by performance."""
    repeats = {i for group in index.candidates.values() for i in group[1:]}
    rejected = repeats | excluded["training"] | excluded["validation"]
    if sum(map(len, index.candidates.values())) != len(names) * size:
        raise ValueError("Mismatched row and source counts")
    result = {}
    for j, name in enumerate(names):
        ids = set(range(j * size, (j + 1) * size))

        def local(collection, ids=ids, start=j * size):
            return sorted(i - start for i in ids & collection)

        chosen = local(ids - rejected)
        if not chosen:
            raise ValueError(f"No independent windows left for {name}")
        result[name] = {
            "keep": chosen,
            "repeated": local(repeats),
            "training": local(excluded["training"]),
            "validation": local(excluded["validation"]),
            "removed": local(rejected),
        }
    return result


def build(root, reference, earlier, stories, output):
    meta = read(Path("docs/experiments/paired-006/report.json"))["metadata"]
    previous = read(Path("docs/experiments/paired-005/report.json"))["metadata"]
    if any(previous[k] != meta[k] for k in ("datasets", "pools")):
        raise ValueError("Original studies no longer share the same data")
    names = list(meta["datasets"])
    tests = []
    for name in names:
        f = reference / (name + ".safetensors")
        if digest(f) != meta["datasets"][name]["test_sha256"]:
            raise ValueError("Changed test rows")
        tests.extend(load_file(f)["ids"])
    index = WindowIndex(tests)
    streams = {}
    excluded = {k: set() for k in TAGS}

    def inspect(label, tag, file, expected=None):
        sha = digest(file)
        if expected is not None and sha != expected:
            raise ValueError(f"Changed audit input {label}")
        if file.stat().st_size % 2:
            raise ValueError("Invalid packed file")
        n = file.stat().st_size // 2
        hits = index.scan(np.memmap(file, dtype="<u2", mode="r")) if n else set()
        streams[label] = {"group": tag, "sha256": sha, "tokens": n, "matched_rows": sorted(hits)}
        excluded[tag].update(hits)
        if hits:
            print(label, len(hits), "historical rows", flush=True)

    inventory = read(root / "inventory.json")["sources"]
    if set(inventory) != {*names, "ruletaker", "proofs"}:
        raise ValueError("Use the full 14-stream training directory")
    for name, info in inventory.items():
        for split, tag in (("train", "training"), ("validation", "validation")):
            inspect(
                f"linked/{name}/{split}",
                tag,
                root / "packed" / name / "v1" / (split + ".bin"),
                info["checksums"][split],
            )
    for version, folder in (("paired-002", earlier), ("paired-006", reference)):
        record = read(Path("docs/experiments") / version / "report.json")["metadata"]
        for key, dataset in record["datasets"].items():
            (path,) = (folder / "data/packed" / key).glob("*/validation.bin")
            inspect(f"{version}/{key}/validation", "validation", path)
            if version == "paired-002":
                inspect(
                    f"{version}/{key}/train",
                    "training",
                    path.with_name("train.bin"),
                    dataset["shards"][0]["packed_sha256"],
                )
    core = read(Path("docs/experiments/paired-004/report.json"))["metadata"]
    if any(
        inventory[k]["checksums"]["train"] != v["shards"][0]["packed_sha256"]
        for k, v in core["datasets"].items()
    ):
        raise ValueError("The four parent shards differ from the current library")
    for policy, record in meta["pools"].items():
        path = reference / "pools" / policy / "packed/blend/v1"
        for split, tag in (("train", "training"), ("validation", "validation")):
            inspect(f"mixture/{policy}/{split}", tag, path / (split + ".bin"), record[split + "_sha256"])
    paths = sorted((stories / "packed/tinystories").glob("*/train.bin"))
    if len(paths) != 5:
        raise ValueError("Prepare all TinyStories shards, including the official validation shard")
    for i, p in enumerate(paths):
        inspect(f"TinyStories/{i}/train", "training", p)
    # The original parent evaluates 32 fixed windows. Do not treat the entire
    # official validation archive (also the origin of its test data) as used.
    validation = Windows(stories, ["tinystories"], "validation", 32).batch(32, "cpu", fixed=True).numpy()
    parent_match = set()
    for row in validation:
        parent_match.update(index.scan(row))
    excluded["validation"].update(parent_match)
    # The same step-specific draws were used for all four recipes, both
    # languages and both families. Separate available rows from actual exposure.
    rng = torch.Generator(device="cpu")
    offsets = np.concatenate(
        [
            torch.randint(
                4_000_000 - 32, (4,), generator=rng.manual_seed(meta["settings"]["seed"] + step)
            ).numpy()
            for step in range(1, meta["settings"]["steps"] + 1)
        ]
    )
    offset_hash = hashlib.sha256(offsets.astype("<i8").tobytes()).hexdigest()
    if any(r["draws"]["starts_sha256"] != offset_hash for r in (meta, previous)):
        raise ValueError("Could not reproduce training draws")
    draws = {}
    for policy in meta["pools"]:
        data = np.memmap(
            reference / "pools" / policy / "packed/blend/v1/train.bin", mode="r", dtype="<u2"
        )
        matches = [index.candidates.get(data[i : i + WIDTH].tobytes(), []) for i in offsets]
        draws[policy] = {
            "windows": len(offsets),
            "matching_windows": sum(bool(m) for m in matches),
            "matched_rows": sorted({r for m in matches for r in m}),
        }
    source_rows = select_rows(names, index, excluded)
    # Identify exactly how many test rows duplicated the 96 validation inputs
    # actually scored, as distinct from all validation candidates on disk.
    fixed = (
        Windows(reference / "pools/base", ["blend"], "validation", 32)
        .batch(96, "cpu", fixed=True)
        .numpy()
    )
    active = set()
    for row in fixed:
        active.update(index.scan(row))
    report = {
        "width": WIDTH,
        "source_size": 128,
        "original": len(tests),
        "unique": len(index.candidates),
        "eligible": sum(len(v["keep"]) for v in source_rows.values()),
        "training_matches": len(excluded["training"]),
        "validation_matches": len(excluded["validation"]),
        "parent_fixed_matches": sorted(parent_match),
        "mixture_fixed_matches": sorted(active),
        "draws": draws,
        "draws_sha256": offset_hash,
        "matching_validation_windows": sum(bool(index.scan(row)) for row in fixed),
        "test_hashes": {k: v["test_sha256"] for k, v in meta["datasets"].items()},
        "sources": source_rows,
        "checked": streams,
        "script_sha256": digest(Path(__file__)),
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists() and read(output) != report:
        raise FileExistsError("Select a new audit output to preserve previous evidence")
    write(output, report)
    print({k: v for k, v in report.items() if type(v) is int})
    print("Original 96 validation windows matched", len(active), "test records")
    for k, v in source_rows.items():
        print(k, {field: len(ids) for field, ids in v.items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("datasets/with-proofs"))
    parser.add_argument("--reference", type=Path, default=Path("runs/paired-006"))
    parser.add_argument("--earlier", type=Path, default=Path("runs/paired-002"))
    parser.add_argument("--stories", type=Path, default=Path("datasets"))
    parser.add_argument("--output", type=Path, required=True)
    a = parser.parse_args()
    build(a.data, a.reference, a.earlier, a.stories, a.output)
