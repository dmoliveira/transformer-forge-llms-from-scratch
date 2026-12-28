"""Build screened, matched DSIR inputs from private pinned packed records."""

import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from safetensors.numpy import load_file

from .benchmark import digest
from .dsir import digest_array
from .rehearsal_study import fingerprints
from .window_audit import INDEX_SIZE, bucket

PAIRED = Path("runs/paired-006")
BPE = Path("runs/bpe-001")
REPORTS = {
    "gpt1": Path("docs/experiments/paired-005/report.json"),
    "gpt2": Path("docs/experiments/paired-006/report.json"),
    "screen": Path("docs/studies/window-audit-001/report.json"),
    "previous": Path("docs/studies/bpe-001/report.json"),
}
WIDTH = 29


def check(path, expected):
    if digest(path) != expected:
        raise ValueError("Changed input: " + str(path))
    return path


def read(path):
    return json.loads(path.read_text())


def records(stream):
    ends = np.flatnonzero(stream == 40477)
    if not len(ends):
        raise ValueError("Expected packed document separators")
    return np.r_[0, ends[:-1] + 1], ends


class SpanIndex:
    """An approximate bucket can reject a miss. Only a complete span can match."""

    def __init__(self, spans):
        self.spans = spans
        self.used = np.zeros(INDEX_SIZE, dtype=bool)
        rows = np.frombuffer(b"".join(spans), dtype="<u2").reshape(-1, WIDTH)
        self.used[bucket(rows[:, 2], rows[:, 11], rows[:, 23])] = True

    def matches(self, values, chunk=1 << 20):
        if chunk < 1 or values.ndim != 1:
            raise ValueError("Expected flat packed data and a positive block size")
        for start in range(0, len(values) - WIDTH + 1, chunk):
            block = np.ascontiguousarray(
                values[start : start + chunk + WIDTH - 1], dtype="<u2"
            )
            n = len(block) - WIDTH + 1
            keys = bucket(block[2 : 2 + n], block[11 : 11 + n], block[23 : 23 + n])
            for offset in np.flatnonzero(self.used[keys]):
                item = block[offset : offset + WIDTH].tobytes()
                if item in self.spans:
                    yield start + int(offset), item


def bpe_spans(previous):
    """Reconstitute the continuous training streams including overlapping starts."""
    meta = previous["metadata"]
    training, heldout = set(), set()
    for name, plan in meta["plans"].items():
        path = check(BPE / f"plan-{name}.safetensors", plan["sha256"])
        windows = load_file(path)["train"].reshape(-1, 33)
        if not np.array_equal(windows[:-1, -1], windows[1:, 0]):
            raise ValueError("Previous packed plan is discontinuous")
        training.update(
            fingerprints([np.r_[windows[:, 0:32].ravel(), windows[-1, -1]]])
        )
    for split, info in meta["evaluation"].items():
        path = check(BPE / f"{split}.safetensors", info["sha256"])
        heldout.update(fingerprints(load_file(path)["ids"]))
    return training, heldout


def streams(cfg, reports):
    """Pin to the study snapshots. Never substitute the current mounted catalog."""
    dsets = reports["gpt2"]["metadata"]["datasets"]
    if (
        dsets != reports["gpt1"]["metadata"]["datasets"]
        or list(dsets) != cfg["sources"]
    ):
        raise ValueError("Expected both parents to use the same twelve sources")
    streams, validation, test = {}, {}, {}
    for source, item in dsets.items():
        (shard,) = item["shards"]
        (file,) = (PAIRED / "data/packed" / source).glob("*/train.bin")
        path = check(file, shard["packed_sha256"])
        streams[source] = np.memmap(path, dtype="<u2", mode="r")
        if len(streams[source]) != item["train_tokens"]:
            raise ValueError("Training token count changed")
        valid = file.with_name("validation.bin")
        pin = reports["screen"]["checked"][f"paired-006/{source}/validation"]
        values = np.fromfile(check(valid, pin["sha256"]), dtype="<u2")
        starts, ends = records(values)
        if len(ends) != 128 or ends[-1] != len(values) - 1 or min(ends - starts) < 33:
            raise ValueError("Unexpected validation split")
        validation[source] = [values[i:j] for i, j in zip(starts, ends, strict=True)]
        test[source] = load_file(
            check(PAIRED / f"{source}.safetensors", item["test_sha256"])
        )["ids"]
        if test[source].shape != (128, 33):
            raise ValueError("Unexpected test split")
    return streams, validation, test


def screen(cfg, reports, packed, valid, test):
    if cfg["context"] != 32 or cfg["span_width"] != WIDTH:
        raise ValueError(
            "Historical screening is defined for 29-token spans in 33-token rows"
        )
    old_training, old_holdout = bpe_spans(reports["previous"])
    validation_spans = fingerprints(r for group in valid.values() for r in group)
    test_spans = fingerprints(r for group in test.values() for r in group)
    all_holdouts = old_holdout | validation_spans | test_spans
    index = SpanIndex(all_holdouts)
    matches, excluded = set(), defaultdict(set)
    for source, stream in packed.items():
        starts, ends = records(stream)
        for offset, span in index.matches(stream):
            # All indexed spans are within documents and contain no separator.
            position = int(ends.searchsorted(offset))
            if (
                position < len(ends)
                and starts[position] <= offset
                and offset + WIDTH <= ends[position]
            ):
                excluded[source].add(position)
            matches.add(span)
    used, counters, chosen = set(), {}, {}
    for split, groups, opposite in [
        ("validation", valid, test_spans),
        ("test", test, validation_spans),
    ]:
        target = cfg[split + "_per_source"]
        summary, rows = {}, []
        for j, source in enumerate(cfg["sources"]):
            rng = np.random.default_rng([cfg["pool_seed"], j, int(split == "test")])
            keep = set(reports["screen"]["sources"][source]["keep"])
            counts, selected = Counter(), []
            for i in rng.permutation(len(groups[source])):
                row = groups[source][i][:33]
                spans = fingerprints([row])
                if split == "test" and i not in keep:
                    counts["earlier_audit"] += 1
                elif spans & matches:
                    counts["training"] += 1
                elif spans & old_training:
                    counts["bpe_training"] += 1
                elif spans & old_holdout:
                    counts["bpe_holdout"] += 1
                elif spans & opposite:
                    counts["opposite_split"] += 1
                elif spans & used:
                    counts["repeated"] += 1
                elif len(selected) < target:
                    selected.append(int(i))
                    rows.append(row)
                    used.update(spans)
                else:
                    counts["unused"] += 1
            if len(selected) != target:
                raise ValueError(
                    f"Insufficient screened rows for {source}/{split}: {counts}"
                )
            summary[source] = {
                "original": len(groups[source]),
                "selected": selected,
                "counts": dict(counts),
            }
        chosen[split] = np.stack(rows).astype(np.int64)
        counters[split] = summary
    counters["checks"] = {
        "width": WIDTH,
        "test_spans": len(test_spans),
        "validation_spans": len(validation_spans),
        "bpe_holdout_spans": len(old_holdout),
        "bpe_training_spans": len(old_training),
        "historical_spans_in_packed_training": len(matches),
        "validation_test_intersection": len(
            fingerprints(chosen["validation"]) & fingerprints(chosen["test"])
        ),
        "retained_overlap": len(used & (matches | old_training | old_holdout)),
    }
    if (
        counters["checks"]["validation_test_intersection"]
        or counters["checks"]["retained_overlap"]
    ):
        raise ValueError("Held-out screen failed")
    return chosen, counters, excluded, all_holdouts


def allocate(cfg, packed, excluded, heldout):
    """Partition training documents once. Index assignments stay on disk locally."""
    seen, spans = set(), set()
    pool, summaries, provenance = {}, {}, {}
    for j, source in enumerate(cfg["sources"]):
        stream = packed[source]
        starts, ends = records(stream)
        rng = np.random.default_rng([cfg["pool_seed"], j, 2])
        shuffled = iter(rng.permutation(len(ends)))
        groups = {
            "fit": cfg["source_fit_documents"],
            "candidates": cfg["candidates_per_source"],
        }
        if source == cfg["target_source"]:
            groups.update(
                target=cfg["target_documents"], diagnostic=cfg["diagnostic_documents"]
            )
        rejected = Counter()
        private, accepted = {}, {}
        for role, n in groups.items():
            docs, windows = [], []
            for i in shuffled:
                left, right = int(starts[i]), int(ends[i])
                if i in excluded[source]:
                    rejected["heldout_document"] += 1
                    continue
                if right - left < 33:
                    rejected["short"] += 1
                    continue
                sha = digest_array(stream[left:right])
                if sha in seen:
                    rejected["duplicate_record"] += 1
                    continue
                offset = int(rng.integers(left, right - 32))
                row = stream[offset : offset + 33]
                key = fingerprints([row])
                if key & heldout:
                    raise ValueError("Full-stream screen missed a held-out excerpt")
                if key & spans:
                    rejected["repeated_excerpt"] += 1
                    continue
                seen.add(sha)
                spans.update(key)
                docs.append({"position": int(i), "offset": offset, "sha256": sha})
                windows.append(row)
                if len(windows) == n:
                    break
            if len(windows) != n:
                raise ValueError(
                    f"Document shortfall {source}/{role}: {len(windows)} of {n}"
                )
            private[role] = docs
            accepted[role] = np.stack(windows)
        provenance[source] = private
        pool[source] = accepted
        summaries[source] = {
            "available_tokens": len(stream),
            "complete_records": len(ends),
            "unfinished_tokens": len(stream) - int(ends[-1]) - 1,
            "flagged_records": len(excluded[source]),
            "rejected_on_draw": dict(rejected),
            "counts": groups,
            "hashes": {role: digest_array(value) for role, value in accepted.items()},
        }
    if len(seen) != sum(sum(row["counts"].values()) for row in summaries.values()):
        raise ValueError("A document was allocated twice")
    return pool, summaries, provenance
