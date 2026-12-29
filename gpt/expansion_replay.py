"""Rebuild one reasoning shard in fresh storage. Never modify an existing dataset.

The matching earlier splits are required before a replacement is emitted. Invoke
with --root pointing at the expansion, --index and an unused local --output.
"""

import argparse
import hashlib
import json
import os
import re
from pathlib import Path

from gpt.expansion_audit import CUTOFFS, PLAN, check_ids, hash_file, require, stamp

FILTER = re.compile(
    r"-----BEGIN [A-Z ]*PRIVATE KEY-----|AKIA[A-Z0-9]{16}|ghp_[a-zA-Z0-9]{36}"
)


def render(record):
    question, answer = record["prompt"], record["answer"]
    if not question or answer is None:
        return ""

    def text(v):
        return v if isinstance(v, str) else json.dumps(v, ensure_ascii=False)

    return (text(question) + "\nAnswer: " + text(answer)).strip()


def documents(records, seen):
    for record in records:
        item = render(record)
        if len(item) < 64 or FILTER.search(item):
            continue
        canonical = " ".join(item.lower().split()).encode()
        digest = hashlib.blake2b(canonical, digest_size=16).digest()
        if digest in seen:
            continue
        seen.add(digest)
        for offset in range(0, len(item), 16384):
            yield item[offset : offset + 16384], offset + 16384 >= len(item)


def batches(items):
    batch, total = [], 0
    for part, last in items:
        batch.append((part, last))
        total += len(part)
        if len(batch) >= 64 or total >= 65536:
            yield batch
            batch, total = [], 0
    if batch:
        yield batch


def encoded(root, recipe, tokenizer, used):
    import numpy as np
    from pyarrow import parquet

    seen = set()
    for index, shard in enumerate(recipe["shards"]):
        path = root / "raw" / "reasoning" / Path(shard["path"]).name
        require(
            path.stat().st_size == shard["size"] and hash_file(path) == shard["sha256"],
            "Raw reasoning checksum differs",
        )
        used.append(index)
        print("Matched pinned reasoning source", index, flush=True)
        with parquet.ParquetFile(path) as reader:
            records = (
                r
                for b in reader.iter_batches(
                    64, columns=["prompt", "answer"], use_threads=False
                )
                for r in b.to_pylist()
            )
            for group in batches(documents(records, seen)):
                encodings = tokenizer.encode_batch_fast(
                    [t for t, _ in group], add_special_tokens=False
                )
                for enc, (_, end) in zip(encodings, group, strict=True):
                    yield (
                        np.asarray(enc.ids + ([40477] if end else []), dtype="<u2"),
                        end,
                    )


def split_shards(stream, sizes, holdout=4096):
    """Finish the last held-out document before starting the next split."""
    import numpy as np

    held = {}
    for key in ("validation", "test"):
        size, pieces = 0, []
        while True:
            arr, last = next(stream)
            pieces.append(arr)
            size += len(arr)
            if size >= holdout and last:
                break
        held[key] = np.concatenate(pieces)[:holdout]
    rest = np.empty(0, dtype="<u2")
    for i, length in enumerate(sizes):
        data = np.empty(length, dtype="<u2")
        j = 0
        while j < length:
            if not len(rest):
                rest = next(stream)[0]
            take = min(len(rest), length - j)
            data[j : j + take] = rest[:take]
            j += take
            rest = rest[take:]
        yield {"train": data, **(held if i == 0 else {})}


def reconstruct(root, index, out):
    from gpt.tokenizer import SHA256, load_tokenizer

    started = stamp()
    require(0 < index < len(CUTOFFS), "Expected an expansion training index")
    require(not out.exists() and not out.is_symlink(), "Choose fresh staging storage")
    require(
        not out.resolve().is_relative_to(root.resolve()), "Stage outside the source"
    )
    require(hash_file(root / "tokenizer.json") == SHA256, "Tokenizer mismatch")
    tokenizer = load_tokenizer(root)
    lock = hash_file(PLAN)
    recipe = json.loads(PLAN.read_text())["reasoning"]
    sizes = [s * recipe["target"] // 10**10 for s in CUTOFFS[: index + 1]]
    used = []
    stream = encoded(root, recipe, tokenizer, used)
    verified = 0
    for i, data in enumerate(split_shards(stream, sizes)):
        base = root / "packed" / "forge" / f"{i:03}-reasoning"
        manifest = base / "manifest.json"
        meta = {
            "source": "reasoning",
            "index": i,
            "tokenizer": SHA256,
            "lock": lock,
            "tokens": {k: len(x) for k, x in data.items()},
            "sha256": {k: hashlib.sha256(x).hexdigest() for k, x in data.items()},
        }
        require(
            json.loads(manifest.read_text()) == meta,
            "Reconstruction differs from manifest",
        )
        verified += len(data)
        print("Replayed", i, meta["tokens"], flush=True)
    stream.close()
    target = base / "train.bin"
    require(
        target.is_file() and not target.is_symlink() and target.stat().st_size == 0,
        "This recovery only stages a replacement for an empty split",
    )
    out.mkdir()
    with (out / "train.bin").open("xb") as dest:
        dest.write(memoryview(data["train"]))
        dest.flush()
        os.fsync(dest.fileno())
    check_ids(out / "train.bin", sizes[-1], meta["sha256"]["train"])
    report = {
        "began": started,
        "ended": stamp(),
        "source": "reasoning",
        "index": index,
        "split": "train",
        "observed_bytes": 0,
        "expected_bytes": sizes[-1] * 2,
        "raw_indices_verified": used,
        "splits_reproduced": verified,
        "match": meta["sha256"]["train"],
        "manifest_sha256": hash_file(manifest),
    }
    with (out / "replay.json").open("x") as f:
        json.dump(report, f, indent=2)
        f.write("\n")
    print("Staged a matching split after checking", verified, "digests.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", required=True, type=Path)
    p.add_argument("--index", required=True, type=int)
    p.add_argument("--output", required=True, type=Path)
    args = p.parse_args()
    reconstruct(args.root, args.index, args.output)
