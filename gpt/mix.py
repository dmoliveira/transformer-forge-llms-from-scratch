"""Build a bounded four-corpus snapshot without modifying existing packed shards."""
import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pyarrow.parquet as pq

from .prepare import CATALOG, fetch, files
from .tokenizer import SHA256, load_tokenizer

SOURCES = ("tinystories", "wiki", "books", "edu")


def documents(path, tokenizer):
    table = pq.ParquetFile(path)
    column = next(c for c in table.schema.names if c.lower() in {"text", "content"})
    seen = set()
    for batch in table.iter_batches(batch_size=64, columns=[column]):
        texts = []
        for text in batch.column(0).to_pylist():
            # Bound the work per book, including OCR-heavy volumes.
            excerpt = (text or "").strip()[:32000]
            key = hashlib.sha256(excerpt.encode()).digest()
            if key not in seen and len(excerpt) >= 256:
                seen.add(key)
                texts.append(excerpt)
        for encoded in tokenizer.encode_batch(texts):
            ids = encoded.ids[:6144]
            if len(ids) >= 64:
                yield ids + [40477]


def snapshot(name, root, output, budget, tokenizer):
    directory = output / "packed" / name
    directory.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=directory) as tmp:
        work = Path(tmp)
        if name in ("wiki", "tinystories"):
            shards = sorted((root / "packed" / name).glob("*/manifest.json"))
            train = next(p for p in shards if p.parent.name.startswith("train-"))
            valid = next(p for p in shards if (p.parent / "validation.bin").stat().st_size)
            manifest = json.loads(train.read_text())
            validation = json.loads(valid.read_text())
            if any(m["tokenizer_sha256"] != SHA256 for m in (manifest, validation)):
                raise ValueError("Tokenizer mismatch")
            ids = np.fromfile(train.parent / "train.bin", dtype="<u2", count=budget)
            if len(ids) != budget:
                raise ValueError("Training sample exceeds first shard")
            ids.tofile(work / "train.bin")
            values = np.fromfile(valid.parent / "validation.bin", dtype="<u2")
            # Exclude the 32 windows previously used to validate the 10k parent.
            if name == "tinystories":
                ends = np.flatnonzero(values == 40477)
                starts = np.arange(32) * (len(values)-32) // 32
                excluded = set(np.searchsorted(ends, np.r_[starts, starts+32]))
                values = np.concatenate([doc for i, doc in enumerate(np.split(values, ends+1))
                                         if i not in excluded])
            values.tofile(work / "validation.bin")
            manifest.update(documents=dict(train=int((ids == 40477).sum()) + int(ids[-1] != 40477),
                                           validation=int((values == 40477).sum())),
                            tokens=dict(train=budget, validation=len(values)),
                            validation_sha256=validation["sha256"])
        else:
            source = CATALOG[name]
            shard = files(source, 1)[0]
            path = root / "raw" / name / Path(shard["rfilename"]).name
            fetch(source, shard, path)
            train_count = valid_count = train_docs = valid_docs = 0
            with (work / "train.bin").open("wb") as train, (work / "validation.bin").open("wb") as valid:
                for i, ids in enumerate(documents(path, tokenizer)):
                    if i % 3 == 0 and valid_docs < 256:
                        valid.write(np.asarray(ids, dtype="<u2").tobytes())
                        valid_count += len(ids)
                        valid_docs += 1
                    elif train_count < budget:
                        ids = ids[:budget-train_count]
                        train.write(np.asarray(ids, dtype="<u2").tobytes())
                        train_count += len(ids)
                        train_docs += 1
                    if train_count == budget and valid_docs == 256:
                        break
            if train_count != budget or valid_docs != 256:
                raise ValueError(f"Insufficient eligible documents in {name}")
            manifest = dict(source=source, file=shard["rfilename"], sha256=shard["lfs"]["sha256"],
                            tokenizer_sha256=SHA256, tokens=dict(train=train_count, validation=valid_count),
                            documents=dict(train=train_docs, validation=valid_docs))
        # Equal-size held-out pools keep long books from dominating validation.
        valid = np.fromfile(work / "validation.bin", dtype="<u2")
        ends = np.flatnonzero(valid == 40477)
        starts = np.r_[0, ends[:-1]+1]
        eligible = starts[ends - starts >= 64]
        if len(eligible) < 256:
            raise ValueError(f"Insufficient held-out documents in {name}")
        windows = valid[eligible[:256, None] + np.arange(65)]
        windows[:, -1] = 40477
        windows.tofile(work / "validation.bin")
        manifest["tokens"]["validation"] = windows.size
        manifest["documents"]["validation"] = len(windows)
        (work / "manifest.json").write_text(json.dumps(manifest, indent=2))
        work.rename(directory / "sample")
        print(name, manifest["tokens"], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("datasets"))
    parser.add_argument("--output", type=Path, default=Path("runs/mix-balanced"))
    parser.add_argument("--budget", type=int, default=2000000)
    args = parser.parse_args()
    if args.budget < 1024:
        parser.error("Choose at least 1024 tokens per source")
    tokenizer = load_tokenizer(args.root)
    for name in SOURCES:
        manifest = args.output / "packed" / name / "sample/manifest.json"
        if manifest.exists():
            if json.loads(manifest.read_text())["tokens"]["train"] != args.budget:
                parser.error("Use a fresh output directory for a different token budget")
            continue
        snapshot(name, args.root, args.output, args.budget, tokenizer)


if __name__ == "__main__":
    main()
