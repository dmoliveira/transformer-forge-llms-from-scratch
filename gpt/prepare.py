"""Fetch pinned Parquet shards and pack GPT-1 token IDs without loading a corpus into RAM."""

import argparse
import hashlib
import json
import os
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pyarrow.parquet as pq
import requests

from .tokenizer import SHA256, load_tokenizer

CATALOG = json.loads((Path(__file__).parents[1] / "datasets/catalog.json").read_text())


def files(source, limit):
    repo, revision = source["repo"], source["revision"]
    endpoint = f"https://huggingface.co/api/datasets/{repo}/revision/{revision}"
    response = requests.get(endpoint, params={"blobs": "true"}, timeout=90)
    response.raise_for_status()
    listing = response.json()
    if listing["sha"] != revision:
        raise ValueError("Dataset revision mismatch")
    shards = [
        item for item in listing["siblings"]
        if item["rfilename"].startswith(source["prefix"]) and item["rfilename"].endswith(".parquet")
    ]
    train = [s for s in shards if not Path(s["rfilename"]).name.startswith("validation-")]
    valid = [s for s in shards if s not in train]
    if not train or (source.get("validation") and not valid):
        raise ValueError("Missing expected dataset split")
    return valid + (train[:limit] if limit else train)


def fetch(source, shard, path):
    expected = shard["lfs"]["sha256"]
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        if shutil.disk_usage(path.parent).free < shard["size"] + 512 * 1024**2:
            raise OSError(f"Insufficient space for {path}. Choose a larger --root.")
        url = f"https://huggingface.co/datasets/{source['repo']}/resolve/{source['revision']}/{shard['rfilename']}"
        with requests.get(url, stream=True, timeout=120) as response:
            response.raise_for_status()
            with path.with_suffix(".part").open("wb") as output:
                for chunk in response.iter_content(1024**2):
                    output.write(chunk)
        candidate = path.with_suffix(".part")
    else:
        candidate = path
    with candidate.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
            raise ValueError(f"SHA-256 mismatch for {candidate}")
    if candidate != path:
        candidate.replace(path)


def pack(tokenizer, path, target, official_split, column, provenance):
    separator = [tokenizer.token_to_id("\n</w>")]
    counts = {"train": 0, "validation": 0}
    documents = dict.fromkeys(counts, 0)
    target.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=target.parent, prefix=".packing-") as temporary:
        work = Path(temporary)
        with (work / "train.bin").open("wb") as train, (work / "validation.bin").open("wb") as valid:
            streams = {"train": train, "validation": valid}
            for batch in pq.ParquetFile(path).iter_batches(batch_size=128, columns=[column]):
                texts = [s.strip() for s in batch.column(0).to_pylist() if s and s.strip()]
                encodings = tokenizer.encode_batch(texts, add_special_tokens=False)
                for text, encoded in zip(texts, encodings):
                    if not encoded.ids:
                        continue
                    split = official_split
                    if split is None:
                        digest = hashlib.blake2b(text.encode(), digest_size=8).digest()
                        split = "validation" if int.from_bytes(digest, "little") % 100 == 0 else "train"
                    # GPT-1 has no dedicated end-of-text token.
                    ids = encoded.ids + separator
                    streams[split].write(np.asarray(ids, dtype="<u2").tobytes())
                    counts[split] += len(ids)
                    documents[split] += 1
        manifest = {"tokens": counts, "documents": documents, "tokenizer_sha256": SHA256}
        manifest.update(provenance)
        (work / "manifest.json").write_text(json.dumps(manifest, indent=2))
        work.rename(target)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", choices=CATALOG)
    parser.add_argument("--root", type=Path, default=Path(os.getenv("FORGE_DATA", "datasets")))
    scope = parser.add_mutually_exclusive_group()
    scope.add_argument("--shards", type=int, default=1, help="number of training shards, plus official validation")
    scope.add_argument("--all", action="store_true", help="process every shard at the pinned revision")
    parser.add_argument("--discard-raw", action="store_true", help="remove newly downloaded Parquet after packing")
    args = parser.parse_args()
    if args.shards < 1:
        parser.error("--shards must be positive")
    source = CATALOG[args.source]
    tokenizer = load_tokenizer(args.root)
    for shard in files(source, None if args.all else args.shards):
        name = Path(shard["rfilename"]).name
        path = args.root / "raw" / args.source / name
        target = args.root / "packed" / args.source / path.stem
        if (target / "manifest.json").exists():
            print(f"Already packed {name}", flush=True)
            continue
        print(f"Preparing {name} ({shard['size']:,} bytes)", flush=True)
        new_download = not path.exists()
        fetch(source, shard, path)
        split = None
        if source.get("validation"):
            split = "validation" if name.startswith("validation-") else "train"
        provenance = dict(source=source, file=shard["rfilename"], sha256=shard["lfs"]["sha256"])
        result = pack(tokenizer, path, target, split, source.get("column", "text"), provenance)
        print(result["tokens"], flush=True)
        if args.discard_raw and new_download:
            path.unlink()


if __name__ == "__main__":
    main()
