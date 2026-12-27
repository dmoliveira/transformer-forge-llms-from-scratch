"""Prepare pinned training-only data for the Transformer Forge reasoning experiments."""
import argparse
from collections import Counter
import itertools
import random
import re
import hashlib
import json
import os
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
import time

import numpy as np
import pyarrow.parquet as pq
import requests

from .prepare import fetch
from .tokenizer import SHA256, load_tokenizer

CATALOG = Path(__file__).parents[1] / "datasets/extension.json"
SOURCES = json.loads(CATALOG.read_text())


def checksum(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def download(root, name):
    source = SOURCES[name]
    for item in source["shards"]:
        file = item["file"]
        if "/" in name or ".." in file or not file.endswith(".parquet"):
            raise ValueError("Invalid path in extension manifest")
        path = root / "raw" / name / Path(file).name
        shard = dict(rfilename=file, size=item["size"], lfs={"sha256": item["sha256"]})
        for attempt in range(4):
            try:
                fetch(source, shard, path)
                break
            except requests.RequestException as error:
                if attempt == 3:
                    raise RuntimeError(f"Could not fetch {name}/{path.name}") from error
                time.sleep(2 ** attempt)
        print(f"Verified {name}/{path.name} ({path.stat().st_size:,} bytes)", flush=True)


# A compact English-only subset. Answers use upstream labels, never executed code.
LOGIC_TASKS = frozenset({
    "boolean_expressions", "web_of_lies", "word_sorting", "dyck_language",
    "object_properties", "space_reasoning", "time_sequence", "zebra_puzzle",
})
FORMAT = 1
HOLDOUT = 256


def format_example(name, row):
    """Return a grouping key and plain text. Keep answers out of question hashes."""
    if name in {"openbooks", "pg19", "finemath"}:
        text = (row["text"] or "").strip()
        if name == "finemath":
            return text, text[:10000]
        # Sample the interior of a book to reduce title pages and legal boilerplate.
        start = min(len(text) // 5, max(0, len(text) - 36000))
        return text, text[start:start+36000]
    if name == "synlogic":
        if row["data_source"] not in LOGIC_TASKS:
            return None
        obj = json.loads(row["extra_info"]["game_data_str"])
        q, a = obj["question"], obj["answer"]
        if re.search(r"[\u3400-\u9fff]", q) or a is None:
            return None
        a = str(a)
    elif name == "openmath":
        q, a = row["problem"], row["generated_solution"]
    elif name == "gsm8k":
        q, a = row["question"], row["answer"]
    elif name in ("arc_easy", "arc_hard"):
        q = row["question"]
        options = dict(zip(row["choices"]["label"], row["choices"]["text"], strict=True))
        answer = row["answerKey"]
        if answer not in options:
            return None
        choices = " ".join(f"({k}) {v}" for k, v in options.items())
        return q, f"Question: {q} {choices} Answer: {answer}. {options[answer]}"
    else:
        raise ValueError(name)
    if not q or not a or not q.strip() or not a.strip() or len(q) + len(a) > 20000:
        return None
    return q, f"Question: {q.strip()} Answer: {a.strip()}"


def fingerprint(text):
    return hashlib.sha256(" ".join(text.casefold().split()).encode()).digest()


def records(name, path):
    file = pq.ParquetFile(path)
    columns = {
        "openbooks": ["text"], "pg19": ["text"], "finemath": ["text"],
        "synlogic": ["data_source", "extra_info"], "openmath": ["problem", "generated_solution"],
    }.get(name)
    small = name in ("openbooks", "pg19")
    for batch in file.iter_batches(batch_size=8 if small else 128, columns=columns, use_threads=False):
        yield batch.to_pylist()


def pack_source(root, name, tokenizer):
    source = SOURCES[name]
    directory = root / "packed" / name
    target = directory / "v1"
    if target.exists():
        prior = json.loads((target / "manifest.json").read_text())
        if prior["source"] != source or prior["format"] != FORMAT or prior["tokenizer_sha256"] != SHA256:
            raise ValueError(f"Snapshot changed for {name}. Choose a fresh directory.")
        for split in ("train", "validation"):
            if checksum(target / f"{split}.bin") != prior["checksums"][split]:
                raise ValueError(f"Damaged packed data for {name}")
        return prior
    directory.mkdir(parents=True, exist_ok=True)
    # Reject questions in the GSM8K train partition before sampling OpenMath.
    seen = set()
    if name == "openmath":
        for item in SOURCES["gsm8k"]["shards"]:
            path = root / "raw" / "gsm8k" / Path(item["file"]).name
            for batch in records("gsm8k", path):
                seen.update(fingerprint(r["question"]) for r in batch)
    rng = random.Random(73)
    counts = Counter()
    held = []
    cap = 8192 if name in ("openbooks", "pg19") else 2048
    limit = 64_000_000 if name in ("finemath", "openmath") else None
    with TemporaryDirectory(dir=directory, prefix=".packing-") as tmp:
        work = Path(tmp)
        # Round-robin across files so a bounded sample draws from every pinned shard.
        streams = [records(name, root / "raw" / name / Path(s["file"]).name) for s in source["shards"]]
        with (work / "train.bin").open("wb") as train:
            for group in itertools.zip_longest(*streams):
                for batch in group:
                    texts = []
                    for row in batch or []:
                        counts["examined"] += 1
                        pair = format_example(name, row)
                        if not pair:
                            counts["filtered"] += 1
                            continue
                        key, text = pair
                        key = fingerprint(key)
                        if key in seen:
                            counts["duplicate"] += 1
                            continue
                        seen.add(key)
                        texts.append(" ".join(text.split()))
                    for encoded in tokenizer.encode_batch(texts, add_special_tokens=False):
                        ids = encoded.ids
                        if len(ids) < 33 or 40477 in ids:
                            counts["short_or_invalid"] += 1
                            continue
                        if len(ids) > cap:
                            if name not in {"pg19", "openbooks", "finemath"}:
                                counts["overlong"] += 1
                                continue
                            counts["excerpted"] += 1
                        ids = np.array(ids[:cap] + [40477], dtype="<u2")
                        counts["eligible"] += 1
                        # Fixed-size reservoir holds complete unseen records until the end.
                        if len(held) < HOLDOUT:
                            held.append(ids)
                            continue
                        j = rng.randrange(counts["eligible"])
                        if j < HOLDOUT:
                            held[j], ids = ids, held[j]
                        train.write(ids.tobytes())
                        counts["train"] += 1
                if limit and train.tell() >= 2 * limit:
                    break
        if len(held) != HOLDOUT or not counts["train"]:
            raise ValueError(f"Too few eligible {name} records: {counts}")
        rng.shuffle(held)
        with (work / "validation.bin").open("wb") as valid:
            for ids in held:
                valid.write(ids.tobytes())
        splits = {s: work / f"{s}.bin" for s in ("train", "validation")}
        manifest = dict(
            source=source, file=f"{name}/v1", format=FORMAT, tokenizer_sha256=SHA256,
            sha256=hashlib.sha256(json.dumps(source, sort_keys=True).encode()).hexdigest(),
            checksums={s: checksum(f) for s, f in splits.items()}, sampling=dict(counts),
            tokens={s: f.stat().st_size // 2 for s, f in splits.items()},
            documents=dict(train=counts["train"], validation=len(held)),
        )
        (work / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        work.rename(target)
    print(name, manifest["tokens"], manifest["sampling"], flush=True)
    return manifest


LABELS = {
    "openbooks": ("English-PD", "Books", "Interior passages from four additional shards of digitized books."),
    "pg19": ("PG-19", "Books", "Long-form Project Gutenberg texts. Read the original terms for each title."),
    "finemath": ("FineMath 4+", "Math", "Filtered web explanations and worked mathematical examples."),
    "openmath": ("OpenMathInstruct-2", "Math", "Generated solutions with one example per normalized question."),
    "gsm8k": ("GSM8K", "Math", "Grade-school word problems with worked solutions from the training split."),
    "arc_easy": ("ARC Easy", "Science", "Science questions with multiple choices, a letter and the correct option."),
    "arc_hard": ("ARC Challenge", "Science", "A harder science question set with distractors."),
    "synlogic": ("SynLogic Easy", "Logic", "Selected logic tasks, including brackets, Boolean expressions and ordering."),
}


def inventory(root):
    """Produce a portable receipt from local files without putting text or paths online."""
    records = {}
    for name, (label, group, description) in LABELS.items():
        base = root / "packed" / name / "v1"
        info = json.loads((base / "manifest.json").read_text())
        src = SOURCES[name]
        if info["source"] != src or info["tokenizer_sha256"] != SHA256:
            raise ValueError(f"Source mismatch for {name}")
        for split, expected in info["checksums"].items():
            if checksum(base / f"{split}.bin") != expected:
                raise ValueError(f"Changed {name}/{split}")
        records[name] = dict(label=label, group=group, description=description, **src,
            tokens=info["tokens"], documents=info["documents"], sampling=info["sampling"],
            raw_bytes=sum(item["size"] for item in src["shards"]), packed_sha256=info["checksums"])
    return dict(version=FORMAT, sources=records, tokenizer_sha256=SHA256,
                train_tokens=sum(r["tokens"]["train"] for r in records.values()),
                train_documents=sum(r["documents"]["train"] for r in records.values()),
                held_out_documents=sum(r["documents"]["validation"] for r in records.values()),
                raw_bytes=sum(r["raw_bytes"] for r in records.values()))


def library_files(root):
    """Use a closed file list even if the caller points to a shared cache."""
    yield root / "tokenizer.json"
    yield root / "extension.json"
    for name, source in SOURCES.items():
        for item in source["shards"]:
            yield root / "raw" / name / Path(item["file"]).name
        for leaf in ("train.bin", "validation.bin", "manifest.json"):
            yield root / "packed" / name / "v1" / leaf
    for split in ("train","validation","test"):
        names = ["ordering", "boolean", "addition", "aliased"]
        if split == "test":
            names += ["reversed", "aliased_reversed"]
        for name in names:
            yield root / "tasks" / f"{name}-{split}.safetensors"
    yield root / "tasks/manifest.json"
    for leaf in ("inventory.json", "index.html", "SHA256SUMS"):
        yield root / leaf


def index_library(root):
    from html import escape
    info = inventory(root)
    (root / "extension.json").write_bytes(CATALOG.read_bytes())
    (root / "inventory.json").write_text(json.dumps(info, indent=2) + "\n")
    cards = []
    for name, row in info["sources"].items():
        links = " · ".join(f'<a href="raw/{name}/{Path(s["file"]).name}">Shard {i+1}</a>'
                          for i,s in enumerate(row["shards"]))
        cards.append(f'''<section><small>{row["group"]}</small><h2>{row["label"]}</h2>
        <p>{row["description"]}</p>
        <strong>{row["tokens"]["train"]:,} tokens</strong> · {row["documents"]["train"]:,} training records
        <p>{links}</p>
        <p><a href="packed/{name}/v1/manifest.json">Manifest</a> · <a href="packed/{name}/v1/train.bin">Packed training IDs</a></p>
        <a href="https://huggingface.co/datasets/{row["repo"]}/tree/{row["revision"]}">{row["repo"]}</a>
        <p>{escape(row["license"])}</p></section>''')
    tasks = '<p><a href="tasks/manifest.json">Paired exercises</a> · Ordering, Boolean gates and addition with reserved splits</p>' if (root/"tasks/manifest.json").is_file() else ""
    (root/"index.html").write_text(f'''<!doctype html><html lang="en"><meta charset="utf-8">
    <meta name="viewport" content="width=device-width, initial-scale=1">
    <title>Training library · Transformer Forge</title>
    <style>body{{margin:5vw auto;width:90%;max-width:1150px;background:#081521;color:#dae6ef;font:17px/1.55 system-ui}}
    a,small{{color:#83e5d0}} small{{text-transform:uppercase;letter-spacing:.12em}}
    h1,strong{{color:#ffbf78}} h1{{font-size:clamp(32px,5vw,62px);margin:8px 0;line-height:1.1}}
    main{{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,330px),1fr));gap:16px}}
    section{{padding:24px;border-radius:18px;background:#112636;border:1px solid #345264;overflow-wrap:anywhere}}
    h2{{margin:.2em 0}} p{{color:#b8cada}}</style>
    <small>Transformer Forge / local library</small><h1>Books, math &amp; reasoning</h1>
    <p>{info["train_tokens"]:,} packed training tokens · {info["train_documents"]:,} training records · {info["held_out_documents"]:,} held out</p>
    <p><a href="inventory.json">Inventory</a> · <a href="SHA256SUMS">Checksums</a> ·
    <a href="https://dmoliveira.github.io/transformer-forge-llms-from-scratch/data.html">Online guide</a></p>
    {tasks}
    <p>Use this folder as the training root. Each packed ID uses two little-endian bytes. The benchmark reserves half the held-out records for testing. Keep source terms with the files.</p>
    <main>{"".join(cards)}</main></html>''')
    lines = []
    for path in library_files(root):
        if path.name == "SHA256SUMS" or not path.is_file():
            continue
        if path.is_symlink() or root.resolve() not in path.resolve().parents:
            raise ValueError(f"Unexpected link in library: {path.name}")
        lines.append(f"{checksum(path)}  {path.relative_to(root)}\n")
    (root / "SHA256SUMS").write_text("".join(lines))


def mirror(src, dst, reserve=10 * 1024**3, *, files=library_files):
    """Publish each file only after verifying the copy. Refuse to replace changed files."""
    if not dst.is_dir():
        raise ValueError("Mount and select an existing library directory")
    if src.resolve() == dst.resolve() or src.resolve() in dst.resolve().parents:
        raise ValueError("Keep the working cache and the mirror separate")
    for path in files(src):
        if not path.is_file() or path.is_symlink() or path.name.endswith(".part"):
            continue
        relative = path.relative_to(src)
        if src.resolve() not in path.resolve().parents:
            raise ValueError("Source link escapes the cache")
        target = dst / relative
        if dst.resolve() not in target.resolve().parents:
            raise ValueError("Destination link escapes the library")
        digest = checksum(path)
        if target.exists():
            if checksum(target) != digest:
                raise FileExistsError(f"Immutable file differs: {relative}")
            continue
        if shutil.disk_usage(dst).free < path.stat().st_size + reserve:
            raise OSError("Insufficient free space on library volume")
        target.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=target.parent, prefix=".copy-") as tmp:
            staged = Path(tmp) / path.name
            shutil.copyfile(path, staged)
            if checksum(staged) != digest:
                raise OSError(f"Copy failed verification: {relative}")
            staged.rename(target)
        print(f"Stored {relative}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(os.getenv("FORGE_LIBRARY", "datasets/extended")))
    parser.add_argument("--sources", nargs="+", choices=SOURCES, default=list(SOURCES))
    parser.add_argument("--download-only", action="store_true")
    parser.add_argument("--tasks", action="store_true", help="Include short paired exercises")
    parser.add_argument("--mirror", type=Path, help="Existing external storage directory")
    args = parser.parse_args()
    if args.root.is_symlink() and not args.root.is_dir():
        parser.error("Library link is offline")
    if not args.root.exists() and args.root == Path("datasets/extended"):
        parser.error("Select a cache using --root or create a datasets/extended link")
    args.root.mkdir(exist_ok=True, parents=True)
    tokenizer = load_tokenizer(args.root)
    if "openmath" in args.sources and "gsm8k" not in args.sources and not args.download_only:
        download(args.root, "gsm8k")
    for name in args.sources:
        download(args.root, name)
        if not args.download_only:
            pack_source(args.root, name, tokenizer)
    if args.tasks and not (args.root / "tasks").exists():
        from .tasks import build
        build(args.root / "tasks", tokenizer)
    if set(args.sources) == set(SOURCES) and not args.download_only:
        index_library(args.root)
    if args.mirror:
        mirror(args.root, args.mirror)


if __name__ == "__main__":
    main()
