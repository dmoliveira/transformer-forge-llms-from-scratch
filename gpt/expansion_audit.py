"""Inventory an existing, locked expansion without copying training text into the repository."""

import argparse
import hashlib
import json
import re
from datetime import UTC, datetime
from pathlib import Path

SITE = Path("docs")
PLAN = SITE / "mix-10b.json"
REGISTRY = SITE / "checkpoints.json"
LATEST = SITE / "research/packed.json"
OLD = SITE / "research/packed-20261227.json"
SPLITS = ("train", "validation", "test")
CUTOFFS = (1_000_000, 9_000_000, 90_000_000) + (100_000_000,) * 99


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def stamp():
    return datetime.now(UTC).isoformat(timespec="seconds")


def hash_file(path):
    require(not path.is_symlink() and path.is_file(), "Expected a regular file")
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def sha(data):
    return hashlib.sha256(data).hexdigest()


def source_key(text):
    require(re.fullmatch("[a-z][a-z0-9_]*", text), "Invalid source name")
    return text


def check_ids(path, n, expected):
    """Read at most 4 MiB per block. Reject an unexpected tail or an invalid ID."""
    import numpy as np

    require(type(n) is int and n > 0, "Invalid token count")
    require(path.is_file() and not path.is_symlink(), "Expected a regular split")
    require(
        path.stat().st_size == 2 * n,
        f"Incorrect packed length in {path.parent.name}/{path.name}",
    )
    before = path.stat()
    digest = hashlib.sha256()
    size = 0
    with path.open("rb") as f:
        while block := f.read(4 * 1024**2):
            digest.update(block)
            require(
                len(block) % 2 == 0
                and int(np.frombuffer(block, dtype="<u2").max()) < 40478,
                "Outside GPT vocabulary",
            )
            size += len(block)
    after = path.stat()
    require(
        size == 2 * n == after.st_size and before.st_mtime_ns == after.st_mtime_ns,
        "Packed file changed during read",
    )
    require(digest.hexdigest() == expected, "Packed split checksum differs")


def packed(folder, plan, lock, tokenizer):
    require(folder.is_dir() and not folder.is_symlink(), "Expected a shard directory")
    manifest = folder / "manifest.json"
    require(manifest.is_file() and not manifest.is_symlink(), "Incomplete packed shard")
    raw = manifest.read_bytes()
    item = json.loads(raw)
    src, index = source_key(item["source"]), item["index"]
    require(
        src in plan
        and type(index) is int
        and index >= 0
        and folder.name == f"{index:03d}-{src}",
        "Shard identity differs",
    )
    require(
        item["lock"] == lock and item["tokenizer"] == tokenizer,
        "Unexpected plan or tokenizer",
    )
    counts = item["tokens"]
    files = item["sha256"]
    require(
        set(counts) == set(files) and "train" in counts and set(counts) <= set(SPLITS),
        "Unexpected split inventory",
    )
    require(
        set(counts)
        == {f.stem for f in folder.glob("*.bin") if not f.name.startswith(".")},
        "Unlisted or missing split",
    )
    for key, n in counts.items():
        check_ids(folder / (key + ".bin"), n, files[key])
    require(manifest.read_bytes() == raw, "Manifest changed during verification")
    return {
        "source": src,
        "index": index,
        "train": counts["train"],
        "tokens": counts,
        "sha256": files,
        "manifest_sha256": sha(raw),
    }


def raw_status(root, plan):
    """Report exact length, partial and missing files separately. Never count partial files as text."""
    entries = []
    for key, row in plan.items():
        folder = root / "raw" / source_key(key)
        require(not folder.is_symlink(), "Unexpected raw link")
        used = set()
        for index, item in enumerate(row["shards"]):
            name = Path(item["path"]).name
            require(
                name and name not in used and name not in {".", ".."},
                "Invalid raw file mapping",
            )
            used.add(name)
            path = folder / name
            part = folder / (name + ".part")
            require(
                not path.is_symlink() and not part.is_symlink(),
                "Unexpected document link",
            )
            length = path.stat().st_size if path.is_file() else None
            partial = part.stat().st_size if part.is_file() else None
            if length is not None:
                status = "expected_length" if length == item["size"] else "wrong_length"
            else:
                status = "partial" if partial is not None else "missing"
            entries.append(
                {
                    "source": key,
                    "index": index,
                    "status": status,
                    "observed_bytes": length,
                    "partial_bytes": partial,
                }
            )
    return entries


def relation(rows, earlier):
    current = {(r["source"], r["index"]): r for r in rows}
    previous = {(r["source"], r["index"]): r for r in earlier["rows"]}
    require(
        len(current) == len(rows) and len(previous) == len(earlier["rows"]),
        "Repeated shard key",
    )
    changed = [
        key
        for key, r in previous.items()
        if key not in current
        or any(current[key][k] != r[k] for k in ("train", "manifest_sha256"))
    ]
    require(not changed, "Check changed or missing historical shards")
    return {
        "retained": len(previous),
        "added": len(current) - len(previous),
        "added_tokens": sum(
            r["train"] for key, r in current.items() if key not in previous
        ),
    }


def inventory(root, old):
    start = stamp()
    plan = json.loads(PLAN.read_text())
    tokenizer = json.loads(REGISTRY.read_text())["tokenizer"]["sha256"]
    lock = hash_file(PLAN)
    require(hash_file(root / "tokenizer.json") == tokenizer, "Tokenizer hash differs")
    original = json.loads(old.read_text())
    require(original["plan_sha256"] == lock, "Expansion recipe changed")
    raw = raw_status(root, plan)
    base = root / "packed" / "forge"
    folders = sorted(x for x in base.iterdir() if not x.name.startswith("."))
    rows = []
    for path in folders:
        row = packed(path, plan, lock, tokenizer)
        rows.append(row)
        print(
            f"Verified {len(rows)}/{len(folders)}", path.name, row["train"], flush=True
        )
    require(
        folders == sorted(x for x in base.iterdir() if not x.name.startswith(".")),
        "New shards arrived mid-scan",
    )
    result = {
        "began": start,
        "plan_sha256": lock,
        "tokenizer_sha256": tokenizer,
        "prior_sha256": hash_file(old),
        "description": "Read-only scan of packed expansion shards. All listed splits were checked for length, token range and SHA-256 against their manifests. This file lists raw byte lengths. See expansion-checks.json for raw source checksums and the reasoning split recovery. Packed IDs may include repeated text. The training library and this expansion overlap.",
        "change": relation(rows, original),
        "rows": rows,
        "raw": raw,
        "ended": stamp(),
    }
    validate(result, old)
    return result


def validate(result, old=OLD):
    plan = json.loads(PLAN.read_text())
    require(
        result["plan_sha256"] == hash_file(PLAN)
        and result["prior_sha256"] == hash_file(old),
        "Inventory pins differ",
    )
    require(
        result["tokenizer_sha256"]
        == json.loads(REGISTRY.read_text())["tokenizer"]["sha256"],
        "Unexpected tokenizer",
    )
    require(
        result["change"] == relation(result["rows"], json.loads(old.read_text())),
        "Snapshot changes differ",
    )
    require(result["began"] <= result["ended"], "Reversed interval")
    keys = {(k, i) for k, row in plan.items() for i in range(len(row["shards"]))}
    for row in result["raw"]:
        key = (row["source"], row["index"])
        require(key in keys, "Wrong raw index")
        keys.remove(key)
        size = plan[key[0]]["shards"][key[1]]["size"]
        observed, partial = row["observed_bytes"], row["partial_bytes"]
        require(
            all(n is None or (type(n) is int and n >= 0) for n in (observed, partial)),
            "Unexpected raw length",
        )
        expected = (
            ("expected_length" if observed == size else "wrong_length")
            if observed is not None
            else ("partial" if partial is not None else "missing")
        )
        require(row["status"] == expected, "Incorrect raw status")
    require(not keys, "Incomplete source summary")
    require(
        {r["source"] for r in result["rows"]} == set(plan), "Missing expansion source"
    )
    next_index = {k: 0 for k in plan}
    for row in result["rows"]:
        index = row["index"]
        key = row["source"]
        require(
            type(index) is int and index == next_index[key] and index < len(CUTOFFS),
            "Nonconsecutive packed index",
        )
        next_index[key] += 1
        split = {"train": CUTOFFS[index] * plan[key]["target"] // 10_000_000_000}
        if index == 0:
            split.update(validation=4096, test=4096)
        require(row["tokens"] == split, "Unexpected planned shard length")
        require(
            row["train"] == row["tokens"]["train"]
            and set(row["sha256"]) == set(row["tokens"]) <= set(SPLITS),
            "Split mismatch",
        )
        require(
            all(type(n) is int and n > 0 for n in row["tokens"].values()),
            "Invalid split count",
        )
        require(
            all(
                re.fullmatch("[0-9a-f]{64}", digest)
                for digest in [row["manifest_sha256"], *row["sha256"].values()]
            ),
            "Invalid checksum",
        )
    print(
        "Packed",
        sum(r["train"] for r in result["rows"]),
        "training IDs in",
        len(result["rows"]),
        "shards",
        result["change"],
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, help="Rescan an existing local expansion")
    p.add_argument("--previous", type=Path, default=OLD)
    p.add_argument("--output", type=Path)
    p.add_argument("--site", type=Path, default=LATEST)
    args = p.parse_args()
    if args.root:
        if not args.output or args.output.exists() or args.output.is_symlink():
            p.error("Choose a fresh --output file")
        data = inventory(args.root, args.previous)
        with args.output.open("x") as out:
            json.dump(data, out, indent=2, ensure_ascii=False)
            out.write("\n")
    else:
        if args.output:
            p.error("--output requires --root")
        validate(json.loads(args.site.read_text()), args.previous)
