"""Check pinned raw downloads. No network, promotion or changes to source files."""

import argparse
import hashlib
import json
import time
from pathlib import Path

from gpt.expansion_audit import PLAN, hash_file, raw_status, require, stamp


def checked_hash(path, length):
    require(not path.is_symlink() and path.is_file(), "Expected regular input")
    before = path.stat()
    require(before.st_size == length, "Source size changed before check")
    digest = hashlib.sha256()
    size = 0
    with path.open("rb") as f:
        for block in iter(lambda: f.read(4 * 1024**2), b""):
            digest.update(block)
            size += len(block)
    after = path.stat()
    require(
        size == after.st_size == length
        and before.st_mtime_ns == after.st_mtime_ns
        and before.st_ino == after.st_ino,
        "Source changed during check",
    )
    return digest.hexdigest()


def verify_file(root, plan, row, lock, retries=2):
    key, index = row["source"], row["index"]
    pin = plan[key]["shards"][index]
    name = Path(pin["path"]).name
    path = root / "raw" / key / name
    partial = row["status"] == "partial"
    if partial:
        path = path.with_name(name + ".part")
    length = row["partial_bytes"] if partial else row["observed_bytes"]
    result = {
        "source": key,
        "index": index,
        "partial": partial,
        "bytes": length,
        "plan_sha256": lock,
        "began": stamp(),
        "sha256": None,
        "read_errors": 0,
    }
    if length != pin["size"]:
        result["status"] = "missing" if length is None else "wrong_length"
    else:
        for n in range(retries + 1):
            try:
                result["sha256"] = checked_hash(path, length)
                result["status"] = (
                    "verified" if result["sha256"] == pin["sha256"] else "mismatch"
                )
                break
            except OSError:
                result["read_errors"] += 1
                if n == retries:
                    result["status"] = "read_error"
                    break
                time.sleep(3 * (n + 1))
    result["ended"] = stamp()
    return result


def verify(root, dest, only=None):
    plan = json.loads(PLAN.read_text())
    lock = hash_file(PLAN)
    rows = raw_status(root, plan)
    if only:
        chosen = set(only)
        rows = [r for r in rows if f"{r['source']}/{r['index']}" in chosen]
        require(len(rows) == len(chosen), "Unknown source/index")
    rows.sort(key=lambda r: (r["status"] != "partial", r["partial_bytes"] or 0))
    with dest.open("x") as out:
        for i, row in enumerate(rows):
            record = verify_file(root, plan, row, lock)
            print(json.dumps(record), file=out, flush=True)
            print(
                i + 1,
                "/",
                len(rows),
                row["source"],
                row["index"],
                record["status"],
                record["bytes"],
                flush=True,
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--only", nargs="+", help="Optional source/index pairs")
    args = p.parse_args()
    verify(args.root, args.output, args.only)
