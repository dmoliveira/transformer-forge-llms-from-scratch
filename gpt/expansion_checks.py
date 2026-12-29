"""Reconcile the raw download audit with a verified packed snapshot.

Each source/index is one file. The first scan must be complete. Follow-up scans
repeat only the changed files. Do not count earlier failed attempts as new data.
"""

import argparse
import json
from collections import Counter
from datetime import datetime, timedelta
from pathlib import Path

from gpt.expansion_audit import LATEST, OLD, PLAN, SITE, hash_file, require, validate

LOG = SITE / "research/expansion-checks.json"


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def timepoint(value):
    t = datetime.fromisoformat(value)
    require(t.utcoffset() == timedelta(0), "Expected a UTC timestamp")
    return t


def inspect_scan(plan, records, lock, existing=None):
    missing = {
        (s, i) for s, recipe in plan.items() for i in range(len(recipe["shards"]))
    }
    latest = {} if existing is None else dict(existing)
    for row in records:
        require(
            set(row)
            == {
                "source",
                "index",
                "partial",
                "bytes",
                "plan_sha256",
                "began",
                "ended",
                "sha256",
                "read_errors",
                "status",
            },
            "Unexpected source fields",
        )
        key = row["source"], row["index"]
        require(
            type(key[1]) is int and key in missing,
            "Unexpected or repeated source index",
        )
        missing.remove(key)
        require(timepoint(row["began"]) <= timepoint(row["ended"]), "Reversed raw scan")
        require(row["plan_sha256"] == lock, "Source lock differs")
        require(
            type(row["partial"]) is bool
            and type(row["read_errors"]) is int
            and row["read_errors"] >= 0,
            "Invalid raw state",
        )
        pin = plan[key[0]]["shards"][key[1]]
        n = row["bytes"]
        require(n is None or type(n) is int and n >= 0, "Invalid raw byte count")
        digest = row["sha256"]
        if n != pin["size"]:
            status = "missing" if n is None else "wrong_length"
            require(digest is None, "Unverified file has a digest")
        elif digest is None:
            require(row["read_errors"] > 0, "Unexplained missing digest")
            status = "read_error"
        else:
            require(
                isinstance(digest, str)
                and len(digest) == 64
                and all(c in "0123456789abcdef" for c in digest),
                "Invalid digest",
            )
            status = "verified" if digest == pin["sha256"] else "mismatch"
        require(row["status"] == status, "Raw checksum outcome differs")
        if key in latest:
            require(
                timepoint(latest[key]["ended"]) <= timepoint(row["began"]),
                "Out-of-order recheck",
            )
        latest[key] = row
    require(existing is not None or not missing, "Incomplete baseline audit")
    return latest


def check_replay(replay, snapshot, checked):
    row = next(
        r for r in snapshot["rows"] if r["source"] == "reasoning" and r["index"] == 10
    )
    require(
        set(replay)
        == {
            "source",
            "index",
            "split",
            "began",
            "ended",
            "manifest_sha256",
            "observed_bytes",
            "expected_bytes",
            "match",
            "raw_indices_verified",
            "splits_reproduced",
        },
        "Unexpected replay fields",
    )
    require(
        timepoint(replay["began"])
        <= timepoint(replay["ended"])
        <= timepoint(snapshot["began"]),
        "Verify packed data after recovery",
    )
    require(
        replay["source"] == row["source"]
        and replay["index"] == row["index"]
        and replay["split"] == "train",
        "Unexpected recovered split",
    )
    require(
        replay["manifest_sha256"] == row["manifest_sha256"]
        and replay["match"] == row["sha256"]["train"],
        "Replay checksum differs",
    )
    require(
        replay["expected_bytes"] == row["train"] * 2 and replay["observed_bytes"] == 0,
        "Wrong recovered byte count",
    )
    require(
        replay["raw_indices_verified"] == [0]
        and checked["reasoning", 0]["status"] == "verified",
        "Recheck replay origin",
    )
    require(
        replay["splits_reproduced"]
        == sum(
            len(r["tokens"])
            for r in snapshot["rows"]
            if r["source"] == row["source"] and r["index"] <= row["index"]
        ),
        "Incomplete prefix replay",
    )


def review(bundle, snapshot, plan):
    require(
        set(bundle) == {"plan_sha256", "snapshot_sha256", "replay", "scans"},
        "Unexpected audit fields",
    )
    lock = bundle["plan_sha256"]
    require(lock == snapshot["plan_sha256"], "Different input plan")
    checked = None
    for scan in bundle["scans"]:
        checked = inspect_scan(plan, scan, lock, checked)
    require(checked, "Missing audit")
    check_replay(bundle["replay"], snapshot, checked)
    require(len(snapshot["raw"]) == len(checked), "Raw inventory differs")
    for row in snapshot["raw"]:
        key = row["source"], row["index"]
        receipt = checked[key]
        require(
            receipt["status"] == "verified"
            and not receipt["partial"]
            and receipt["bytes"] == row["observed_bytes"]
            and row["status"] == "expected_length",
            "Unverified source in final inventory",
        )
    return {
        "sources": len(plan),
        "files": len(checked),
        "bytes": sum(r["bytes"] for r in checked.values()),
        "initial_parts": sum(r["partial"] for r in bundle["scans"][0]),
        "initial_status": dict(Counter(r["status"] for r in bundle["scans"][0])),
        "rechecks": sum(map(len, bundle["scans"][1:])),
        "splits": sum(len(r["tokens"]) for r in snapshot["rows"]),
        "training_ids": sum(r["train"] for r in snapshot["rows"]),
        "validation_ids": sum(
            r["tokens"].get("validation", 0) for r in snapshot["rows"]
        ),
        "test_ids": sum(r["tokens"].get("test", 0) for r in snapshot["rows"]),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--snapshot", type=Path, default=LATEST)
    p.add_argument("--previous", type=Path, default=OLD)
    p.add_argument("--checks", type=Path, default=LOG)
    p.add_argument("--scans", type=Path, nargs="+")
    p.add_argument("--replay", type=Path)
    args = p.parse_args()
    snap = json.loads(args.snapshot.read_text())
    validate(snap, args.previous)
    if bool(args.scans) != bool(args.replay):
        p.error("--scans and --replay go together")
    if args.scans:
        bundle = {
            "plan_sha256": hash_file(PLAN),
            "snapshot_sha256": hash_file(args.snapshot),
            "replay": json.loads(args.replay.read_text()),
            "scans": [read_jsonl(path) for path in args.scans],
        }
    else:
        bundle = json.loads(args.checks.read_text())
    require(
        bundle["snapshot_sha256"] == hash_file(args.snapshot), "Recheck snapshot bytes"
    )
    print(json.dumps(review(bundle, snap, json.loads(PLAN.read_text())), indent=2))
    if args.scans:
        with args.checks.open("x") as out:
            json.dump(bundle, out, indent=2)
            out.write("\n")


if __name__ == "__main__":
    main()
