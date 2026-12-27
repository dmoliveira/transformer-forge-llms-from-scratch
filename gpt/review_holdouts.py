"""Recompute the screened test table from public JSONL logs using the Python standard library."""

import argparse
import hashlib
import json
import math
from pathlib import Path
from statistics import mean


def read(path):
    return json.loads(path.read_bytes())


def close(actual, expected):
    if not math.isclose(actual, expected, rel_tol=1e-10, abs_tol=1e-10):
        raise ValueError(f"Recomputed {actual}, expected {expected}")


def audited_rows(audit):
    """Rebuild row choices. Overlapping reasons are counted just once."""
    size = audit["source_size"]
    universe = set(range(size))
    if (audit["width"], size, len(audit["sources"])) != (33, 128, 12):
        raise ValueError("Unexpected study shape")
    retained = {}
    for name, s in audit["sources"].items():
        reject = set(s["training"]) | set(s["validation"]) | set(s["repeated"])
        use = sorted(universe - reject)
        if not use or not reject <= universe or s["removed"] != sorted(reject) or s["keep"] != use:
            raise ValueError(f"Invalid exclusion list for {name}")
        retained[name] = use
    if sum(map(len, retained.values())) != audit["eligible"]:
        raise ValueError("Wrong screened count")
    return retained


def loss_and_hits(rows):
    tokens = sum(x["tokens"] for x in rows)
    if any(
        x["tokens"] != 32
        or not 0 <= x["top1"] <= x["top5"] <= 32
        or not math.isfinite(x["loss"])
        or x["loss"] < 0
        for x in rows
    ):
        raise ValueError("Invalid language observation")
    return {
        "loss": mean(x["loss"] for x in rows),
        "top1": 100 * sum(x["top1"] for x in rows) / tokens,
        "top5": 100 * sum(x["top5"] for x in rows) / tokens,
    }


def verify(rows, keep, record, original):
    offset = 0
    filtered = []
    scores = []
    for name, selection in keep.items():
        length = 128 if original else len(selection)
        group = rows[offset : offset + length]
        if len(group) != length:
            raise ValueError("Missing rows")
        offset += length
        if original:
            group = [group[i] for i in selection]
        parts = loss_and_hits(group)
        for metric, result in parts.items():
            close(result, record["datasets"][name][metric])
        scores.append(parts)
        filtered.extend(group)
    if len(rows) != offset:
        raise ValueError("Additional rows")
    summary = {}
    for metric, num in loss_and_hits(filtered).items():
        close(num, record["pooled"][metric])
        summary[metric] = mean(m[metric] for m in scores)
        close(summary[metric], record["macro"][metric])
    close(math.exp(summary["loss"]), record["macro"]["perplexity"])
    return summary


def load_screen(root, meta):
    f = root / "window-audit-001/report.json"
    if hashlib.sha256(f.read_bytes()).hexdigest() != meta["screen_sha256"]:
        raise ValueError("Test membership changed")
    return audited_rows(read(f))


def review(root):
    folder = root / "rescore-001"
    report = read(folder / "report.json")
    keep = load_screen(root, report["metadata"])
    total = 0
    print("Model · runtime   parent   four   six   nine   twelve   change (4 to 12)")
    for model in ("gpt1", "gpt2"):
        for runtime in ("python", "rust"):
            scores = []
            for stage in ("parent", "base", "literature", "math", "logic"):
                key = f"{model}-{stage}-{runtime}"
                rec = report["runs"][key]
                raw = (folder / (key + ".jsonl")).read_bytes()
                if hashlib.sha256(raw).hexdigest() != rec["log"]:
                    raise ValueError(f"Log digest changed for {key}")
                rows = [json.loads(x) for x in raw.splitlines()]
                scores.append(verify(rows, keep, rec, True)["loss"])
                total += len(rows)
            change = scores[-1] - scores[1]
            entry = report["changes"][f"{model}-base-{runtime}..{model}-logic-{runtime}"]
            close(change, entry["loss"])
            print(model, runtime.ljust(7), *(f"{n:8.5f}" for n in scores), f"  {change:+.5f}")
    print(f"{total:,} records and {sum(map(len, keep.values())) * 32:,} retained targets per evaluation")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("docs/studies"))
    review(p.parse_args().root)
