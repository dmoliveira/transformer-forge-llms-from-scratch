"""Run the host's matched efficiency check on final-position correctness."""

import argparse
import gzip
import hashlib
import importlib.util
import json
from collections import defaultdict
from pathlib import Path

from .bpe_efficiency import task_rows


def export(site, tool):
    spec = importlib.util.spec_from_file_location("efficiency_evaluator", tool)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    report = json.loads((site / "report.json").read_text())
    n = report["metadata"]["evaluation"]["test"]["rows"]
    rows = defaultdict(list)
    with gzip.open(site / "scores.jsonl.gz", "rt") as stream:
        for line in stream:
            item = json.loads(line)
            key = item["run"].replace("-score-", "-")
            rows[key].append({"index": item["index"], "last_top1": item["last_top1"]})
    if set(rows) != set(report["scoring"]) or any(
        [x["index"] for x in group] != list(range(n)) for group in rows.values()
    ):
        raise ValueError("Mismatched evaluation positions")
    tasks = {key: task_rows(group) for key, group in rows.items()}
    comparisons = {}
    for key, pair in report["comparisons"].items():
        a, b = tasks[pair["before"]], tasks[pair["after"]]
        result = module.compare_results({"baseline": a, "candidate": b}, compact=True)
        comparisons[key] = {
            "passed": result["passed"],
            "flags": result["flags"],
            "extra_turns": sum(
                y["turns"] - x["turns"] for x, y in zip(a, b, strict=True)
            ),
            "gained": sum(
                not x["passed"] and y["passed"] for x, y in zip(a, b, strict=True)
            ),
            "lost": sum(
                x["passed"] and not y["passed"] for x, y in zip(a, b, strict=True)
            ),
        }
    out = {
        "source_sha256": hashlib.sha256(tool.read_bytes()).hexdigest(),
        "scope": f"Last-position top-1 on {n} fixed 32-token contexts. Each uses one pass and one scored prediction in a batch of eight. Full metrics cover all {32 * n} targets.",
        "results": comparisons,
    }
    with (site / "efficiency.json").open("x") as stream:
        json.dump(out, stream, allow_nan=False, indent=2)
        stream.write("\n")
    print(
        len(comparisons),
        "contrasts,",
        sum(bool(v["flags"]) for v in comparisons.values()),
        "flagged",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--site", type=Path, required=True)
    p.add_argument("--tool", type=Path, required=True)
    args = p.parse_args()
    export(args.site, args.tool)
