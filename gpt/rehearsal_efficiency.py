"""Compare matched rehearsal answers with the host's efficiency evaluator."""

import argparse
import hashlib
import importlib.util
import json
from collections import defaultdict
from pathlib import Path


def task_rows(rows):
    return [dict(task_id=str(row["id"]), passed=row["correct"], turns=1, prompt_tokens=28,
                 completion_tokens=4, cached_prompt_tokens=0, session_prompts=[[[28, 0]]]) for row in rows]


def export(site, tool):
    if not tool.is_file() or tool.suffix != ".py":
        raise ValueError("Provide the reviewed evaluate_efficiency.py file")
    spec = importlib.util.spec_from_file_location("efficiency_evaluator", tool)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    values, previous = defaultdict(list), defaultdict(list)
    for path, target in ((site / "outcomes.jsonl", values), (Path("docs/studies/practice-001/outcomes.jsonl"), previous)):
        for line in path.read_text().splitlines():
            row = json.loads(line)
            target[row["run"]].append(row)

    def compare(a, b):
        if [x["id"] for x in a] != [x["id"] for x in b]:
            raise ValueError("Question order differs")
        result = module.compare_results({"baseline": task_rows(a), "candidate": task_rows(b)}, compact=True)
        return dict(passed=result["passed"], flags=result["flags"],
                    lost=sum(x["correct"] and not y["correct"] for x, y in zip(a, b, strict=True)),
                    gained=sum(not x["correct"] and y["correct"] for x, y in zip(a, b, strict=True)))

    results = {}
    for family in ("gpt1", "gpt2"):
        for seed in (73, 137):
            for trainer in ("python", "rust"):
                for engine in ("python", "rust"):
                    parent = values[f"{family}-parent-direct-{engine}"]
                    control = values[f"{family}-{seed}-arithmetic-{trainer}-direct-{engine}"]
                    for arm in ("arithmetic", "mixed", "language"):
                        key = f"{family}-{seed}-{arm}-{trainer}-direct-{engine}"
                        for split, (lo, hi) in {"repeated": (0, 64), "fresh": (64, 128)}.items():
                            results[f"{key}-{split}-parent"] = compare(parent[lo:hi], values[key][lo:hi])
                            if arm != "arithmetic":
                                results[f"{key}-{split}-arithmetic"] = compare(control[lo:hi], values[key][lo:hi])
                        if seed == 73 and arm == "arithmetic":
                            before = previous[f"{family}-{trainer}-direct-{engine}"]
                            results[f"{key}-previous-practice"] = compare(before, values[key][:64])
            for arm in ("arithmetic", "mixed", "language"):
                for trainer in ("python", "rust"):
                    left = f"{family}-{seed}-{arm}-{trainer}-direct-python"
                    right = f"{family}-{seed}-{arm}-{trainer}-direct-rust"
                    for split, (lo, hi) in {"repeated": (0, 64), "fresh": (64, 128)}.items():
                        results[f"{left}-to-rust-{split}"] = compare(values[left][lo:hi], values[right][lo:hi])
                for engine in ("python", "rust"):
                    left = f"{family}-{seed}-{arm}-python-direct-{engine}"
                    right = f"{family}-{seed}-{arm}-rust-direct-{engine}"
                    for split, (lo, hi) in {"repeated": (0, 64), "fresh": (64, 128)}.items():
                        results[f"{left}-to-rust-trainer-{split}"] = compare(values[left][lo:hi], values[right][lo:hi])
    if len(results) != 264:
        raise ValueError("Incomplete matched comparisons")
    output = site / "efficiency.json"
    if output.exists():
        raise FileExistsError("Preserve the existing efficiency report")
    record = dict(source_sha256=hashlib.sha256(tool.read_bytes()).hexdigest(),
                  comparison="One model call, 28 input and four output tokens per question.",
                  results=results)
    output.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")
    print(len(results), "matched comparisons,", sum(bool(v["flags"]) for v in results.values()), "flagged")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--site", type=Path, required=True)
    parser.add_argument("--tool", type=Path, required=True)
    args = parser.parse_args()
    export(args.site, args.tool)
