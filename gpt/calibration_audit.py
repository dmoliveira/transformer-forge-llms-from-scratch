"""Standard-library replay of the released calibration evidence."""

import argparse
import csv
import hashlib
import json
import math
import re
import struct
import subprocess
import tempfile
from collections import defaultdict
from pathlib import Path

from .calibration import fit
from .calibration_stats import (
    compare_answers,
    difference,
    direction_check,
    evaluate,
    paired_indices,
    primary,
)

SITE = Path("docs/studies/calibration-001")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_text())


def near(a, b):
    return math.isclose(a, b, abs_tol=1e-12, rel_tol=1e-12)


def equal(a, b):
    if isinstance(a, dict):
        return (
            isinstance(b, dict)
            and set(a) == set(b)
            and all(equal(a[k], b[k]) for k in a)
        )
    if isinstance(a, list):
        return (
            isinstance(b, list)
            and len(a) == len(b)
            and all(equal(x, y) for x, y in zip(a, b, strict=True))
        )
    if isinstance(a, float):
        return type(b) in (float, int) and near(a, b)
    return a == b


def source_check(meta):
    rev = meta["git_revision"]
    require(re.fullmatch("[a-f0-9]{40}", rev), "Invalid source revision")
    for path, sha in meta["sources"].items():
        blob = subprocess.check_output(["git", "show", f"{rev}:{path}"])
        require(
            hashlib.sha256(blob).hexdigest() == sha, "Source hash differs for " + path
        )
        if path == "configs/calibration-001.json":
            require(json.loads(blob) == meta["settings"], "Collection settings differ")
    previous = Path("docs/studies/rules-001/report.json")
    require(digest(previous) == meta["previous_sha256"], "Previous study changed")
    previous = read(previous)
    require(
        meta["corpus"] == previous["metadata"]["corpus"], "RuleTaker source changed"
    )
    for model, info in meta["models"].items():
        width, trainer = model.split("-")
        old = previous["metadata"]["models"][width]
        expected = (
            old["initial"]
            if trainer == "parent"
            else previous["phases"][model + "-test"]["weights"]
        )
        require(
            info["weights_sha256"] == expected and info["config"] == old["config"],
            "Unmatched frozen model",
        )
    cfg = meta["settings"]
    for split, partition in (("calibration", "validation"), ("test", "test")):
        r = meta["inputs"]["splits"][split]
        require(
            r["partition"] == partition
            and r["packed_sha256"] == meta["corpus"]["checksums"][partition],
            "Wrong source partition",
        )
        require(
            r["positions_sha256"] == cfg[split + "_positions_sha256"], "Changed sample"
        )
        require(
            r["eligible"]
            == sum(
                r[k]
                for k in (
                    "previous_or_reserved",
                    "selected",
                    "suffix_collisions",
                    "remaining_unexamined",
                )
            ),
            "Theory counts disagree",
        )
        require(
            r["rows"] == r["selected"] * 2 == cfg[split + "_theories"] * 2,
            "Incorrect size",
        )


def audit_predictions(site, data):
    cfg = data["metadata"]["settings"]
    rows = defaultdict(list)
    gold = {}
    with (site / "margins.jsonl").open() as stream:
        for line in stream:
            item = json.loads(line)
            require(
                set(item)
                == {
                    "run",
                    "split",
                    "index",
                    "positive",
                    "length",
                    "margin",
                    "logged_margin",
                    "raw_yes",
                    "scaled_yes",
                },
                "Unreviewed observation",
            )
            key = item["run"], item["split"]
            position = item["split"], item["index"]
            require(item["index"] == len(rows[key]), "Ordering differs")
            require(
                type(item["positive"]) is bool and 0 < item["length"] <= 256,
                "Invalid label or length",
            )
            label = (item["positive"], item["length"])
            require(
                gold.setdefault(position, label) == label,
                "Question order differs across runs",
            )
            restored = struct.unpack("<f", struct.pack("<f", item["logged_margin"]))[0]
            require(item["margin"] == restored, "FP32 round trip differs")
            rows[key].append(item)
    expected = {
        f"{w}-{name}-{engine}"
        for w in cfg["widths"]
        for name in cfg["models"]
        for engine in cfg["engines"]
    }
    require(set(data["runs"]) == expected and len(rows) == 36, "Incomplete run matrix")
    draws = paired_indices(
        cfg["test_theories"], cfg["bootstrap_pairs"], cfg["bootstrap_seed"]
    )
    tests, deltas = {}, {}
    for name, run in data["runs"].items():
        width, trainer, engine = name.split("-")
        base = width + "-" + trainer
        lock = data["temperatures"][base]
        require(
            run["inverse"] == lock["inverse"]
            and near(1 / run["inverse"], lock["temperature"]),
            "Incorrect locked scalar",
        )
        for split in ("calibration", "test"):
            entries = rows[name, split]
            info = data["metadata"]["inputs"]["splits"][split]
            require(len(entries) == info["rows"], "Missing margins")
            lengths = [r["length"] for r in entries]
            require(
                sum(n <= int(width) for n in lengths)
                == info["complete_by_width"][width],
                "Context coverage differs",
            )
            samples = [(r["margin"], int(r["positive"])) for r in entries]
            result, values = evaluate(
                samples,
                run["inverse"],
                cfg["confidence_bins"],
                lengths,
                int(width),
                draws if split == "test" else None,
            )
            result["wire_max_abs"] = max(
                abs(r["margin"] - r["logged_margin"]) for r in entries
            )
            require(
                equal(result, run[split]),
                "Recomputed probabilities or metrics differ for " + name,
            )
            for policy in ("raw", "scaled"):
                require(
                    all(
                        near(point[0], item[policy + "_yes"])
                        for point, item in zip(values[policy], entries, strict=True)
                    ),
                    "Changed yes probability",
                )
            if split == "calibration" and engine == "python":
                coefficient, n = fit(
                    samples, *cfg["inverse_temperature"], cfg["bisection_steps"]
                )
                require(
                    near(coefficient, run["inverse"]), "Calibration-only fit differs"
                )
                require(
                    all(
                        near(f["inverse"], coefficient) and f["steps"] == n
                        for f in lock["fits"].values()
                    ),
                    "Independent fits differ",
                )
                require(
                    result["delta"]["nll"] <= 1e-12, "Scalar increased calibration loss"
                )
            if split == "test":
                tests[name] = samples
                require(
                    equal(
                        run["diagnostic"],
                        direction_check(samples, values["scaled"], draws),
                    ),
                    "Post-hoc direction check differs",
                )
                deltas[name] = {
                    k: [
                        b[i] - a[i]
                        for a, b in zip(values["raw"], values["scaled"], strict=True)
                    ]
                    for k, i in [("nll", 1), ("brier", 2)]
                }
        require(
            len(run["max_transform_abs"]) == 4
            and all(
                0 <= v <= 1e-10
                for r in run["max_transform_abs"].values()
                for v in r.values()
            ),
            "Transform discrepancy",
        )
    require(
        equal(primary(data["runs"], deltas, cfg, draws), data["primary"]),
        "Wrong primary comparison",
    )
    return tests


def audit_comparisons(site, data, test):
    flags = read(site / "efficiency.json")["results"]
    require(
        len(flags) == 57 and set(flags) == set(data["comparisons"]),
        "Missing comparison",
    )
    for name, pair in data["comparisons"].items():
        a, b = pair["before"], pair["after"]
        scaled = pair["scaled"]
        require(
            scaled == name.endswith("-temperature") == (a == b), "Incorrect baseline"
        )
        first, second = test[a], test[b]
        if scaled:
            second = [(m * data["runs"][b]["inverse"], y) for m, y in second]
            require(
                flags[name]["passed"] and not flags[name]["flags"],
                "Changing confidence must preserve accuracy and turns",
            )
        checks = compare_answers(first, second)
        for k, v in checks.items():
            require(equal(v, pair[k]), "Changed answer coverage")
        require(
            all(flags[name][k] == v for k, v in checks["questions"].items()),
            "Efficiency result differs",
        )
        raw = data["runs"][a]["test"]["raw"]
        candidate = data["runs"][b]["test"]["scaled" if scaled else "raw"]
        for k, v in difference(raw, candidate).items():
            if k in ("gap", "confidence"):
                continue
            require(near(v, pair[k + "_delta"]), "Incorrect metric comparison")


def audit_timing(site, data):
    times = defaultdict(list)
    for line in (site / "timings.jsonl").read_text().splitlines():
        row = json.loads(line)
        key = row["worker"]
        require(
            set(row)
            == (
                {"worker", "observation", "ms"}
                if key.startswith("apply-")
                else {"worker", "observation", "ms", "batch_nll"}
            ),
            "Invalid timing data",
        )
        require(
            row["observation"] == len(times[key]) and 0 < row["ms"] < math.inf,
            "Invalid timing",
        )
        times[key].append(row["ms"])
    for phase, n in (("calibration", 18), ("test", 18), ("fit", 18), ("apply", 72)):
        group = data["workers"][phase]
        total = data["totals"][phase]
        require(len(group) == n == total["workers"], "Incorrect worker count")
        for key, rec in group.items():
            require(
                rec["peak_rss_mib"] > 0
                and rec["wall_s"] > 0
                and rec["cpu_s"] > 0
                and near(rec["user_s"] + rec["system_s"], rec["cpu_s"]),
                "Missing worker resource measurement",
            )
            if phase == "fit":
                require(rec["fit_ms"] > 0, "Missing fit timing")
                continue
            samples = sorted(times.pop(key))
            latency = rec["latency"]
            count = {"calibration": 48, "test": 64, "apply": 101}[phase]
            require(
                len(samples) == latency["n"] == count
                and near(sum(samples), latency["total_ms"]),
                "Missing measurements",
            )
            for percentile in (50, 95, 99):
                require(
                    samples[math.ceil(count * percentile / 100) - 1]
                    == latency[f"p{percentile}"],
                    "Incorrect percentile",
                )
            attempted = 512 if phase == "apply" else 8
            require(
                near(1000 * count * attempted / sum(samples), rec["questions_per_s"]),
                "Incorrect throughput",
            )
        for k in ("wall_s", "cpu_s"):
            require(
                near(sum(r[k] for r in group.values()), total[k]), "Wrong phase total"
            )
    require(
        not times
        and near(
            sum(v["wall_s"] for v in data["totals"].values()), data["worker_wall_s"]
        ),
        "Bad total worker seconds",
    )


def audit(site, raw=None, source=None, tool=None):
    data = read(site / "report.json")
    outputs = {
        "scores.csv",
        "bins.csv",
        "resources.csv",
        "timings.jsonl",
        "margins.jsonl",
        "efficiency.json",
    }
    require(
        set(data["files"]) == outputs
        and {p.name for p in site.iterdir()} == outputs | {"report.json"},
        "Unexpected publication files",
    )
    for filename, sha in data["files"].items():
        require(digest(site / filename) == sha, "File changed: " + filename)
    for file, count in (("scores.csv", 72), ("bins.csv", 720), ("resources.csv", 126)):
        with (site / file).open() as f:
            require(sum(1 for _ in csv.DictReader(f)) == count, "Missing CSV rows")
    source_check(data["metadata"])
    test = audit_predictions(site, data)
    audit_comparisons(site, data, test)
    audit_timing(site, data)
    if raw is not None:
        from .calibration_data import build
        from .calibration_report import export

        require(
            tool is not None
            and digest(tool) == read(site / "efficiency.json")["source_sha256"],
            "Use the matching evaluator",
        )
        with tempfile.TemporaryDirectory(dir=raw, prefix=".audit-") as temp:
            root = Path(temp)
            meta = data["metadata"]
            require(
                build(source, meta["settings"], root) == meta["inputs"],
                "Input reconstruction differs",
            )
            export(raw, root / "export", tool)
            for f in site.iterdir():
                require(
                    digest(f) == digest(root / "export" / f.name),
                    "Export mismatch: " + f.name,
                )
    print(
        "Verified 9 frozen checkpoints, 18 matched settings, 57 comparisons and 126 timed workers"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--site", type=Path, default=SITE)
    p.add_argument("--raw", type=Path)
    p.add_argument("--source", type=Path, default=Path("runs/rules-stage"))
    p.add_argument("--tool", type=Path)
    args = p.parse_args()
    audit(args.site, args.raw, args.source, args.tool)
