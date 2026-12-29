"""Check the public DSIR evidence and optionally reconstruct it from private inputs."""

import argparse
import csv
import gzip
import hashlib
import json
import math
import re
import subprocess
import tempfile
from collections import defaultdict
from pathlib import Path
from statistics import mean


def read(path):
    return json.loads(path.read_text())


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def expect(test, message):
    if not test:
        raise ValueError(message)


def close(a, b):
    return math.isclose(a, b, rel_tol=1e-10, abs_tol=1e-10)


def check_clock(record, samples):
    clock = record["latency"]
    expect(
        all(math.isfinite(x) and x > 0 for x in samples)
        and clock["n"] == len(samples)
        and close(clock["mean_ms"], mean(samples))
        and close(clock["total_ms"], sum(samples)),
        "Timing coverage differs",
    )
    for q in (50, 95, 99):
        expect(
            clock[f"p{q}"] == sorted(samples)[math.ceil(q * len(samples) / 100) - 1],
            "Incorrect nearest-rank percentile",
        )


def grouped(path):
    groups = defaultdict(list)
    with path.open() as stream:
        for line in stream:
            row = json.loads(line)
            groups[row.pop("run")].append(row)
    return groups


def audit_inputs(meta):
    cfg = meta["settings"]
    rev = meta["git_revision"]
    expect(re.fullmatch("[0-9a-f]{40}", rev), "Invalid study commit")
    from .audit_sources import check

    expect(not check(rev, meta["sources"]), "Source hash changed")
    recipe = "configs/dsir-001.json"
    expect(
        recipe in meta["sources"]
        and json.loads(subprocess.check_output(["git", "show", f"{rev}:{recipe}"]))
        == cfg,
        "Effective recipe differs from committed configuration",
    )
    screen = meta["screen"]
    expect(
        not screen["checks"]["retained_overlap"]
        and not screen["checks"]["validation_test_intersection"],
        "Holdout collision",
    )
    for split in ("validation", "test"):
        n = cfg[split + "_per_source"]
        expect(
            meta["evaluation"][split]["rows"] == n * len(cfg["sources"]),
            "Unexpected split size",
        )
        for item in screen[split].values():
            selected = item["selected"]
            expect(
                len(set(selected)) == len(selected) == n
                and all(0 <= i < item["original"] for i in selected),
                "Bad row selection",
            )
            expect(
                sum(item["counts"].values()) + n == item["original"],
                "Split counts do not reconcile",
            )
    for s in cfg["sources"]:
        pool = meta["pool"][s]
        profiles = meta["selector"][s]["policies"]
        expect(
            pool["counts"]["fit"] == 128 and pool["counts"]["candidates"] == 256,
            "Unexpected pool quota",
        )
        expect(
            close(profiles["uniform"]["initial_ess"], 256)
            and profiles["softened"]["initial_ess"] >= 128 - 1e-9,
            "Invalid ESS",
        )
        expect(
            profiles["dsir"]["exponent"] == 1 and profiles["uniform"]["exponent"] == 0,
            "Unexpected sampling rule",
        )
    for seed in cfg["selection_seeds"]:
        slots = set()
        for arm in cfg["arms"]:
            plan = meta["plans"][f"{seed}-{arm}"]
            slots.add(plan["source_order_sha256"])
            expect(
                plan["steps"] == 192 and plan["supervised_targets"] == 49152,
                "Budget changed",
            )
            expect(set(plan["exposure"]) == set(cfg["sources"]), "Source missing")
            for s, row in plan["exposure"].items():
                expect(
                    row["documents"] == 128
                    and row["targets"] == 4096
                    and not row["shortfall"],
                    "Unequal source exposure",
                )
                for name, count in row["shared_with"].items():
                    other = meta["plans"][f"{seed}-{name}"]["exposure"][s]
                    expect(
                        other["shared_with"][arm] == count and 0 <= count <= 128,
                        "Invalid draw overlap",
                    )
        expect(len(slots) == 1, "Source order changed between arms")


def audit_training(site, data):
    meta = data["metadata"]
    traces = grouped(site / "training.jsonl")
    expect(
        set(traces) == set(data["training"]) and len(traces) == 48,
        "Unexpected training workers",
    )
    for key, record in data["training"].items():
        family, seed, arm, _ = key.split("-")
        plan = meta["plans"][f"{seed}-{arm}"]
        updates = [x for x in traces[key] if "train_loss" in x]
        valid = [x for x in traces[key] if "val_loss" in x]
        expect([x["step"] for x in updates] == list(range(1, 193)), "Missing update")
        expect(
            [x["step"] for x in valid] == list(range(0, 193, 32))
            and valid == record["validation"],
            "Validation trace differs",
        )
        expect(
            record["plan_sha256"] == plan["sha256"]
            and record["config_sha256"] == meta["models"][family]["config_sha256"],
            "Wrong plan or config",
        )
        expect(
            close(record["last_25"], mean(r["train_loss"] for r in updates[-25:])),
            "Late training loss changed",
        )
        expect(
            close(record["mean_loss"], mean(r["train_loss"] for r in updates)),
            "Mean training loss changed",
        )
        check_clock(record, [x["train_ms"] for x in updates])
        if key.endswith("-python"):
            base = key.removesuffix("-python")
            rust = traces[base + "-rust"]
            pairs = list(
                zip(updates, (x for x in rust if "train_loss" in x), strict=True)
            )
            expect(
                all(close(a["lr"], b["lr"]) for a, b in pairs), "Learning rates differ"
            )
            delta = max(abs(a["train_loss"] - b["train_loss"]) for a, b in pairs)
            expect(
                close(delta, data["training_pairs"][base]["max_update_loss_abs"]),
                "Training pair mismatch",
            )


def audit_scores(site, data):
    cfg = data["metadata"]["settings"]
    width, n = cfg["context"], cfg["test_per_source"]
    valid_hash = re.compile("[0-9a-f]{64}")
    finals = defaultdict(list)
    totals = defaultdict(lambda: [0.0, 0, 0, 0])
    allowed = {
        "run",
        "index",
        "source",
        "losses",
        "hits1",
        "hits5",
        "last_top1",
        "top1_sha256",
        "top5_sha256",
    }
    with gzip.open(site / "scores.jsonl.gz", "rt") as stream:
        for line in stream:
            row = json.loads(line)
            expect(set(row) == allowed, "Unreviewed score fields")
            name = row["run"].replace("-score-", "-")
            i = len(finals[name])
            expect(
                row["index"] == i and row["source"] == cfg["sources"][i // n],
                "Score position or source differs",
            )
            expect(
                len(row["losses"]) == width
                and all(math.isfinite(x) and x >= 0 for x in row["losses"]),
                "Invalid loss",
            )
            expect(0 <= row["hits1"] <= row["hits5"] <= width, "Invalid top-k hits")
            expect(
                all(
                    valid_hash.fullmatch(row[k]) for k in ("top1_sha256", "top5_sha256")
                ),
                "Invalid output digest",
            )
            finals[name].append(row["last_top1"])
            accum = totals[name, row["source"]]
            accum[0] += sum(row["losses"])
            accum[1] += row["hits1"]
            accum[2] += row["hits5"]
            accum[3] += width
    expect(set(finals) == set(data["scoring"]), "Coverage mismatch")
    for name, record in data["scoring"].items():
        values = []
        for s in cfg["sources"]:
            loss, a, b, tokens = totals[name, s]
            item = record["sources"][s]
            expect(
                tokens == n * width == item["tokens"]
                and close(loss / tokens, item["loss"]),
                "Per-source loss mismatch",
            )
            expect(
                (a, b) == (item["hits1"], item["hits5"]), "Per-source accuracy mismatch"
            )
            expect(
                close(item["top1"], 100 * a / tokens)
                and close(item["top5"], 100 * b / tokens),
                "Per-source hit percentage differs",
            )
            values.append(item["loss"])
        for k, x in [
            ("loss", mean(values)),
            ("perplexity", math.exp(mean(values))),
            ("bits_per_token", mean(values) / math.log(2)),
        ]:
            expect(close(x, record["aggregate"][k]), "Incorrect pooled metric")
        for k in ("top1", "top5"):
            expect(
                close(
                    record["aggregate"][k],
                    mean(x[k] for x in record["sources"].values()),
                ),
                "Incorrect aggregate accuracy",
            )
        expect(
            close(record["original_four_loss"], mean(values[:4]))
            and close(record["worst_loss"], max(values)),
            "Wrong four-source or worst loss",
        )
    return finals


def output_hashes(site, data):
    cfg = data["metadata"]["settings"]
    outputs = grouped(site / "outcomes.jsonl")
    hashes = {}
    for name, records in outputs.items():
        key = name.replace("-generate-", "-")
        gen = data["generation"][key]
        expect(len(records) == gen["calls"] == 576, "Wrong generation count")
        expect(
            all(
                set(row) == {"index", "source", "matched_positions", "sha256"}
                and row["index"] == i
                and row["source"] == cfg["sources"][i // 48]
                and re.fullmatch("[a-f0-9]{64}", row["sha256"])
                for i, row in enumerate(records)
            ),
            "Invalid generation fields or digests",
        )
        expect(
            sum(r["matched_positions"] for r in records) == gen["matched_positions"],
            "Generation totals differ",
        )
        expect(
            gen["input_tokens"] == len(records) * cfg["prompt_tokens"]
            and gen["output_tokens"] == len(records) * cfg["generated_tokens"]
            and all(
                0 <= r["matched_positions"] <= cfg["generated_tokens"] for r in records
            ),
            "Unexpected token count",
        )
        for source in cfg["sources"]:
            rows = [r for r in records if r["source"] == source]
            counts = gen["sources"][source]
            expect(
                len(rows) == counts["calls"]
                and sum(r["matched_positions"] for r in rows)
                == counts["matched_positions"]
                and sum(r["matched_positions"] == cfg["generated_tokens"] for r in rows)
                == counts["exact_sequences"],
                "Per-source sequence count differs",
            )
        expect(
            sum(v["exact_sequences"] for v in gen["sources"].values())
            == gen["exact_sequences"],
            "Exact sequence count differs",
        )
        hashes[key] = [r["sha256"] for r in records]
    expect(set(hashes) == set(data["scoring"]), "Missing generated sequences")
    return hashes


def audit_efficiency(row, before, after):
    """A new correct item does not erase a lost correct item in the host check."""
    items = list(zip(before, after, strict=True))
    gained = sum(not x and y for x, y in items)
    lost = sum(x and not y for x, y in items)
    expect(
        gained == row["gained"] and lost == row["lost"], "Last-position changes differ"
    )
    expect(row["extra_turns"] == 0, "Each study window takes one scoring pass")
    flags = row["flags"]
    expect(
        row["passed"] is (lost == 0)
        and len(flags) == int(lost > 0)
        and all(
            flag["code"] == "accuracy_regression" and flag["lost_task_count"] == lost
            for flag in flags
        ),
        "Final-position coverage flag differs",
    )


def audit_pairs(site, data, finals, hashes, count):
    efficiency = read(site / "efficiency.json")["results"]
    expect(
        set(efficiency) == set(data["comparisons"]) and len(efficiency) == count,
        "Incomplete comparisons",
    )
    for k, pair in data["comparisons"].items():
        left, right = pair["before"], pair["after"]
        a, b = (data["scoring"][n]["aggregate"] for n in [left, right])
        expect(
            close(b["loss"] - a["loss"], pair["loss_delta"]), "Loss difference mismatch"
        )
        expect(
            b["hits1"] - a["hits1"] == pair["gained"] - pair["lost"],
            "Top-1 changes differ",
        )
        changed = sum(x != y for x, y in zip(hashes[left], hashes[right], strict=True))
        expect(changed == pair["generated_changed_rows"], "Sequence comparison differs")
        audit_efficiency(efficiency[k], finals[left], finals[right])


def audit_comparisons(site, data, finals):
    cfg = data["metadata"]["settings"]
    audit_pairs(site, data, finals, output_hashes(site, data), 54 + 52 + 32 * 9)
    for family in cfg["families"]:
        summary = data["summary"][family]
        choices = {}
        for seed in cfg["selection_seeds"]:
            choices[str(seed)] = mean(
                r["aggregate"]["loss"]
                for key, r in data["validation"].items()
                if key.startswith(f"{family}-{seed}-dsir-")
            )
            for arm in cfg["arms"]:
                prefix = f"{family}-{seed}-{arm}-"
                group = [
                    r for key, r in data["scoring"].items() if key.startswith(prefix)
                ]
                actual = summary["policies"][arm]["seeds"][str(seed)]
                expect(
                    len(group) == 4
                    and close(
                        actual["loss"], mean(r["aggregate"]["loss"] for r in group)
                    ),
                    "Seed mean differs",
                )
        choice = data["selection"]["selected"][family]
        expect(
            choice["seed"]
            == min(cfg["selection_seeds"], key=lambda s: (choices[str(s)], s)),
            "Incorrect validation-only selection",
        )
        expect(
            all(close(choice["candidate_loss"][s], x) for s, x in choices.items()),
            "Candidate validation loss differs",
        )
        for key, stat in summary["contrasts"].items():
            after, before = key.split("_vs_")
            a, b = [summary["policies"][name] for name in (after, before)]
            expect(
                close(a["loss"] - b["loss"], stat["loss"])
                and close(mean(stat["seeds"].values()), stat["loss"]),
                "Reported contrast differs",
            )


def audit_timing(site, data, *, workers=None, updates=9216):
    records = grouped(site / "observations.jsonl")
    count = 0
    for phase, condition in (
        ("validation", "validation"),
        ("scoring", "score"),
        ("generation", "generate"),
    ):
        for name, r in data.get(phase, {}).items():
            label, engine = name.rsplit("-", 1)
            obs = records[f"{label}-{condition}-{engine}"]
            count += 1
            expect(
                [x["batch"] for x in obs]
                == list(range(24 if phase == "validation" else 72)),
                "Missing batch times",
            )
            check_clock(r, [x["ms"] for x in obs])
            if phase == "generation":
                check_clock({"latency": r["first_token"]}, [x["first_ms"] for x in obs])
            expect(
                close(sum(x["cpu_ms"] for x in obs), r["timed_cpu_ms"]),
                "Timed CPU mismatch",
            )
            for source, row in r["sources"].items():
                events = [x for x in obs if x["source"] == source]
                check_clock(row, [x["ms"] for x in events])
                expect(
                    close(row["timed_cpu_ms"], sum(x["cpu_ms"] for x in events)),
                    "Source CPU mismatch",
                )
                if phase == "generation":
                    check_clock(
                        {"latency": row["first_token"]}, [x["first_ms"] for x in events]
                    )
                tokens = row["output_tokens" if phase == "generation" else "tokens"]
                expect(
                    close(
                        row["tokens_per_s"], tokens * 1000 / row["latency"]["total_ms"]
                    ),
                    "Source throughput mismatch",
                )
    expect(count == len(records), "Unrecognized observations")
    for phase, n in workers or [
        ("training", 48),
        ("validation", 96),
        ("scoring", 108),
        ("generation", 108),
    ]:
        group = data[phase]
        expect(
            len(group) == n and data["totals"][phase]["workers"] == n,
            "Worker count mismatch",
        )
        expect(
            all(
                v["peak_rss_mib"] > 0
                and v["wall_s"] > 0
                and v["cpu_s"] > 0
                and close(v["cpu_s"], v["system_s"] + v["user_s"])
                for v in group.values()
            ),
            "Invalid worker resource measurements",
        )
        expect(
            close(
                max(v["peak_rss_mib"] for v in group.values()),
                data["totals"][phase]["peak_rss_mib"],
            ),
            "Peak RSS differs",
        )
        for k in ("wall_s", "cpu_s"):
            expect(
                close(sum(v[k] for v in group.values()), data["totals"][phase][k]),
                "Phase total differs",
            )
    expect(
        data["total_updates"] == updates
        and close(
            sum(v["wall_s"] for v in data["totals"].values()), data["total_worker_s"]
        ),
        "Total elapsed worker time or update count differs",
    )


def audit_logits(site, data, *, calls=96):
    info, meta = data["logits"], data["metadata"]
    cfg = meta["settings"]
    expect(info == read(site / "logits.json"), "Numeric diagnostic differs")
    expect(
        info["study_source"] == meta["git_revision"]
        and info["split_sha256"] == meta["evaluation"]["validation"]["sha256"]
        and info["source"] == cfg["sources"][0]
        and info["row"] == 0
        and info["context"] == cfg["context"]
        and info["vocab_size"] == 40478
        and info["forward_calls"] == calls == 2 * len(info["files"])
        and info["wall_s"] > 0
        and re.fullmatch("[a-f0-9]{64}", info["source_sha256"]),
        "Invalid logit diagnostic scope",
    )
    expect(
        set(info["files"]) == set(data["training"]), "Missing diagnostic checkpoints"
    )
    keys = set()
    for label, files in info["files"].items():
        expect(
            set(files) == {"python", "rust", "weights"}
            and all(re.fullmatch("[a-f0-9]{64}", sha) for sha in files.values())
            and files["weights"] == data["training"][label]["weights_sha256"],
            "Unmatched logit files",
        )
        keys.add(label + "-runtimes")
        if label.endswith("-python"):
            keys.update(f"{label}-{engine}-trainers" for engine in ("python", "rust"))
    expect(
        set(info["pairs"]) == keys and keys <= set(data["comparisons"]),
        "Diagnostic pairs differ",
    )
    for pair in info["pairs"].values():
        expect(
            pair["count"] == cfg["context"] * info["vocab_size"]
            and 0 <= pair["top1_changed"] <= cfg["context"]
            and pair["top1_changed"] <= pair["nonidentical"] <= pair["count"]
            and math.isfinite(pair["max_abs"])
            and 0 <= pair["mean_abs"] <= pair["max_abs"]
            and (pair["nonidentical"] == 0) == (pair["max_abs"] == 0),
            "Invalid logit delta",
        )


def audit_raw(site, raw, meta, logits):
    from .dsir_report import export
    from .dsir_study import make_inputs

    expect(read(raw / "metadata.json") == meta, "Private metadata differs")
    expect(
        digest(raw / "metadata.json") == (raw / "metadata.sha256").read_text().strip(),
        "Private metadata hash differs",
    )
    selection = raw / "validation-summary.json"
    expect(
        selection.stat().st_mtime_ns
        < min(f.stat().st_mtime_ns for f in raw.glob("*-score-*.jsonl")),
        "Selection must precede every test observation",
    )
    with tempfile.TemporaryDirectory(dir=raw, prefix=".dsir-audit-") as tmp:
        root = Path(tmp)
        replay = make_inputs(root, meta["settings"])
        for name, value in replay.items():
            expect(value == meta[name], "Input replay failed for " + name)
        export(raw, root / "export", logits)
        for f in (root / "export").iterdir():
            expect(
                digest(f) == digest(site / f.name),
                "Reviewed export differs for " + f.name,
            )
    print("Rebuilt all twelve plans and the complete export from private artifacts")


def audit(site, raw=None, logits=Path("runs/dsir-001-logits")):
    data = read(site / "report.json")
    meta = data["metadata"]
    expected = {
        "report.json",
        "logits.json",
        "efficiency.json",
        "scores.jsonl.gz",
        "observations.jsonl",
        "outcomes.jsonl",
        "training.jsonl",
        "training.csv",
        "datasets.csv",
        "runs.csv",
    }
    expect({f.name for f in site.iterdir()} == expected, "Unexpected publication files")
    expect(
        set(data["files"]) == expected - {"report.json", "efficiency.json"},
        "Missing data checksums",
    )
    for name, sha in data["files"].items():
        expect(digest(site / name) == sha, "Changed public records " + name)
    for name, n in [("training.csv", 48), ("datasets.csv", 1296), ("runs.csv", 108)]:
        with (site / name).open() as file:
            expect(sum(1 for _ in csv.DictReader(file)) == n, "CSV row count mismatch")
    audit_inputs(meta)
    audit_training(site, data)
    audit_logits(site, data)
    finals = audit_scores(site, data)
    audit_comparisons(site, data, finals)
    audit_timing(site, data)
    if raw is not None:
        audit_raw(site, raw, meta, logits)
    print(
        "Verified 48 trainers, 96 validation workers, 108 scorers and 108 generators across 12 sources"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--site", type=Path, default=Path("docs/studies/dsir-001"))
    p.add_argument("--raw", type=Path)
    p.add_argument("--logits", type=Path, default=Path("runs/dsir-001-logits"))
    args = p.parse_args()
    audit(args.site, args.raw, args.logits)
