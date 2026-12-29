"""Verify public adapter margins, paired uncertainty, timing and provenance, without PyTorch."""

import argparse
import csv
import io
import json
import re
import tempfile
from itertools import product
from pathlib import Path

from .adapter_design import (
    ENGINES,
    check_recipe,
    choose,
    distinct,
    expected_parameters,
    require,
)
from .adapter_stats import (
    aliases,
    classify,
    compare_tasks,
    contrasts,
    cuts,
    jobs,
    labels,
    pair_key,
    phases,
    summary,
)
from .adapter_tables import history, tables, training_metrics
from .audit_sources import check as check_pins
from .dsir_audit import (
    audit_efficiency,
    audit_scores,
    audit_timing,
    close,
    digest,
    grouped,
    output_hashes,
    read,
)

SITE = Path("docs/studies/adapter-001")
OLD = Path("docs/studies/arithmetic-002")
LANG = Path("docs/studies/projection-001")


def same_fields(expected, actual):
    require(
        all(k in actual and v == actual[k] for k, v in expected.items()),
        "Measurement differs from its trace",
    )


def historic(meta):
    cfg = meta["settings"]
    before = read(OLD / "report.json")
    prior = read(LANG / "report.json")
    require(
        meta["arithmetic_sha256"] == digest(OLD / "report.json")
        and meta["prior_report_sha256"] == digest(LANG / "report.json"),
        "Broken links to prior experiments",
    )
    require(
        before["metadata"]["inputs"]["direct"] == meta["task"]
        and before["metadata"]["settings"]["seeds"] == cfg["selection_seeds"]
        and before["metadata"]["tokenizer_sha256"] == meta["tokenizer"]["sha256"],
        "Changed question banks or seed grid",
    )
    same_fields(
        {
            k: prior["metadata"][k]
            for k in ("evaluation", "tokenizer", "prompts_sha256", "datasets", "screen")
        },
        meta,
    )
    for family in cfg["families"]:
        expected = prior["metadata"]["models"][family]
        model = meta["models"][family]
        require(
            model["config"]
            == dict(
                expected["config"],
                peak_lr=cfg["peak_lr"],
                warmup=cfg["warmup"],
                batch_size=cfg["task_batch"],
                dropout=cfg["dropout"],
            ),
            "Unexpected network change",
        )
        same_fields(
            {
                k: expected[k]
                for k in ("parent", "parent_sha256", "parameters", "weight_bytes")
            },
            model,
        )
    margins = {}
    for seed, trainer in product(cfg["selection_seeds"], ENGINES):
        key = f"direct-{seed}-{trainer}"
        path = OLD / f"test-{key}.jsonl"
        require(
            digest(path) == before["phases"]["test-" + key]["log"],
            "Old answers changed",
        )
        trace = [json.loads(row) for row in path.read_text().splitlines()]
        margins[key] = [m for step in trace for m in step["margins"]]
        require(len(margins[key]) == cfg["test_rows"], "Missing historic decisions")
    return prior["scoring"], margins


def training(site, data):
    meta = data["metadata"]
    cfg = meta["settings"]
    log = grouped(site / "training.jsonl")
    selected = data["selection"]
    names = {f"{f}-{s}-{a}-{t}" for f, s, a, t in jobs(cfg)}
    require(
        set(log) == names == set(data["training"]) == set(selected["training"]),
        "Training grid incomplete",
    )
    require(
        set(meta["plans"]) == set(map(str, cfg["selection_seeds"])),
        "Missing shared batch plans",
    )
    pre = data["preflight"]
    first = cfg["selection_seeds"][0]
    require(
        set(pre["workers"]) == {k for k in names if k.split("-")[1] == str(first)},
        "Incomplete preflight",
    )
    require(
        set(pre["checks"]) == {k.rsplit("-", 1)[0] for k in pre["workers"]},
        "Missing first-update comparisons",
    )
    for x in pre["checks"].values():
        require(
            0 <= x["loss_gap"] <= 1e-6
            and all(0 <= x[k]["max_abs"] <= 1e-6 for k in ("weights", "first")),
            "Preflight failed",
        )
    for s, plan in meta["plans"].items():
        require(
            plan["sampled_rows"] == cfg["steps"] * cfg["task_batch"]
            and plan["factor_seed"] == int(s) + cfg["factor_seed"]
            and 0 < plan["distinct_rows"] <= cfg["training_rows"]
            and 0 < plan["distinct_groups"] <= cfg["training_rows"] // 8,
            "Wrong order plan",
        )
    losses = {}
    curves = {}
    step_fields = {"step", "ms", "cpu_ms", "train_loss", "lr", "state_bytes"}
    val_fields = {
        "step",
        "ms",
        "cpu_ms",
        "margins",
        "val_loss",
        "correct",
        "groups",
        "pairs",
    }
    for key in names:
        f, s, arm, _ = key.split("-")
        model = meta["models"][f]
        r = data["training"][key]
        trace = log[key]
        require(
            all(set(x) in (step_fields, val_fields) for x in trace),
            "Unexpected training fields",
        )
        active = expected_parameters(model, arm)
        require(
            r["active"] == active
            and r["state_bytes"] == active * 8
            and r["patch_payload_bytes"] == active * 4
            and r["patch_bytes"] > r["patch_payload_bytes"]
            and r["weight_bytes"] >= model["parameters"] * 4,
            "Wrong patch or parameter byte count",
        )
        require(
            r["arm"] == arm
            and r["plan_sha256"] == meta["plans"][s]["sha256"]
            and r["parent_sha256"] == model["parent_sha256"],
            "Training inputs differ",
        )
        require(
            r["restored"] is True
            and r["initial_max"] == 0
            and r["initial_values"]
            == r["merge_values"]
            == cfg["task_batch"] * model["config"]["vocab_size"]
            and 0 <= r["merge_mean"] <= r["merge_max"] < 1e-4
            and r["merge_yes_no"] == 0
            and 0 <= r["merge_top1"] <= cfg["task_batch"],
            "Incorrect merge",
        )
        unfrozen = active if arm == "body" else expected_parameters(model, "dense")
        key_count = 0 if arm == "body" else unfrozen // 2
        require(
            r["verified_elements"] == model["parameters"] - unfrozen
            and r["verified_keys"] == key_count,
            "Frozen coverage differs",
        )
        if key in pre["workers"]:
            same_fields(
                {
                    field: pre["workers"][key][field]
                    for field in ("first_loss", "first_sha256")
                },
                r,
            )
        same_fields(training_metrics(cfg, model, arm, trace), r)
        curves[key] = [s["train_loss"] for s in trace if "train_loss" in s]
        require(
            r["first_loss"] == curves[key][0]
            and r["final_loss"] == curves[key][-1]
            and trace[-1]["val_loss"] == r["validation_loss"],
            "Wrong endpoint",
        )
        losses[key] = r["validation_loss"]
    require(
        losses == selected["losses"] and selected["selected"] == choose(cfg, losses),
        "Selection uses more than validation",
    )
    require(
        selected["representatives"]
        == distinct(
            meta, {k: r["weights_sha256"] for k, r in data["training"].items()}
        ),
        "Only identical bytes can share evaluations",
    )
    pairs = data["training_pairs"]
    require(
        set(pairs) == {key.rsplit("-", 1)[0] for key in names},
        "Wrong trainer pair grid",
    )
    for k, pair in pairs.items():
        a, b = [k + "-" + t for t in ENGINES]
        require(
            pair["max_train_loss_abs"]
            == max(abs(x - y) for x, y in zip(curves[a], curves[b], strict=True))
            and pair["final_validation_abs"] == abs(losses[a] - losses[b]),
            "Trainer loss differences changed",
        )
        for field in ("weights", "patch", "first", "merged", "branch"):
            x, y = [data["training"][name][field + "_sha256"] for name in (a, b)]
            diff = pair[field]
            require(
                0 <= diff["values_changed"] <= diff["values"]
                and ((diff["max_abs"] == 0) == (diff["values_changed"] == 0))
                and (x != y or diff["values_changed"] == 0),
                "Trainer identity check failed",
            )


def decisions(site, data, margins):
    meta = data["metadata"]
    cfg = meta["settings"]
    lookup = aliases(data["selection"])
    keys = set(lookup.values())
    require(
        lookup == data["aliases"]
        and all(
            set(data[k]) == keys for k in ("classification", "scoring", "generation")
        ),
        "Repeated runtime or missing measurement",
    )
    records = grouped(site / "questions.jsonl")
    require(set(records) == keys, "Missing task trace")
    for k in keys:
        require(
            all(
                set(r) == {"task", "ms", "cpu_ms", "margins", "index", "loss"}
                for r in records[k]
            ),
            "Unexpected question fields",
        )
        result, margins[k] = classify(cfg, records[k])
        same_fields(result, data["classification"][k])
        label = k.rsplit("-", 1)[0]
        sha = (
            meta["models"][label.split("-")[0]]["parent_sha256"]
            if label.endswith("-parent")
            else data["training"][label]["weights_sha256"]
        )
        for phase, pin in (
            ("classification", meta["task"]["test"]["sha256"]),
            ("scoring", meta["evaluation"]["test"]["sha256"]),
            ("generation", meta["prompts_sha256"]),
        ):
            r = data[phase][k]
            require(
                r["weights_sha256"] == sha and r["input_sha256"] == pin,
                "Changed held-out input or checkpoint",
            )
    return lookup


def comparisons(site, data, lookup, margins, outputs):
    cfg = data["metadata"]["settings"]
    evidence = read(site / "efficiency.json")
    require(
        re.fullmatch("[a-f0-9]{64}", evidence["source_sha256"]),
        "Unknown comparison tool",
    )
    truth = labels(cfg["test_rows"])
    correct = {
        k: [(x >= 0) == y for x, y in zip(m, truth, strict=True)]
        for k, m in margins.items()
    }
    grid = {pair_key(*x): x for x in contrasts(cfg)}
    require(
        set(grid) == set(data["comparisons"]) == set(evidence["results"]),
        "Missing matched conditions",
    )
    for key, (kind, left, right) in grid.items():
        x, y = lookup.get(left, left), lookup[right]
        r = data["comparisons"][key]
        same_fields(
            {
                "kind": kind,
                "before": left,
                "after": right,
                "same_evaluation": x == y,
                "task": compare_tasks(cfg, margins[x], margins[y]),
            },
            r,
        )
        for bank, s in cuts(cfg).items():
            audit_efficiency(
                evidence["results"][key][bank], correct[x][s], correct[y][s]
            )
        lang = r["language"]
        if kind == "arithmetic-002":
            require(lang is None, "Wrong context for historical arithmetic")
            continue
        a, b = [data["scoring"][model]["aggregate"] for model in (x, y)]
        require(
            close(lang["loss_delta"], b["loss"] - a["loss"])
            and a["tokens"] == b["tokens"] == lang["targets"]
            and lang["gained"] - lang["lost"] == b["hits1"] - a["hits1"]
            and lang["generated_changed_rows"]
            == sum(u != v for u, v in zip(outputs[x], outputs[y], strict=True)),
            "Language contrast differs",
        )


def audit(site, raw=None, tool=None):
    data = read(site / "report.json")
    cfg = data["metadata"]["settings"]
    require(
        not check_pins(data["metadata"]["git_revision"], data["metadata"]["sources"]),
        "Pinned adapter sources differ",
    )
    check_recipe(cfg)
    require(cfg == read(Path("configs/adapter-001.json")), "Protocol does not match")
    names = set(data["files"])
    require(
        sorted(p.name for p in site.iterdir()) == sorted(names | {"report.json"})
        and all(
            (site / name).is_file()
            and not (site / name).is_symlink()
            and digest(site / name) == pin
            for name, pin in data["files"].items()
        ),
        "Evidence files changed",
    )
    old, margins = historic(data["metadata"])
    training(site, data)
    lookup = decisions(site, data, margins)
    require(
        data["summary"] == summary(cfg, lookup, margins, data["scoring"]),
        "Incorrect group intervals or aggregate",
    )
    require(
        data["retention"] == history(cfg, lookup, data["scoring"], old),
        "Wrong retention comparison",
    )
    audit_scores(site, data)
    outputs = output_hashes(site, data)
    comparisons(site, data, lookup, margins, outputs)
    totals = phases(data)
    require(
        totals == data["totals"]
        and data["total_cpu_s"] == sum(r["cpu_s"] for r in totals.values()),
        "Overcounted reused evals",
    )
    audit_timing(
        site,
        data,
        workers=[(k, v["workers"]) for k, v in totals.items()],
        updates=36 * cfg["steps"],
    )
    csvs = tables(data)
    require(
        names
        == set(csvs)
        | {
            "scores.jsonl.gz",
            "training.jsonl",
            "outcomes.jsonl",
            "observations.jsonl",
            "questions.jsonl",
            "efficiency.json",
        },
        "Unexpected artifacts",
    )
    for name, rows in csvs.items():
        stream = io.StringIO()
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
        require(
            stream.getvalue().encode() == (site / name).read_bytes(),
            "CSV differs " + name,
        )
    if raw:
        from .adapter_report import export

        require(
            tool and digest(tool) == read(site / "efficiency.json")["source_sha256"],
            "Wrong comparison implementation",
        )
        with tempfile.TemporaryDirectory() as tmp:
            fresh = Path(tmp) / "review"
            export(raw, fresh, tool)
            require(
                read(fresh / "report.json") == data, "Reconstructed evidence changed"
            )
    print(
        "Checked",
        data["total_updates"],
        "updates,",
        len(data["classification"]),
        "measured evaluations per phase,",
        len(data["comparisons"]),
        "paired contrasts and both group intervals",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--site", type=Path, default=SITE)
    parser.add_argument("--raw", type=Path)
    parser.add_argument("--tool", type=Path)
    args = parser.parse_args()
    audit(args.site, args.raw, args.tool)
