"""Recompute the factored-state release using the standard library and public files."""

import argparse
import csv
import gzip
import json
import math
import re
import tempfile
from collections import defaultdict
from itertools import product
from pathlib import Path
from statistics import mean

from .audit_sources import check
from .calibration_audit import equal
from .dsir_audit import (
    audit_logits,
    audit_pairs,
    audit_scores,
    audit_timing,
    check_clock,
    close,
    digest,
    grouped,
    output_hashes,
    read,
)
from .moment_design import (
    ENGINES,
    arms,
    budget,
    contrasts,
    history_keys,
    history_record,
    original_name,
    pair_key,
    require,
    select_seeds,
    summarize,
)
from .projection_design import check_probe, config_check, diagnose, validation_pairs

SITE = Path("docs/studies/moment-001")
ORIGINAL = Path("docs/studies/dsir-001")


def protocol(meta, prior):
    cfg = meta["settings"]
    require(cfg["study"] in ("moment-001", "projection-001"), "Unknown study")
    recipe = f"configs/{cfg['study']}.json"
    require(
        cfg == read(Path(recipe)),
        "Wrong recipe",
    )
    require(
        re.fullmatch("[a-f0-9]{40}", meta["git_revision"])
        and not check(meta["git_revision"], meta["sources"]),
        "Source hashes differ",
    )
    require(
        recipe in meta["sources"] and meta["sources"][recipe] == digest(Path(recipe)),
        "Config not pinned",
    )
    for k in ("evaluation", "prompts_sha256", "datasets", "screen", "tokenizer"):
        require(meta[k] == prior[k], "Historical inputs changed")
    require(
        cfg["sources"] == prior["settings"]["sources"]
        and cfg["families"] == prior["settings"]["families"]
        and cfg["arms"] == list(arms(cfg)),
        "Wrong source order or network",
    )
    for family in cfg["families"]:
        require(
            {k: v for k, v in prior["models"][family].items() if k != "previous"}
            == meta["models"][family],
            "Changed parent",
        )
    for s in cfg["selection_seeds"]:
        plan = meta["plans"][str(s)]
        positions = plan["kept_positions"]
        order = plan["source_order"]
        require(
            plan["full_plan_sha256"] == prior["plans"][f"{s}-uniform"]["sha256"],
            "Wrong source plan",
        )
        require(
            len(order) == len(positions) == cfg["steps"] * cfg["batch"] == 384
            and positions == sorted(set(positions))
            and 0 <= min(positions) <= max(positions) < 1536,
            "Invalid kept windows",
        )
        require(
            all(order.count(i) == 32 for i in range(12))
            and plan["supervised_targets"] == 12288,
            "Invalid source balance",
        )


def validate_trace(cfg, model, plan, arm, info, trace):
    steps = [r for r in trace if "train_loss" in r]
    valid = [r for r in trace if "val_loss" in r]
    require(
        len(trace) == 52
        and [r["step"] for r in steps] == list(range(1, 49))
        and [r["step"] for r in valid] == [0, 16, 32, 48],
        "Invalid update sequence",
    )
    require(
        info["plan_sha256"] == plan["sha256"]
        and info["config_sha256"] == model["config_sha256"]
        and info["steps"] == 48
        and info["supervised_targets"] == 12288
        and info["weight_bytes"] == model["weight_bytes"],
        "Training inputs differ",
    )
    for row in trace:
        is_train = "train_loss" in row
        values = row["window_losses"]
        require(
            len(values) == (8 if is_train else 192)
            and all(math.isfinite(x) and x >= 0 for x in values)
            and math.isclose(
                mean(values),
                row["train_loss" if is_train else "val_loss"],
                abs_tol=1e-5,
            ),
            "Window loss differs",
        )
    expected = budget(model, arm, cfg["optimizer"]["tile_rows"])
    require(
        all(info[k] == v for k, v in expected.items()),
        "Wrong expected state calculation",
    )
    if cfg["study"] == "projection-001":
        require(
            equal(
                diagnose(arm, steps, valid, expected), info["projection_diagnostics"]
            ),
            "Projection metrics differ",
        )
    lr = model["config"]["peak_lr"]
    warmup = model["config"]["warmup"]
    for row in steps:
        i = row["step"]
        rate = (
            lr * i / warmup
            if i <= warmup
            else lr
            * (1 + math.cos(math.pi * (i - warmup - 1) / (cfg["steps"] - warmup)))
            / 2
        )
        require(
            close(row["lr"], rate)
            and row["state_bytes"] == expected["state_bytes"]
            and row["table_second_bytes"] == expected["table_second_bytes"]
            and 0 < row["optimizer_ms"] <= row["train_ms"],
            "Observed state or update schedule differs",
        )
    require(
        info["validation"]
        == [{k: v for k, v in r.items() if k != "window_losses"} for r in valid],
        "Validation curve differs",
    )
    check_clock(info, [r["train_ms"] for r in steps])
    for clock, field, rows in (
        ("validation_latency", "validation_ms", valid),
        ("optimizer_latency", "optimizer_ms", steps),
        ("optimizer_cpu", "optimizer_cpu_ms", steps),
        ("steady_optimizer_cpu", "optimizer_cpu_ms", steps[1:]),
    ):
        check_clock({"latency": info[clock]}, [r[field] for r in rows])
    require(
        close(info["targets_per_s"], 12288000 / info["latency"]["total_ms"])
        and close(info["first_optimizer_ms"], steps[0]["optimizer_ms"]),
        "Throughput or first update differs",
    )
    losses = [r["train_loss"] for r in steps]
    require(
        info["first_loss"] == losses[0]
        and info["final_loss"] == losses[-1]
        and close(info["mean_loss"], mean(losses))
        and close(info["last_25"], mean(losses[-25:])),
        "Training summary differs",
    )
    train = [v for r in steps for v in r["window_losses"]]
    for i, source in enumerate(cfg["sources"]):
        windows = [
            v for v, g in zip(train, plan["source_order"], strict=True) if g == i
        ]
        item = info["sources"][source]
        require(
            item["train_windows"] == len(windows) == 32
            and close(item["train_loss"], mean(windows))
            and equal(
                item["validation"],
                [mean(r["window_losses"][i * 16 : (i + 1) * 16]) for r in valid],
            ),
            "Dataset means differ",
        )
    return losses


def training(data, site):
    meta = data["metadata"]
    cfg = meta["settings"]
    traces = grouped(site / "training.jsonl")
    runs = data["training"]
    keys = {
        f"{f}-{s}-{a}-{t}"
        for f, s, a, t in product(
            cfg["families"], cfg["selection_seeds"], arms(cfg), ENGINES
        )
    }
    require(set(traces) == set(runs) == keys, "Training workers differ")
    pre = data["preflight"]
    require(
        len(pre["workers"]) == 8 and pre["seed"] == 73 and pre["wall_s"] > 0,
        "Missing preflight",
    )
    if cfg["study"] == "projection-001":
        for family, model in meta["models"].items():
            check_probe(
                pre["checks"][family]["probe"],
                budget(model, "projected", cfg["optimizer"]["tile_rows"]),
            )
    costs = {}
    curves = {}
    for name, info in runs.items():
        f, s, a, _ = name.split("-")
        plan = meta["plans"][s]
        curves[name] = validate_trace(
            cfg, meta["models"][f], plan, a, info, traces[name]
        )
        costs[name] = info["validation"][-1]["val_loss"]
        if s == "73":
            first = pre["workers"][name]
            require(
                first["state_bytes"] == info["state_bytes"]
                and first["train_loss"] == info["first_loss"]
                and pre["checks"][f]["vs_untiled"]["values_changed"] == 0
                and pre["checks"][f][a]["max_abs"] <= 1e-7,
                "First update differs",
            )
    selection = data["selection"]
    require(
        selection["validation_loss"] == costs
        and selection["selected"] == select_seeds(cfg, costs),
        "Wrong selection",
    )
    for f, s, a in product(cfg["families"], cfg["selection_seeds"], arms(cfg)):
        key = f"{f}-{s}-{a}"
        record = data["training_pairs"][key]
        left, right = (key + "-" + k for k in ENGINES)
        require(
            close(
                max(
                    abs(x - y) for x, y in zip(curves[left], curves[right], strict=True)
                ),
                record["max_update_loss_abs"],
            )
            and close(abs(costs[left] - costs[right]), record["final_validation_abs"]),
            "Trainer deltas differ",
        )
        for step in ("first", "final"):
            row = record[step]
            values = row["tensor_max_abs"]
            require(
                row["tensors"] == len(values)
                and row["tensors_changed"] == sum(x > 0 for x in values.values())
                and row["parameters"] == meta["models"][f]["parameters"]
                and 0 <= row["values_changed"] <= row["parameters"]
                and row["table_max_abs"] == values["tokens.weight"]
                and min(values.values()) >= 0
                and row["max_abs"] == max(values.values())
                and (row["max_abs"] == 0) == (row["values_changed"] == 0),
                "Weight parity summary differs",
            )


def previous_rows(original, keys, folder=ORIGINAL):
    names = {original_name(k): k for k in keys}
    selected = set(keys)
    finals = defaultdict(list)
    hashes = defaultdict(list)
    for file in ("scores.jsonl.gz", "outcomes.jsonl"):
        src = folder / file
        require(
            digest(src) == original["files"][file], "Historical measurement differs"
        )
        with gzip.open(src, "rt") if src.suffix == ".gz" else src.open() as stream:
            for line in stream:
                row = json.loads(line)
                is_score = file == "scores.jsonl.gz"
                name = row["run"].replace("-score-" if is_score else "-generate-", "-")
                if name not in names:
                    continue
                name = names[name]
                rows = finals[name] if is_score else hashes[name]
                require(row["index"] == len(rows), "Incorrect historical index")
                rows.append(row["last_top1" if is_score else "sha256"])
    require(
        set(finals) == set(hashes) == selected
        and all(len(finals[n]) == len(hashes[n]) == 576 for n in keys),
        "Missing historical matches",
    )
    return finals, hashes


def comparisons(data, site, original):
    meta = data["metadata"]
    cfg = meta["settings"]
    fresh = {f"{label}-{e}" for label, e in product(data["training"], ENGINES)}
    require(
        set(data["scoring"]) == set(data["generation"]) == fresh, "Unpaired workers"
    )
    for name in fresh:
        weight = data["training"][name.rsplit("-", 1)[0]]["weights_sha256"]
        for phase, sha in (
            ("scoring", meta["evaluation"]["test"]["sha256"]),
            ("generation", meta["prompts_sha256"]),
        ):
            row = data[phase][name]
            require(
                row["input_sha256"] == sha and row["weights_sha256"] == weight,
                "Unpaired input or weights",
            )
    finals = audit_scores(site, data)
    hashes = output_hashes(site, data)
    keys = history_keys(cfg)
    projected = cfg["study"] == "projection-001"
    require(data["history"] == history_record(cfg, keys), "Historical control mismatch")
    prior, prior_hashes = previous_rows(original, keys, SITE if projected else ORIGINAL)
    scores = data["scoring"] | {k: original["scoring"][original_name(k)] for k in keys}
    expected = {pair_key(kind, a, b): (kind, a, b) for kind, a, b in contrasts(cfg)}
    require(
        set(expected) == set(data["comparisons"])
        and len(expected) == (168 if projected else 120),
        "Missing matched contrasts",
    )
    charges = read(site / "efficiency.json")
    for key, row in data["comparisons"].items():
        require(
            (row["kind"], row["before"], row["after"]) == expected[key],
            "Unmatched comparison",
        )
        require(charges["results"][key]["extra_turns"] == 0, "Extra passes")
    audit_pairs(
        site,
        {**data, "scoring": scores},
        finals | prior,
        hashes | prior_hashes,
        len(expected),
    )
    require(
        equal(summarize(meta, data["training"], scores), data["summary"]),
        "Wrong pooled estimates",
    )
    audit_logits(site, data, calls=48)
    audit_timing(
        site,
        data,
        workers=[("training", 24), ("scoring", 48), ("generation", 48)],
        updates=1152,
    )
    require(
        close(sum(v["cpu_s"] for v in data["totals"].values()), data["total_cpu_s"]),
        "Incorrect processor time",
    )


def replay(site, data, raw, base, logits, tool, draws=None):
    from .moment_report import export
    from .moment_study import make_inputs, sealed

    require(
        tool and digest(tool) == read(site / "efficiency.json")["source_sha256"],
        "Wrong efficiency tool",
    )
    require(
        sealed(raw, "metadata") == data["metadata"]
        and digest(raw / "validation-summary.json") == data["selection_sha256"],
        "Private receipt differs",
    )
    if data["metadata"]["settings"]["study"] == "projection-001":
        from .projection_probe import replay as replay_probe

        replay_probe(raw, data["metadata"], data["preflight"])
    with tempfile.TemporaryDirectory(dir=raw) as tmp:
        output = Path(tmp)
        settings = data["metadata"]["settings"]
        if draws is None:
            draws = (
                Path("runs/dsir-001") if settings["study"] == "projection-001" else base
            )
        inputs = make_inputs(output, draws, settings)
        require(
            all(data["metadata"][k] == v for k, v in inputs.items()),
            "Private input replay differs",
        )
        export(raw, base, logits, output / "review", tool)
        for file in site.iterdir():
            require(
                digest(file) == digest(output / "review" / file.name),
                "Raw replay differs for " + file.name,
            )
    print("Rebuilt the three plans and all reviewed measurements")


def audit(
    site,
    raw=None,
    base=Path("runs/dsir-001"),
    logits=Path("runs/moment-001-logits"),
    tool=None,
    draws=None,
):
    data = read(site / "report.json")
    projected = data["metadata"]["settings"]["study"] == "projection-001"
    sizes = {
        "training.csv": 24,
        "runs.csv": 48,
        "datasets.csv": 576,
        "source-training.csv": 288,
        "contrasts.csv": 168 if projected else 120,
    }
    if projected:
        sizes.update(
            {
                "validation-change.csv": 192,
                "time-budget.csv": 240,
                "refresh.csv": 36,
                "phase-timing.csv": 216,
            }
        )
    files = set(sizes) | {
        "scores.jsonl.gz",
        "outcomes.jsonl",
        "training.jsonl",
        "observations.jsonl",
        "logits.json",
        "efficiency.json",
    }
    require(
        set(data["files"]) == files
        and {f.name for f in site.iterdir()} == files | {"report.json"},
        "Unexpected public files",
    )
    for name, sha in data["files"].items():
        path = site / name
        require(
            not path.is_symlink() and digest(path) == sha, "Changed public file " + name
        )
        if name in sizes:
            with path.open() as stream:
                require(
                    sum(1 for _ in csv.DictReader(stream)) == sizes[name],
                    "Incomplete CSV",
                )
    require(
        data["metadata"]["prior_report_sha256"] == digest(ORIGINAL / "report.json"),
        "Original report changed",
    )
    prior = read(ORIGINAL / "report.json")
    protocol(data["metadata"], prior["metadata"])
    if projected:
        meta = data["metadata"]
        config_check(meta["settings"])
        require(
            meta["moment_report_sha256"] == digest(SITE / "report.json"),
            "Changed optimizer history",
        )
        prior = read(SITE / "report.json")
        for k in (
            "evaluation",
            "prompts_sha256",
            "datasets",
            "screen",
            "tokenizer",
            "models",
            "plans",
            "processor",
            "machine",
            "torch",
        ):
            require(meta[k] == prior["metadata"][k], "Mismatched prior settings: " + k)
        require(
            equal(
                validation_pairs(data["training"], prior["training"]),
                data["validation_comparisons"],
            ),
            "Validation history differs",
        )
        require(
            re.fullmatch("[0-9a-f]{64}", meta["probe_binary"]), "Invalid diagnostic pin"
        )
    training(data, site)
    comparisons(data, site, prior)
    if raw:
        replay(site, data, raw, base, logits, tool, draws)
    print(
        f"Verified 24 trainers, 1,152 updates, 48 scorers, 48 generators and {len(data['comparisons'])} comparisons"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--site", type=Path, default=SITE)
    p.add_argument("--raw", type=Path)
    p.add_argument("--base", type=Path, default=Path("runs/dsir-001"))
    p.add_argument("--logits", type=Path, default=Path("runs/moment-001-logits"))
    p.add_argument("--tool", type=Path)
    p.add_argument("--draws", type=Path, help="Original DSIR plans for input replay")
    args = p.parse_args()
    audit(args.site, args.raw, args.base, args.logits, args.tool, args.draws)
