"""Verify schedules, selections, restarts, paired test observations and worker costs offline."""

import argparse
import csv
import json
import tempfile
from collections import defaultdict
from itertools import product
from pathlib import Path

from .audit_sources import check
from .calibration_audit import equal
from .dsir_audit import (
    audit_logits,
    audit_pairs,
    audit_scores,
    audit_timing,
    digest,
    output_hashes,
    read,
)
from .horizon_design import (
    ARMS,
    ENGINES,
    inspect,
    protocol,
    require,
    search_jobs,
    select_rates,
    select_seeds,
    summary,
)
from .horizon_tables import keys, phases, totals
from .moment_audit import previous_rows

SITE = Path("docs/studies/horizon-001")
BASE = Path("docs/studies/projection-001")


def validate_selection(data):
    cfg = data["metadata"]["settings"]
    choice = data["rate_choice"]
    names = {k for k, *_ in search_jobs(cfg)}
    require(set(choice["workers"]) == names, "Incomplete search")
    scores = {k: r["validation_loss"] for k, r in choice["workers"].items()}
    require(select_rates(cfg, scores) == choice["rates"], "Wrong learning rate choice")
    selected = data["selection"]
    training = data["training"]
    reused = {}
    for f, a in product(cfg["families"], ARMS):
        tag = choice["rates"][f + "-" + a]["key"]
        for s, t in product(cfg["selection_seeds"], ENGINES):
            key = f"{f}-{s}-{a}-{t}"
            row = training[key]
            require(
                (f, s, t, a, cfg["rates"][tag])
                == (
                    row["family"],
                    row["seed"],
                    row["trainer"],
                    row["arm"],
                    row["peak_lr"],
                ),
                "Mismatched selected trajectory",
            )
            if s == cfg["search_seed"]:
                src = f"{f}-{tag}-{a}-{t}"
                require(row == choice["workers"][src], "Search result was replaced")
                reused[key] = src
        if a == "free":
            model = data["metadata"]["models"][f]
            require(
                all(
                    model[k] == v
                    for k, v in data["metadata"]["rates"][f + "-" + tag].items()
                ),
                "Incorrect release configuration",
            )
    require(
        reused == selected["reused"] and len(reused) == 8,
        "Search results charged twice",
    )
    losses = {k: r["validation_loss"] for k, r in training.items()}
    require(
        set(selected["receipts"]) == set(losses)
        and losses == selected["validation_loss"]
        and all(selected[k] == v for k, v in select_seeds(cfg, losses).items()),
        "Test-independent checkpoint selection differs",
    )


def restart_errors(full, tail, start):
    suffix = [r for r in full if r["step"] > start]
    require(
        len(suffix) == len(tail) > 0
        and all(x["step"] == y["step"] for x, y in zip(suffix, tail, strict=True)),
        "Missing restart segment",
    )
    errors = {
        k: max(abs(x[k] - y[k]) for x, y in zip(suffix, tail, strict=True) if k in x)
        for k in ("train_loss", "val_loss")
    }
    errors["windows"] = max(
        abs(a - b)
        for x, y in zip(suffix, tail, strict=True)
        for a, b in zip(x["window_losses"], y["window_losses"], strict=True)
    )
    return errors


def valid_delta(row):
    return (
        row["values"] > 0
        and 0 <= row["values_changed"] <= row["values"]
        and (row["max_abs"] == 0 if row["values_changed"] == 0 else row["max_abs"] > 0)
    )


def audit_training(data, site):
    meta = data["metadata"]
    cfg = meta["settings"]
    groups = phases(data)
    traces = defaultdict(list)
    for line in (site / "training.jsonl").open():
        row = json.loads(line)
        traces[row.pop("stage"), row.pop("run")].append(row)
    expected = set()
    jobs = {name: (f, arm, tag, t) for name, f, arm, tag, t in search_jobs(cfg)}
    low = {k for k, (_, _, tag, _) in jobs.items() if tag == "low"}
    require(
        set(groups["preflight"]) == low
        and set(groups["restart"])
        == {k + "-to-" + t for k, t in product(low, ENGINES)},
        "Mismatched restart controls",
    )
    for stage in ("preflight", "search", "restart", "confirmation"):
        for name, r in groups[stage].items():
            expected.add((stage, name))
            f, s, t, a = r["family"], r["seed"], r["trainer"], r["arm"]
            tag = next(k for k, v in cfg["rates"].items() if v == r["peak_lr"])
            if stage == "confirmation":
                require(
                    name == f"{f}-{s}-{a}-{t}" and s != cfg["search_seed"],
                    "Mismatched confirmation",
                )
            else:
                key, _, dst = name.partition("-to-")
                require(
                    s == cfg["search_seed"]
                    and (f, a, tag) == jobs[key][:3]
                    and (dst or jobs[key][3]) == t,
                    "Mismatched probe identity",
                )
            mode = {"restart": "restart", "preflight": "preflight"}.get(stage, "full")
            plan = meta["plans"][str(s)]
            model = meta["models"][f]
            require(
                r["plan_sha256"] == plan["sha256"]
                and r["config_sha256"] == meta["rates"][f + "-" + tag]["config_sha256"]
                and r["parent_sha256"] == model["parent_sha256"]
                and r["weight_bytes"] == model["weight_bytes"]
                and r["mode"] == mode,
                "Mismatched inputs",
            )
            checks = inspect(
                cfg, model, plan, a, r["peak_lr"], traces[stage, name], mode
            )
            require(
                all(equal(v, r[k]) for k, v in checks.items()),
                "Timing or training curve changed",
            )
    require(set(traces) == expected, "Unknown training observations")
    for f, a in product(cfg["families"], ARMS):
        key = f"{f}-low-{a}"
        x, y = [groups["preflight"][key + "-" + t] for t in ENGINES]
        diff = data["preflight"]["parity"][key]
        require(
            valid_delta(diff)
            and diff["loss_gap"] == abs(x["first_loss"] - y["first_loss"])
            and max(diff["loss_gap"], diff["max_abs"]) <= 1e-6,
            "Invalid first update",
        )
    for key, pre in groups["preflight"].items():
        require(
            pre["first_loss"] == groups["search"][key]["first_loss"],
            "Search did not start at control loss",
        )
    for name, item in data["restarts"].items():
        key = name.split("-to-")[0]
        full = groups["search"][key]
        tensors = item["tensors"]
        require(
            key == item["reference"]
            and full["snapshots"]["restart"]["sha256"]
            == item["worker"]["restart_sha256"]
            and set(tensors) == {"weights", "next", "last"}
            and all(valid_delta(v) for v in tensors.values()),
            "Missing restart state",
        )
        errors = restart_errors(
            traces["search", key], traces["restart", name], cfg["restart_step"]
        )
        exact = max(errors.values()) == 0 and all(
            v["values_changed"] == 0 for v in tensors.values()
        )
        require(
            errors == item["errors"] and exact == item["exact"],
            "Restart evidence changed",
        )
    for f, s, a in product(cfg["families"], cfg["selection_seeds"], ARMS):
        key = f"{f}-{s}-{a}"
        curves = []
        for t in ENGINES:
            k = key + "-" + t
            alias = data["selection"]["reused"].get(k)
            curves.append(
                traces["search", alias] if alias else traces["confirmation", k]
            )
        pair = data["training_pairs"][key]
        require(valid_delta(pair["final"]), "Invalid weight comparison")
        for label, field in [
            ("max_update_loss_abs", "train_loss"),
            ("max_validation_loss_abs", "val_loss"),
        ]:
            require(
                pair[label]
                == max(
                    abs(x[field] - y[field])
                    for x, y in zip(*curves, strict=True)
                    if field in x
                ),
                "Update differences changed",
            )
    require(len(data["training_pairs"]) == 12, "Unexpected training pairs")


def audit(
    site,
    raw=None,
    base=Path("runs/projection-001"),
    logits=Path("runs/horizon-001-logits"),
    tool=None,
):
    data = read(site / "report.json")
    meta = data["metadata"]
    cfg = meta["settings"]
    counts = {
        "training.csv": 24,
        "runs.csv": 48,
        "datasets.csv": 576,
        "all-workers.csv": 56,
        "source-training.csv": 288,
        "cost.csv": 6,
        "rates.csv": 16,
        "restarts.csv": 16,
        "time-to-target.csv": 24,
        "validation-change.csv": 72,
        "contrasts.csv": 168,
    }
    expected = set(counts) | {
        "scores.jsonl.gz",
        "training.jsonl",
        "observations.jsonl",
        "outcomes.jsonl",
        "logits.json",
        "efficiency.json",
    }
    require(
        set(data["files"]) == expected
        and {f.name for f in site.iterdir()} == expected | {"report.json"},
        "Unexpected public files",
    )
    for name, sha in data["files"].items():
        p = site / name
        require(not p.is_symlink() and digest(p) == sha, "Modified file " + name)
        if name in counts:
            with p.open() as fh:
                require(
                    sum(1 for _ in csv.DictReader(fh)) == counts[name],
                    "Incorrect CSV length",
                )
    require(
        not check(meta["git_revision"], meta["sources"])
        and cfg == read(Path("configs/horizon-001.json")),
        "Unverified pinned sources",
    )
    require(
        digest(BASE / "report.json") == meta["prior_report_sha256"],
        "Prior report changed",
    )
    old = read(BASE / "report.json")
    previous = old["metadata"]
    protocol(cfg, previous["settings"])
    for k in (
        "plans",
        "evaluation",
        "prompts_sha256",
        "datasets",
        "tokenizer",
        "screen",
        "processor",
        "machine",
        "torch",
    ):
        require(meta[k] == previous[k], "Prior inputs differ at " + k)
    for f, m in previous["models"].items():
        for tag, lr in cfg["rates"].items():
            c = dict(m["config"], peak_lr=lr, warmup=cfg["warmup"])
            require(
                c == meta["rates"][f + "-" + tag]["config"],
                "Unexpected configuration change",
            )
        require(
            all(
                meta["models"][f][k] == v
                for k, v in m.items()
                if k not in ("config", "config_sha256")
            ),
            "Model parent differs",
        )
    validate_selection(data)
    audit_training(data, site)
    phases_by_name = phases(data)
    require(
        all(equal(v, data[k]) for k, v in totals(data).items())
        and data["selected_updates"] == 1152,
        "Invalid cost accounting",
    )
    audit_timing(
        site,
        {**data, **phases_by_name},
        workers=[
            ("preflight", 8),
            ("search", 16),
            ("restart", 16),
            ("confirmation", 16),
            ("scoring", 48),
            ("generation", 48),
        ],
        updates=1928,
    )
    fresh = {k + "-" + e for k, e in product(data["training"], ENGINES)}
    require(
        set(data["scoring"]) == set(data["generation"]) == fresh,
        "Mismatched test workers",
    )
    for field, pin in [
        ("scoring", meta["evaluation"]["test"]["sha256"]),
        ("generation", meta["prompts_sha256"]),
    ]:
        for name, r in data[field].items():
            require(
                r["input_sha256"] == pin
                and r["weights_sha256"]
                == data["training"][name.rsplit("-", 1)[0]]["weights_sha256"],
                "Changed model or evaluation inputs",
            )
    finals = audit_scores(site, data)
    hashes = output_hashes(site, data)
    history = sorted(old["scoring"])
    require(
        data["history"]
        == dict(study="projection-001", counted_in_totals=False, keys=history),
        "Prior comparator differs",
    )
    previous_hits, previous_hashes = previous_rows(old, history, BASE)
    require(
        keys(cfg)
        == {
            k: (v["kind"], v["before"], v["after"])
            for k, v in data["comparisons"].items()
        },
        "Wrong paired contrasts",
    )
    audit_pairs(
        site,
        {**data, "scoring": data["scoring"] | old["scoring"]},
        finals | previous_hits,
        hashes | previous_hashes,
        168,
    )
    require(
        all(
            r["extra_turns"] == 0
            for r in read(site / "efficiency.json")["results"].values()
        ),
        "Extra evaluation calls",
    )
    audit_logits(site, data, calls=48)
    require(
        equal(data["summary"], summary(cfg, data["training"], data["scoring"])),
        "Wrong confirmatory estimates",
    )
    if raw:
        from .horizon_report import export

        require(
            tool and digest(tool) == read(site / "efficiency.json")["source_sha256"],
            "Wrong efficiency evaluator",
        )
        with tempfile.TemporaryDirectory(dir=raw) as tmp:
            folder = Path(tmp) / "review"
            export(raw, base, logits, folder, tool)
            for p in site.iterdir():
                require(
                    digest(p) == digest(folder / p.name),
                    "Different private replay for " + p.name,
                )
        print("All private observations reproduced")
    print(
        "Verified 1,928 unique steps, 16 restarts, 48 scorers, 48 generators and 168 paired comparisons"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--site", type=Path, default=SITE)
    p.add_argument("--raw", type=Path)
    p.add_argument("--base", type=Path, default=Path("runs/projection-001"))
    p.add_argument("--logits", type=Path, default=Path("runs/horizon-001-logits"))
    p.add_argument("--tool", type=Path)
    audit(**vars(p.parse_args()))
