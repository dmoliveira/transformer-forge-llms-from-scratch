"""Public tables for the equal-input adapter experiment. No training dependencies."""

from statistics import mean

from .adapter_design import ENGINES, bank_metrics, expected_parameters, require
from .adapter_stats import clock, jobs, labels


def training_metrics(cfg, model, arm, rows):
    active = expected_parameters(model, arm)
    steps = [r for r in rows if "train_loss" in r]
    valid = [r for r in rows if "val_loss" in r]
    require(
        len(rows) == len(steps) + len(valid)
        and [s["step"] for s in steps] == list(range(1, 1 + cfg["steps"]))
        and [v["step"] for v in valid]
        == list(range(0, cfg["steps"] + 1, cfg["eval_every"])),
        "Incomplete training or validation",
    )
    require(
        all(
            r["state_bytes"] == active * 8 and 0 <= r["train_loss"] < 100 for r in steps
        ),
        "Invalid update loss or Adam count",
    )
    vlabels = labels(cfg["validation_rows"])
    curve = []
    for v in valid:
        m = bank_metrics(v["margins"], vlabels)
        require(
            abs(v["val_loss"] - m["loss"]) < 2e-6
            and all(m[k] == v[k] for k in ("correct", "groups", "pairs")),
            "Validation metrics differ",
        )
        curve.append(dict(step=v["step"], **m))
    examples = len(steps) * cfg["task_batch"]
    tokens = examples * cfg["question_tokens"]
    return {
        **clock(steps, tokens),
        "steps": len(steps),
        "examples": examples,
        "input_tokens": tokens,
        "avg_train_loss": mean(r["train_loss"] for r in steps),
        "last100_train_loss": mean(r["train_loss"] for r in steps[-100:]),
        "state_bytes": 8 * active,
        "validation_curve": curve,
        "validation": clock(
            valid, cfg["question_tokens"] * cfg["validation_rows"] * len(valid)
        ),
    }


def history(cfg, lookup, scoring, old):
    records = {}
    for f, s, a, t in jobs(cfg):
        for e in ENGINES:
            key = f"{f}-{s}-{a}-{t}-{e}"
            x = scoring[lookup[key]]
            before = scoring[f"{f}-parent-{e}"]
            refs = {
                "parent": before,
                **{
                    basis: old[f"{f}-{s}-{basis}-{t}-{e}"]
                    for basis in ("dense", "projected")
                },
            }
            records[key] = {
                base: {
                    "loss": record["aggregate"]["loss"],
                    "loss_delta": x["aggregate"]["loss"] - record["aggregate"]["loss"],
                    "top1_delta_pp": x["aggregate"]["top1"]
                    - record["aggregate"]["top1"],
                    "top5_delta_pp": x["aggregate"]["top5"]
                    - record["aggregate"]["top5"],
                    "sources": {
                        source: x["sources"][source]["loss"]
                        - record["sources"][source]["loss"]
                        for source in cfg["sources"]
                    },
                }
                for base, record in refs.items()
            }
    return records


def clocks(phase, key, cost, result):
    return {
        "phase": phase,
        "run": key,
        **{k: cost[k] for k in ("wall_s", "cpu_s", "peak_rss_mib", "rss_samples")},
        "timed_cpu_ms": result["timed_cpu_ms"],
        "tokens_per_s": result["tokens_per_s"],
        **result["latency"],
    }


def tables(data):
    result = {}
    workers = []
    for phase in ("training", "classification", "scoring", "generation"):
        for name, record in data[phase].items():
            workers.append(clocks(phase, name, record, record))
            if phase == "training":
                workers.append(
                    clocks(
                        "validation (inside training)",
                        name,
                        record,
                        record["validation"],
                    )
                )
    result["timing.csv"] = workers
    result["training.csv"] = [
        {
            "run": name,
            **{
                k: r[k]
                for k in (
                    "active",
                    "steps",
                    "examples",
                    "input_tokens",
                    "first_loss",
                    "avg_train_loss",
                    "last100_train_loss",
                    "final_loss",
                    "validation_loss",
                    "state_bytes",
                    "patch_bytes",
                    "patch_payload_bytes",
                    "weight_bytes",
                    "peak_rss_mib",
                    "wall_s",
                    "cpu_s",
                    "merge_max",
                    "merge_mean",
                    "merge_top1",
                    "merge_yes_no",
                    "restored",
                )
            },
        }
        for name, r in data["training"].items()
    ]
    result["validation.csv"] = [
        {"run": name, **v}
        for name, r in data["training"].items()
        for v in r["validation_curve"]
    ]
    result["questions.csv"] = [
        {
            "run": name,
            "bank": bank,
            **{k: v for k, v in record.items() if not isinstance(v, dict)},
            **record["latency"],
        }
        for name, r in data["classification"].items()
        for bank, record in r["banks"].items()
    ]
    result["references.csv"] = [
        {"checkpoint_engine": name, "measured_as": entry, "reused": name != entry}
        for name, entry in data["aliases"].items()
    ]
    result["retention.csv"] = [
        {
            "run": name,
            "dataset": source,
            **{
                k: r[k]
                for k in (
                    "windows",
                    "tokens",
                    "loss",
                    "perplexity",
                    "bits_per_token",
                    "top1",
                    "top5",
                    "tokens_per_s",
                )
            },
            **r["latency"],
        }
        for name, m in data["scoring"].items()
        for source, r in m["sources"].items()
    ]
    result["generation.csv"] = [
        {
            "run": name,
            "dataset": source,
            **{
                k: r[k]
                for k in (
                    "calls",
                    "input_tokens",
                    "output_tokens",
                    "matched_positions",
                    "exact_sequences",
                    "tokens_per_s",
                )
            },
            **r["latency"],
            **{f"first_{p}": r["first_token"][p] for p in ("p50", "p95", "p99")},
        }
        for name, m in data["generation"].items()
        for source, r in m["sources"].items()
    ]
    result["historical.csv"] = [
        {
            "run": name,
            "reference": basis,
            **{k: v for k, v in r.items() if k != "sources"},
            **{f"{s}_delta": v for s, v in r["sources"].items()},
        }
        for name, refs in data["retention"].items()
        for basis, r in refs.items()
    ]
    result["contrasts.csv"] = [
        {
            "kind": r["kind"],
            "before": r["before"],
            "after": r["after"],
            "bank": bank,
            "max_abs_margin": item["max_abs_margin"],
            **{
                f"{unit}_{metric}": value
                for unit in ("answers", "pairs", "groups")
                for metric, value in item[unit].items()
            },
        }
        for r in data["comparisons"].values()
        for bank, item in r["task"].items()
    ]
    result["group-intervals.csv"] = [
        {
            "family": family,
            "bank": bank,
            **{k: v for k, v in r.items() if k != "group_deltas"},
        }
        for family, x in data["summary"].items()
        for bank, r in x["lora_vs_dense"].items()
    ]
    return result
