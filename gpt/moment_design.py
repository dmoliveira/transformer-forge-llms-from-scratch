"""Shared matched optimizer protocols and dependency-free verification helpers."""

import math
from itertools import product
from statistics import mean

from .projection_design import projected_bytes

ENGINES = ("python", "rust")
ARMS = ("dense", "factored")


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def arms(cfg):
    return ("dense", "projected") if cfg.get("study") == "projection-001" else ARMS


def historical_arms(cfg):
    return (
        ("prior_dense", "prior_factored")
        if cfg.get("study") == "projection-001"
        else ("uniform",)
    )


def original_name(label):
    return label.replace("-prior_dense-", "-dense-").replace(
        "-prior_factored-", "-factored-"
    )


def history_record(cfg, keys):
    projected = cfg.get("study") == "projection-001"
    return {
        "study": "moment-001" if projected else "dsir-001",
        "keys": list(keys),
        "steps": 48 if projected else 192,
        "device": "cpu" if projected else "mps",
        "counted_in_totals": False,
    }


def budget(model, arm, tile_rows):
    """Count active trainable FP32 values. The unused rotary positions have no moments."""
    cfg = model["config"]
    m, n = cfg["vocab_size"], cfg["width"]
    require(
        arm in (*ARMS, "projected") and 0 < min(tile_rows, m, n),
        "Unknown table or tile",
    )
    active = model["parameters"] - (n * cfg["context"] if cfg["rotary"] else 0)
    require(active >= m * n, "Model cannot contain this table")
    if arm == "projected":
        return projected_bytes(active, m, n, tile_rows)
    second = m * n if arm == "dense" else m + n
    return {
        "active_parameters": active,
        "first_bytes": active * 4,
        "other_second_bytes": (active - m * n) * 4,
        "table_second_bytes": second * 4,
        "state_bytes": (2 * active - m * n + second) * 4,
        "table_square_bytes": m * n * 4,
        "reconstruction_tile_bytes": min(m, tile_rows) * n * 4
        if arm == "factored"
        else 0,
    }


def select_seeds(cfg, losses):
    """Lock one seed per family from final validation, averaging the trainers."""
    result = {}
    for family in cfg["families"]:
        choices = {}
        for seed in cfg["selection_seeds"]:
            rows = [
                losses[f"{family}-{seed}-{arms(cfg)[1]}-{trainer}"]
                for trainer in ENGINES
            ]
            require(
                all(math.isfinite(x) and x >= 0 for x in rows), "Invalid validation"
            )
            choices[str(seed)] = mean(rows)
        selected = min(cfg["selection_seeds"], key=lambda s: (choices[str(s)], s))
        result[family] = {"seed": selected, "candidate_loss": choices}
    return result


def history_keys(cfg):
    return [
        f"{f}-{s}-{a}-{t}-{e}"
        for f, s, a, t, e in product(
            cfg["families"],
            cfg["selection_seeds"],
            historical_arms(cfg),
            ENGINES,
            ENGINES,
        )
    ]


def pair_key(kind, before, after):
    """Use the same keys as the independent full-logit diagnostic."""
    if kind == "runtime":
        return before.rsplit("-", 1)[0] + "-runtimes"
    if kind == "trainer":
        return before + "-trainers"
    return f"{before}-to-{after}"


def contrasts(cfg):
    """Technical checks, matched intervention and separately named historical arms."""
    for family, seed in product(cfg["families"], cfg["selection_seeds"]):
        for arm, fixed in product(arms(cfg), ENGINES):
            start = f"{family}-{seed}-{arm}"
            yield "runtime", f"{start}-{fixed}-python", f"{start}-{fixed}-rust"
            yield "trainer", f"{start}-python-{fixed}", f"{start}-rust-{fixed}"
        for t, e in product(ENGINES, repeat=2):
            current = arms(cfg)
            method = current[1]
            old = historical_arms(cfg)
            keys = {a: f"{family}-{seed}-{a}-{t}-{e}" for a in (*current, *old)}
            yield f"{method}_vs_dense", keys["dense"], keys[method]
            for arm in current:
                for historical in old:
                    label = "history" if historical == "uniform" else historical
                    yield f"{arm}_vs_{label}", keys[historical], keys[arm]


def summarize(meta, training, scoring):
    """Average the two trainers and scorers first. Only the three draws are replicates."""
    cfg = meta["settings"]
    results = {}
    current = arms(cfg)
    all_arms = (*current, *historical_arms(cfg))
    intervention = current[1]
    for family in cfg["families"]:
        seeds = {}
        for seed in cfg["selection_seeds"]:
            strata = {}
            for arm in all_arms:
                label = f"{family}-{seed}-{arm}"
                tests = [
                    scoring[f"{label}-{t}-{e}"] for t, e in product(ENGINES, repeat=2)
                ]
                row = {
                    k: mean(r["aggregate"][k] for r in tests)
                    for k in ("loss", "top1", "top5")
                }
                row["original_four_loss"] = mean(r["original_four_loss"] for r in tests)
                row["sources"] = {
                    s: mean(r["sources"][s]["loss"] for r in tests)
                    for s in cfg["sources"]
                }
                row["worst_source"] = max(row["sources"], key=row["sources"].get)
                row["worst_loss"] = row["sources"][row["worst_source"]]
                if arm in current:
                    runs = [training[f"{label}-{t}"] for t in ENGINES]
                    row.update(
                        validation=mean(r["validation"][-1]["val_loss"] for r in runs),
                        mean_train_loss=mean(r["mean_loss"] for r in runs),
                        state_bytes=mean(r["state_bytes"] for r in runs),
                        peak_rss_mib=mean(r["peak_rss_mib"] for r in runs),
                    )
                strata[arm] = row
            seeds[str(seed)] = strata
        summaries = {}
        for arm in all_arms:
            runs = [r[arm] for r in seeds.values()]
            summary = {
                k: mean(r[k] for r in runs)
                for k in runs[0]
                if k not in ("sources", "worst_source")
            }
            summary["sources"] = {
                s: mean(r["sources"][s] for r in runs) for s in cfg["sources"]
            }
            summaries[arm] = summary
        delta = {
            k: summaries[intervention][k] - v
            for k, v in summaries["dense"].items()
            if k != "sources"
        }
        delta["sources"] = {
            s: summaries[intervention]["sources"][s] - v
            for s, v in summaries["dense"]["sources"].items()
        }
        delta["sources_improved"] = sum(v < 0 for v in delta["sources"].values())
        for metric in ("loss", "validation"):
            delta[metric + "_by_seed"] = {
                k: r[intervention][metric] - r["dense"][metric]
                for k, r in seeds.items()
            }
        results[family] = {"seeds": seeds, "mean": summaries, "delta": delta}
    return results
