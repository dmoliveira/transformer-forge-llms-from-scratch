"""Cross-study comparisons and cost accounting for the two optimizer schedules."""

from itertools import product

from .horizon_design import ARMS, ENGINES, require
from .moment_design import pair_key


def contrasts(cfg):
    """All pairs retain family, data order and whichever backend is held fixed."""
    for family, seed in product(cfg["families"], cfg["selection_seeds"]):
        start = f"{family}-{seed}-"
        for arm, side in product(ARMS, ENGINES):
            k = start + arm + "-"
            yield "runtime", k + side + "-python", k + side + "-rust"
            yield "trainer", k + "python-" + side, k + "rust-" + side
        for t, e in product(ENGINES, repeat=2):
            end = "-" + t + "-" + e
            yield "free_vs_cosine", start + "cosine" + end, start + "free" + end
            for arm, prior in product(ARMS, ("dense", "projected")):
                yield arm + "_vs_" + prior, start + prior + end, start + arm + end


def keys(cfg):
    pairs = {pair_key(kind, a, b): (kind, a, b) for kind, a, b in contrasts(cfg)}
    require(len(pairs) == 168, "Incomplete schedule contrasts")
    return pairs


def thresholds(data):
    for name, row in data["training"].items():
        crossing = row["crossing"] or {}
        yield dict(
            run=name,
            family=row["family"],
            seed=row["seed"],
            arm=row["arm"],
            trainer=row["trainer"],
            group="search" if name in data["selection"]["reused"] else "confirmation",
            threshold=row["threshold"],
            reached=bool(crossing),
            step=crossing.get("step"),
            wall_ms=crossing.get("wall_ms"),
            cpu_ms=crossing.get("cpu_ms"),
        )


def phases(data):
    """A selected search result is a reference to a real worker. Never recharge it."""
    return {
        "preflight": data["preflight"]["workers"],
        "search": data["rate_choice"]["workers"],
        "restart": {name: r["worker"] for name, r in data["restarts"].items()},
        "confirmation": {
            name: r
            for name, r in data["training"].items()
            if name not in data["selection"]["reused"]
        },
        "scoring": data["scoring"],
        "generation": data["generation"],
    }


def totals(data):
    rows = phases(data)
    result = {
        stage: dict(
            workers=len(items),
            steps=sum(x.get("steps", 0) for x in items.values())
            if stage not in ("scoring", "generation")
            else 0,
            wall_s=sum(x["wall_s"] for x in items.values()),
            cpu_s=sum(x["cpu_s"] for x in items.values()),
            peak_rss_mib=max(x["peak_rss_mib"] for x in items.values()),
        )
        for stage, items in rows.items()
    }
    return dict(
        totals=result,
        total_worker_s=sum(x["wall_s"] for x in result.values()),
        total_cpu_s=sum(x["cpu_s"] for x in result.values()),
        total_updates=sum(x["steps"] for x in result.values()),
        selected_updates=sum(x["steps"] for x in data["training"].values()),
    )


def training_row(name, r):
    row = dict(
        run=name,
        **{
            k: r[k]
            for k in (
                "family",
                "seed",
                "trainer",
                "arm",
                "peak_lr",
                "steps",
                "tokens",
                "mean_loss",
                "final_loss",
                "state_bytes",
                "temporary_eval_bytes",
                "wall_s",
                "cpu_s",
                "peak_rss_mib",
                "tokens_per_s",
                "plan_sha256",
                "config_sha256",
                "weights_sha256",
            )
        },
        validation_loss=r.get("validation_loss"),
    )
    for label, clock in (
        ("update", r["latency"]),
        ("update_cpu", r["cpu_latency"]),
        ("optimizer", r["optimizer"]),
        ("optimizer_cpu", r["optimizer_cpu"]),
        ("validation", r.get("validation", {}).get("latency", {})),
    ):
        for k in ("p50", "p95", "p99", "total_ms"):
            row[label + "_" + k] = clock.get(k)
    return row


def checks(data, prior):
    """Paired validation readouts at measured checkpoints. History used a different optimizer."""
    for name, run in data["training"].items():
        family, seed, arm, t = name.split("-")
        for step in data["metadata"]["settings"]["budgets"]:
            point = next(x for x in run["validation_curve"] if x["step"] == step)
            other = data["training"][f"{family}-{seed}-cosine-{t}"]
            cosine = next(
                x["loss"] for x in other["validation_curve"] if x["step"] == step
            )
            history = {
                k: next(
                    x["val_loss"]
                    for x in prior["training"][f"{family}-{seed}-{k}-{t}"]["validation"]
                    if x["step"] == step
                )
                for k in ("dense", "projected")
            }
            yield dict(
                run=name,
                step=step,
                loss=point["loss"],
                wall_ms=point["wall_ms"],
                cpu_ms=point["cpu_ms"],
                minus_cosine=point["loss"] - cosine,
                minus_dense=point["loss"] - history["dense"],
                minus_projected=point["loss"] - history["projected"],
            )


def tables(data, prior):
    from .dsir_report import csv_tables

    result = csv_tables({**data, "training": {}})
    result["training.csv"] = [
        dict(
            **training_row(name, r), reused_search=data["selection"]["reused"].get(name)
        )
        for name, r in data["training"].items()
    ]
    result["cost.csv"] = [dict(phase=p, **v) for p, v in data["totals"].items()]
    result["all-workers.csv"] = [
        dict(phase=p, **training_row(k, v))
        for p, items in phases(data).items()
        if p not in ("scoring", "generation")
        for k, v in items.items()
    ]
    result["rates.csv"] = [
        dict(
            run=k,
            arm=r["arm"],
            family=r["family"],
            trainer=r["trainer"],
            rate=r["peak_lr"],
            selected=k in data["selection"]["reused"].values(),
            validation_loss=r["validation_loss"],
            **{f"loss_{v['step']}": v["loss"] for v in r["validation_curve"]},
        )
        for k, r in data["rate_choice"]["workers"].items()
    ]
    result["restarts.csv"] = [
        dict(
            run=k,
            reference=r["reference"],
            exact=r["exact"],
            **r["errors"],
            **{
                n + "_" + field: m
                for n, v in r["tensors"].items()
                for field, m in v.items()
            },
        )
        for k, r in data["restarts"].items()
    ]
    result["time-to-target.csv"] = list(thresholds(data))
    result["validation-change.csv"] = list(checks(data, prior))
    result["source-training.csv"] = [
        dict(
            run=name,
            source=s,
            windows=v["windows"],
            train_loss=v["loss"],
            **{
                f"validation_{p['step']}": p["sources"][s]
                for p in r["validation_curve"]
            },
        )
        for name, r in data["training"].items()
        for s, v in r["training_sources"].items()
    ]
    result["contrasts.csv"] = list(data["comparisons"].values())
    return result
