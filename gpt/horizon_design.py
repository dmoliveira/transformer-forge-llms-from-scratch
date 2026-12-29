"""Dependency-free checks for the fixed-grid stopping-time pilot."""

import math
from itertools import product
from statistics import mean

from .adapter_stats import clock, timing
from .moment_design import ENGINES, require

ARMS = ("cosine", "free")
RATES = ("low", "high")


def protocol(cfg, previous):
    for k in (
        "families",
        "sources",
        "selection_seeds",
        "train_per_source",
        "validation_per_source",
        "test_per_source",
        "steps",
        "batch",
        "context",
        "prompt_tokens",
        "generated_tokens",
        "threads",
        "device",
        "dtype",
    ):
        require(cfg[k] == previous[k], "Changed optimizer comparison input " + k)
    require(
        cfg["study"] == "horizon-001"
        and cfg["source_study"] == "projection-001"
        and tuple(cfg["arms"]) == ARMS
        and cfg["budgets"] == [16, 32, 48]
        and cfg["steps"] == 48
        and cfg["rates"] == {"low": 0.0005, "high": 0.001}
        and cfg["selection_seeds"] == [73, 137, 211]
        and cfg["search_seed"] == 73
        and cfg["restart_step"] == cfg["warmup"] == 24
        and cfg["improvement_target"] == 0.01
        and cfg["optimizer"]
        == {
            "betas": [0.9, 0.999],
            "clip_norm": 1.0,
            "clip_epsilon": 1e-6,
            "denominator_epsilon": 1e-8,
            "weight_decay": 0.01,
            "decay_min_ndim": 2,
            "average_lr_power": 2,
            "inner_momentum": 0,
        },
        "Unexpected horizon protocol",
    )


def points(cfg, arm, peak):
    require(arm in ARMS, "Invalid optimizer")
    weight = 0.0
    for i in range(1, cfg["steps"] + 1):
        warm = cfg["warmup"]
        alpha = i / warm if i <= warm else 1.0
        if i > warm and arm == "cosine":
            alpha = (
                1.0 + math.cos(math.pi * ((i - warm - 1) / (cfg["steps"] - warm)))
            ) / 2.0
        eta = peak * alpha
        if arm == "free":
            weight += eta * eta
        yield eta, weight, eta * eta / weight if weight else 0.0


def search_jobs(cfg):
    for i, rate in enumerate(RATES):
        for j, arm in enumerate(ARMS[:: 1 - 2 * i]):
            for f in cfg["families"][:: 1 - 2 * ((i + j) % 2)]:
                for t in ENGINES[:: 1 - 2 * ((i + j + cfg["families"].index(f)) % 2)]:
                    yield f"{f}-{rate}-{arm}-{t}", f, arm, rate, t


def select_rates(cfg, losses):
    require(
        set(losses) == {k for k, *_ in search_jobs(cfg)}
        and all(math.isfinite(v) and v >= 0 for v in losses.values()),
        "Incomplete rate search",
    )
    result = {}
    for f, a in product(cfg["families"], ARMS):
        values = {r: mean(losses[f"{f}-{r}-{a}-{t}"] for t in ENGINES) for r in RATES}
        choice = min(values, key=lambda k: (values[k], cfg["rates"][k]))
        result[f"{f}-{a}"] = {
            "key": choice,
            "peak_lr": cfg["rates"][choice],
            "validation": values,
        }
    return result


def select_seeds(cfg, losses):
    expected = {
        f"{f}-{s}-{a}-{t}"
        for f, s, a, t in product(
            cfg["families"], cfg["selection_seeds"], ARMS, ENGINES
        )
    }
    require(
        set(losses) == expected
        and all(math.isfinite(k) and k >= 0 for k in losses.values()),
        "Incomplete validation for checkpoint selection",
    )
    confirmed = [s for s in cfg["selection_seeds"] if s != cfg["search_seed"]]
    result = {}
    for f, a in product(cfg["families"], ARMS):
        v = {s: mean(losses[f"{f}-{s}-{a}-{t}"] for t in ENGINES) for s in confirmed}
        result[f"{f}-{a}"] = {
            "seed": min(v, key=lambda k: (v[k], k)),
            "candidate_loss": {str(k): r for k, r in v.items()},
        }
    return {
        "by_arm": result,
        "selected": {f: result[f + "-free"] for f in cfg["families"]},
    }


def inspect(cfg, model, plan, arm, peak, rows, mode):
    require(mode in ("preflight", "full", "restart"), "Invalid trajectory type")
    n = cfg["steps"]
    start = cfg["restart_step"] if mode == "restart" else 0
    end = 1 if mode == "preflight" else n
    expected = [("val_loss", 0)] if mode == "full" else []
    for i in range(start + 1, end + 1):
        expected.append(("train_loss", i))
        if i in cfg["budgets"]:
            expected.append(("val_loss", i))
    require(len(rows) == len(expected), "Missing measured checkpoints")
    schedule = list(points(cfg, arm, peak))
    active = model["parameters"] - (
        model["config"]["width"] * cfg["context"] if model["config"]["rotary"] else 0
    )
    batch = cfg["batch"]
    sources = cfg["sources"]
    vs = cfg["validation_per_source"]
    train = []
    validation = []
    curve = []
    wall = cpu = 0.0
    by_source = {s: [] for s in sources}
    for (kind, i), row in zip(expected, rows, strict=True):
        common = {"step", "window_losses", "ms", "cpu_ms", kind}
        extra = (
            {
                "optimizer_ms",
                "optimizer_cpu_ms",
                "state_bytes",
                "lr",
                "average_fraction",
                "average_weight",
            }
            if kind == "train_loss"
            else set()
        )
        require(
            set(row) == common | extra and row["step"] == i,
            "Unexpected update or validation row",
        )
        v = row["window_losses"]
        training = kind == "train_loss"
        require(
            len(v) == (batch if training else len(sources) * vs)
            and all(0 <= x < 100 for x in v)
            and abs(mean(v) - row[kind]) < 1e-5,
            "Inconsistent window losses",
        )
        wall += row["ms"]
        cpu += row["cpu_ms"]
        if training:
            train.append(row)
            eta, weight, c = schedule[i - 1]
            require(
                row["state_bytes"] == active * 8
                and all(
                    math.isclose(value, row[key], rel_tol=1e-12, abs_tol=1e-16)
                    for value, key in (
                        (eta, "lr"),
                        (weight, "average_weight"),
                        (c, "average_fraction"),
                    )
                ),
                "Incorrect optimizer state or schedule",
            )
            for j, x in enumerate(v):
                by_source[sources[plan["source_order"][(i - 1) * batch + j]]].append(x)
        else:
            validation.append(row)
            curve.append(
                {
                    "step": i,
                    "loss": row[kind],
                    "wall_ms": wall,
                    "cpu_ms": cpu,
                    "sources": {
                        s: mean(v[j * vs : (j + 1) * vs]) for j, s in enumerate(sources)
                    },
                }
            )
    tokens = len(train) * batch * cfg["context"]
    result = dict(
        **clock(train, tokens),
        optimizer=timing([r["optimizer_ms"] for r in train]),
        optimizer_cpu=timing([r["optimizer_cpu_ms"] for r in train]),
        steps=len(train),
        arm=arm,
        peak_lr=peak,
        tokens=tokens,
        mean_loss=mean(r["train_loss"] for r in train),
        final_loss=train[-1]["train_loss"],
        first_loss=train[0]["train_loss"],
        state_bytes=active * 8,
        temporary_eval_bytes=active * 4 if arm == "free" and curve else 0,
        training_sources={
            s: {"windows": len(v), "loss": mean(v)} for s, v in by_source.items() if v
        },
    )
    if validation:
        result["validation"] = clock(
            validation, len(validation) * vs * len(sources) * cfg["context"]
        )
        result["validation_curve"] = curve
        result["validation_loss"] = curve[-1]["loss"]
    if mode == "full":
        require(
            all(len(v) == cfg["train_per_source"] for v in by_source.values()),
            "Unbalanced source exposure",
        )
        threshold = curve[0]["loss"] - cfg["improvement_target"]
        result["threshold"] = threshold
        result["crossing"] = next(
            (
                {k: p[k] for k in ("step", "wall_ms", "cpu_ms")}
                for p in curve
                if p["loss"] <= threshold
            ),
            None,
        )
    return result


def summary(cfg, training, scoring):
    result = {}
    for f in cfg["families"]:
        out = {}
        for setname, orders in (
            ("confirmatory", cfg["selection_seeds"][1:]),
            ("all", cfg["selection_seeds"]),
        ):
            target = {}
            for a in ARMS:
                keys = [f"{f}-{s}-{a}-{t}" for s, t in product(orders, ENGINES)]
                curves = {
                    str(i): mean(
                        next(
                            v["loss"]
                            for v in training[k]["validation_curve"]
                            if v["step"] == i
                        )
                        for k in keys
                    )
                    for i in [0, *cfg["budgets"]]
                }
                tests = [scoring[k + "-" + e] for k, e in product(keys, ENGINES)]
                target[a] = {
                    "validation": curves,
                    "test_loss": mean(r["aggregate"]["loss"] for r in tests),
                    "sources": {
                        s: mean(r["sources"][s]["loss"] for r in tests)
                        for s in cfg["sources"]
                    },
                    "reached": sum(training[k]["crossing"] is not None for k in keys),
                    "trajectories": len(keys),
                }
            left, right = (target[a] for a in ARMS)
            target["delta"] = {
                "validation": {
                    i: right["validation"][i] - v for i, v in left["validation"].items()
                },
                "test_loss": right["test_loss"] - left["test_loss"],
                "sources": {
                    s: right["sources"][s] - v for s, v in left["sources"].items()
                },
            }
            out[setname] = target
        result[f] = out
    return result
