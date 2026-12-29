"""Replayable statistics from public margins. The sampling unit is one operand pair."""

import math
import random
from itertools import product
from statistics import mean

from .adapter_design import (
    ARMS,
    BANKS,
    ENGINES,
    bank_metrics,
    changes,
    correct_groups,
    require,
)


def labels(n):
    require(n > 0 and n % 8 == 0, "Incomplete sets of thresholds")
    return [1, 0, 1, 0, 0, 1, 0, 1] * (n // 8)


def jobs(cfg):
    return product(cfg["families"], cfg["selection_seeds"], ARMS, ENGINES)


def cuts(cfg):
    n = cfg["test_rows"] // len(BANKS)
    require(n % cfg["task_batch"] == 0 and n % 8 == 0, "A batch crosses banks")
    return {name: slice(i * n, (i + 1) * n) for i, name in enumerate(BANKS)}


def bank_values(cfg, margins):
    answers = labels(cfg["test_rows"])
    require(len(margins) == len(answers), "Incomplete comparison task")
    return {
        bank: bank_metrics(margins[sl], answers[sl]) for bank, sl in cuts(cfg).items()
    }


def aliases(selection):
    return {
        f"{key}-{engine}": f"{rep}-{engine}"
        for key, rep in selection["representatives"].items()
        for engine in ENGINES
    }


def contrasts(cfg):
    """Keys use training identity and evaluation engine, even where bytes coincide."""
    for f in cfg["families"]:
        yield "engines", f"{f}-parent-python", f"{f}-parent-rust"
    for f, s, a, t in jobs(cfg):
        model = f"{f}-{s}-{a}-{t}"
        yield "engines", model + "-python", model + "-rust"
        for e in ENGINES:
            key = f"{model}-{e}"
            if t == "python":
                yield "trainers", key, f"{f}-{s}-{a}-rust-{e}"
            yield "parent", f"{f}-parent-{e}", key
            if a == "lora":
                for basis in ("dense", "body"):
                    yield basis, f"{f}-{s}-{basis}-{t}-{e}", key
            if f == "gpt2" and t == e:
                yield "arithmetic-002", f"direct-{s}-{t}", key


def pair_key(kind, before, after):
    return f"{kind}/{before}/{after}"


def compare_tasks(cfg, old, new):
    truth = labels(cfg["test_rows"])
    return {bank: changes(old[s], new[s], truth[s]) for bank, s in cuts(cfg).items()}


def paired(groups, draws, seed):
    """One draw resamples whole groups for every seed, trainer and engine jointly."""
    require(
        groups
        and draws >= 40
        and all(
            len(v) == len(groups[0]) > 0 and all(-1 <= d <= 1 for d in v)
            for v in groups
        ),
        "Invalid paired group observations",
    )
    deltas = [mean(row) for row in zip(*groups, strict=True)]
    n = len(deltas)
    rng = random.Random(seed)
    resampled = sorted(
        sum(deltas[rng.randrange(n)] for _ in range(n)) / n for _ in range(draws)
    )
    return {
        "groups": n,
        "draws": draws,
        "seed": seed,
        "delta": mean(deltas),
        "lo": resampled[math.ceil(0.025 * draws) - 1],
        "hi": resampled[math.ceil(0.975 * draws) - 1],
        "group_deltas": deltas,
        "improved": sum(d > 0 for d in deltas),
        "regressed": sum(d < 0 for d in deltas),
        "unchanged": deltas.count(0),
    }


def outcome(margins, truth, width):
    return correct_groups(
        [(m >= 0) == y for m, y in zip(margins, truth, strict=True)], width
    )


def summary(cfg, references, margins, scoring):
    result = {}
    for f in cfg["families"]:
        methods = {}
        for arm in ("parent", *ARMS):
            seed_rows = {}
            for seed in [None] if arm == "parent" else cfg["selection_seeds"]:
                keys = (
                    [f"{f}-parent-{e}" for e in ENGINES]
                    if arm == "parent"
                    else [
                        references[f"{f}-{seed}-{arm}-{t}-{e}"]
                        for t, e in product(ENGINES, repeat=2)
                    ]
                )
                metrics = [bank_values(cfg, margins[k]) for k in keys]
                fields = {
                    f"{b}_{m}": mean(v[b][m] for v in metrics)
                    for b in BANKS
                    for m in metrics[0][b]
                }
                fields["language_loss"] = mean(
                    scoring[k]["aggregate"]["loss"] for k in keys
                )
                seed_rows[str(seed) if seed else "frozen"] = fields
            values = list(seed_rows.values())
            methods[arm] = {
                "seeds": seed_rows,
                "mean": {k: mean(v[k] for v in values) for k in values[0]},
            }
        for arm, point in methods.items():
            point["mean"]["retention_delta"] = (
                point["mean"]["language_loss"]
                - methods["parent"]["mean"]["language_loss"]
            )
        intervals = {}
        for bank, sl in cuts(cfg).items():
            truth = labels(cfg["test_rows"])[sl]
            contrasts = []
            for s, t, e in product(cfg["selection_seeds"], ENGINES, ENGINES):
                dense, lora = [
                    margins[references[f"{f}-{s}-{arm}-{t}-{e}"]][sl]
                    for arm in ("dense", "lora")
                ]
                contrasts.append(
                    [
                        b - a
                        for a, b in zip(
                            outcome(dense, truth, 8),
                            outcome(lora, truth, 8),
                            strict=True,
                        )
                    ]
                )
            intervals[bank] = paired(
                contrasts, cfg["bootstrap_draws"], cfg["bootstrap_seed"]
            )
        result[f] = {"arms": methods, "lora_vs_dense": intervals}
    return result


def timing(values):
    ordered = sorted(values)
    require(
        ordered and all(0 < x < math.inf for x in ordered), "Invalid time observation"
    )
    return dict(
        n=len(ordered),
        mean_ms=mean(ordered),
        total_ms=sum(ordered),
        **{
            f"p{p}": ordered[math.ceil(len(ordered) * p / 100) - 1]
            for p in (50, 95, 99)
        },
    )


def clock(rows, tokens):
    wall = timing([row["ms"] for row in rows])
    cpu = timing([row["cpu_ms"] for row in rows])
    return {
        "latency": wall,
        "cpu_latency": cpu,
        "tokens_per_s": 1000 * tokens / wall["total_ms"],
        "timed_cpu_ms": cpu["total_ms"],
    }


def classify(cfg, rows):
    """Check every batch against the raw margin labels before aggregating."""
    size = cfg["task_batch"]
    truth = labels(cfg["test_rows"])
    require(
        [r["index"] for r in rows] == list(range(0, len(truth), size)),
        "Missing or reordered task batch",
    )
    margins = []
    for r in rows:
        low = r["index"]
        require(
            r["task"] == "addition"
            and len(r["margins"]) == size
            and abs(
                r["loss"] - bank_metrics(r["margins"], truth[low : low + size])["loss"]
            )
            < 2e-5,
            "Loss disagrees with margins",
        )
        margins.extend(r["margins"])
    tokens = len(truth) * cfg["question_tokens"]
    banks = bank_values(cfg, margins)
    for b, s in cuts(cfg).items():
        group = rows[s.start // size : s.stop // size]
        banks[b].update(clock(group, (s.stop - s.start) * cfg["question_tokens"]))
    return dict(
        **clock(rows, tokens),
        input_tokens=tokens,
        decisions=len(truth),
        warmup_batches=3,
        banks=banks,
    ), margins


def phases(data):
    return {
        stage: {
            "workers": len(group),
            "wall_s": sum(r["wall_s"] for r in group.values()),
            "cpu_s": sum(r["cpu_s"] for r in group.values()),
            "peak_rss_mib": max(r["peak_rss_mib"] for r in group.values()),
        }
        for stage in ("training", "classification", "scoring", "generation")
        if (group := data[stage])
    }
