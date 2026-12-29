"""Recompute contextual-calibration outcomes without model files or external packages."""

from itertools import product
from statistics import mean

from .calibration import transform, validate
from .calibration_stats import (
    compare_answers,
    interval,
    pair_means,
    paired_indices,
    summarize,
)
from .contextual import apply, offset

ORDERS = ("positive-first", "negative-first")
TEMPLATES = ("none", *ORDERS, *("swap-" + name for name in ORDERS))
METHODS = ("raw", "corrected")
SINGLE = ("na", "mask", "empty")


def outcomes(rows):
    """A pair is used for assessment only. Each decision sees one margin."""
    validate(rows)
    if not rows or len(rows) % 2:
        raise ValueError("Expected complete pairs")
    positive_higher = negative_higher = both = ties = 0
    for a, b in zip(rows[::2], rows[1::2], strict=True):
        if a[1] == b[1]:
            raise ValueError("Missing a positive or a negative")
        yes, no = (a[0], b[0]) if a[1] else (b[0], a[0])
        both += int(yes >= 0 > no)
        positive_higher += int(yes > no)
        negative_higher += int(yes < no)
        ties += int(yes == no)
    metrics = summarize(rows, transform(rows, 1), 10)
    del metrics["bins"]
    true_positive = sum(m >= 0 and y == 1 for m, y in rows)
    true_negative = sum(m < 0 and y == 0 for m, y in rows)
    return {
        **metrics,
        "both_correct": both,
        "positive_higher": positive_higher,
        "negative_higher": negative_higher,
        "pair_ties": ties,
        "predicted_true": sum(m >= 0 for m, _ in rows),
        "true_positive": true_positive,
        "true_negative": true_negative,
        "positive_recall": 2 * true_positive / len(rows),
        "negative_recall": 2 * true_negative / len(rows),
    }


def evaluate(margins, targets, neutral, name, previous_inverse):
    """Targets represent the truth of the claim. Input margins use physical token order."""
    if (
        name not in TEMPLATES
        or len(neutral) != 3
        or not 0 < previous_inverse < float("inf")
    ):
        raise ValueError("Invalid template, anchor count or earlier temperature")
    swap = name.startswith("swap-")
    shifts = {
        "raw": 0.0,
        "corrected": offset(neutral),
        **dict(zip(SINGLE, neutral, strict=True)),
    }
    rows = {
        key: list(zip(apply(margins, shift, swap), targets, strict=True))
        for key, shift in shifts.items()
    }
    if name == "none":
        rows["previous"] = [(m * previous_inverse, y) for m, y in rows["raw"]]
    return rows, {key: outcomes(r) for key, r in rows.items()}


def contrasts(cfg):
    """Name the denominator and numerator explicitly for all matched contrasts."""
    for trainer, engine in product(cfg["models"], cfg["engines"]):
        suffix = f"-{trainer}-{engine}"

        def key(name, method, suffix=suffix):
            return name + suffix + "." + method

        for name in TEMPLATES:
            yield "correction", key(name, "raw"), key(name, "corrected")
            if name == "none":
                yield "prior temperature", key(name, "raw"), key(name, "previous")
                yield (
                    "previous iteration",
                    key(name, "previous"),
                    key(name, "corrected"),
                )
            for method in METHODS:
                if name != "none":
                    yield "examples", key("none", method), key(name, method)
                if name in ORDERS:
                    yield (
                        "label mapping",
                        key(name, method),
                        key("swap-" + name, method),
                    )
                if name in (ORDERS[0], "swap-" + ORDERS[0]):
                    yield (
                        "order",
                        key(name, method),
                        key(name.replace("positive", "negative"), method),
                    )
                if trainer == "python":
                    yield (
                        "trainer",
                        key(name, method),
                        key(name, method, f"-rust-{engine}"),
                    )
                if trainer == "parent":
                    for t in ("python", "rust"):
                        yield (
                            "adaptation",
                            key(name, method),
                            key(name, method, f"-{t}-{engine}"),
                        )
                if engine == "python":
                    yield (
                        "runtime",
                        key(name, method),
                        key(name, method, f"-{trainer}-rust"),
                    )


def compare(cfg, bank, metrics):
    results = []
    for contrast, base, new in contrasts(cfg):
        left, right = bank[base], bank[new]
        changes = compare_answers(left, right)
        a, b = metrics[base], metrics[new]
        results.append(
            {
                "kind": contrast,
                "before": base,
                "after": new,
                "changed": changes["questions"]["lost"]
                + changes["questions"]["gained"],
                **changes,
                **{
                    k + "_delta": b[k] - a[k]
                    for k in ("accuracy", "nll", "brier", "ece", "both_correct")
                },
            }
        )
    return results


def order_summary(cfg, metrics):
    by_model = {}
    for trainer, engine in product(cfg["models"], cfg["engines"]):
        model = f"{trainer}-{engine}"
        by_model[model] = {}
        for label, prefix in (("ordinary", ""), ("swapped", "swap-")):
            table = by_model[model][label] = {}
            for method in (*METHODS, *SINGLE):
                a, b = [
                    metrics[f"{prefix}{name}-{model}.{method}"]["accuracy"]
                    for name in ORDERS
                ]
                table[method] = {
                    "worst": min(a, b),
                    "best": max(a, b),
                    "mean": (a + b) / 2,
                    "spread": abs(a - b),
                }
            table["delta"] = {
                k: table["corrected"][k] - table["raw"][k] for k in table["raw"]
            }
    return by_model


def primary(cfg, bank, orders):
    """Recompute the worse order inside each shared paired bootstrap draw."""
    draws = paired_indices(
        cfg["test_theories"], cfg["bootstrap_pairs"], cfg["bootstrap_seed"]
    )
    models = [
        f"{trainer}-{engine}"
        for trainer in ("python", "rust")
        for engine in cfg["engines"]
    ]
    pooled = {}
    for kind, pre in (("ordinary", ""), ("swapped", "swap-")):
        summary = {}
        for method in (*METHODS, "delta"):
            summary[method] = {
                k: mean(orders[m][kind][method][k] for m in models)
                for k in ("worst", "best", "spread", "mean")
            }
        pooled[kind] = summary
        if kind != "ordinary":
            continue
        # Determine and pair both order totals within each technical replicate.
        vectors = {}
        for m in models:
            for method in METHODS:
                vectors[m, method] = [
                    pair_means(
                        [
                            int((score >= 0) == bool(y))
                            for score, y in bank[f"{pre}{name}-{m}.{method}"]
                        ]
                    )
                    for name in ORDERS
                ]

        def statistic(indices, vectors=vectors):
            total = 0
            for m in models:
                for side, sign in (("corrected", 1), ("raw", -1)):
                    total += sign * min(
                        sum(values[i] for i in indices) for values in vectors[m, side]
                    )
            return total / (len(models) * len(indices))

        if (
            abs(statistic(range(cfg["test_theories"])) - summary["delta"]["worst"])
            > 1e-12
        ):
            raise ValueError("Pooled worst-order contrast differs")
        summary["conditional_ci"] = interval([statistic(indices) for indices in draws])
    return {"models": models, **pooled}
