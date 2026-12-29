"""Confidence summaries for complete paired theories. Uses the Python standard library."""

import math
import random
from bisect import bisect_right
from statistics import mean

from .calibration import transform, validate


def interval(values):
    """Nearest-rank 2.5th and 97.5th percentile of the paired resample means."""
    ordered = sorted(values)
    return [ordered[math.ceil(p * len(values)) - 1] for p in (0.025, 0.975)]


def paired_indices(count, rounds, seed):
    if count < 1 or rounds < 1:
        raise ValueError("Missing theories or bootstrap replicates")
    generator = random.Random(seed)
    return [generator.choices(range(count), k=count) for _ in range(rounds)]


def pair_means(values):
    if not values or len(values) % 2:
        raise ValueError("Resample whole pairs")
    return [(a + b) / 2 for a, b in zip(values[::2], values[1::2], strict=True)]


def bootstrap(values, indices):
    means = pair_means(values)
    if not indices or any(len(group) != len(means) for group in indices):
        raise ValueError("Wrong group size")
    return interval([sum(means[i] for i in group) / len(means) for group in indices])


def summarize(rows, values, bins, mask=None):
    """Report top-label calibration separately from P(yes), including empty bins."""
    if bins < 1 or len(rows) != len(values):
        raise ValueError("Invalid confidence bins or sample count")
    population = [True] * len(rows) if mask is None else mask
    if len(population) != len(rows):
        raise ValueError("Incorrect subset")
    if not any(population):
        return None
    edges = [(bins + i) / (2 * bins) for i in range(bins + 1)]
    buckets = [[] for _ in range(bins)]
    outcomes = []
    for (margin, yes), (prob, nll, brier), keep in zip(
        rows, values, population, strict=True
    ):
        if not keep:
            continue
        if not (0 <= prob <= 1 and 0 <= nll < math.inf and 0 <= brier <= 1):
            raise ValueError("Invalid probability or proper score")
        correct = (margin >= 0) == bool(yes)
        confidence = max(prob, 1 - prob)
        bucket = min(bins - 1, bisect_right(edges, confidence) - 1)
        buckets[bucket].append((correct, confidence))
        outcomes.append((correct, confidence, nll, brier, margin == 0))
    n = len(outcomes)
    grid = []
    error = 0.0
    for i, group in enumerate(buckets):
        hits = sum(x[0] for x in group)
        mass = sum(x[1] for x in group)
        count = len(group)
        error += abs(hits - mass)
        grid.append(
            {
                "low": edges[i],
                "high": edges[i + 1],
                "count": count,
                "correct": hits,
                "confidence": mass / count if count else None,
                "accuracy": hits / count if count else None,
            }
        )
    correct = sum(x[0] for x in outcomes)
    confidence = mean(x[1] for x in outcomes)
    return {
        "n": n,
        "correct": correct,
        "accuracy": correct / n,
        "confidence": confidence,
        "gap": confidence - correct / n,
        "ece": error / n,
        "nll": mean(x[2] for x in outcomes),
        "brier": mean(x[3] for x in outcomes),
        "ties": sum(x[4] for x in outcomes),
        "bins": grid,
    }


def difference(left, right):
    return {
        k: right[k] - left[k]
        for k in ("accuracy", "confidence", "gap", "nll", "brier", "ece")
    }


def compare_answers(a, b):
    if (
        len(a) != len(b)
        or not a
        or len(a) % 2
        or [r[1] for r in a] != [r[1] for r in b]
    ):
        raise ValueError("Pair order differs")

    def performance(rows):
        hits = [(score >= 0) == bool(yes) for score, yes in rows]
        pairs = [x and y for x, y in zip(hits[::2], hits[1::2], strict=True)]
        return hits, pairs

    result = {}
    for key, first, second in zip(
        ("questions", "theories"), performance(a), performance(b), strict=True
    ):
        pairs = list(zip(first, second, strict=True))
        result[key] = {
            "n": len(pairs),
            "before": sum(first),
            "after": sum(second),
            "lost": sum(x and not y for x, y in pairs),
            "gained": sum(y and not x for x, y in pairs),
        }
    result["max_margin_abs"] = max(abs(x[0] - y[0]) for x, y in zip(a, b, strict=True))
    return result


def evaluate(rows, inverse, bins, lengths, width, draws=None):
    validate(rows)
    if (
        len(rows) != len(lengths)
        or len(rows) % 2
        or any(a[1] == b[1] for a, b in zip(rows[::2], rows[1::2], strict=True))
    ):
        raise ValueError("Expected independent positive and negative claims per theory")
    values = {"raw": transform(rows, 1.0), "scaled": transform(rows, inverse)}
    correct = [(m >= 0) == bool(y) for m, y in rows]
    scaled = [(m * inverse, y) for m, y in rows]
    answer = compare_answers(rows, scaled)
    if answer["questions"]["lost"] + answer["questions"]["gained"]:
        raise ValueError("Positive scaling changed an answer")
    result = {}
    for method, obs in values.items():
        stat = summarize(rows, obs, bins)
        stat["both_correct"] = sum(
            a and b for a, b in zip(correct[::2], correct[1::2], strict=True)
        )
        stat["complete"] = summarize(rows, obs, bins, [n <= width for n in lengths])
        stat["cropped"] = summarize(rows, obs, bins, [n > width for n in lengths])
        result[method] = stat
    result["delta"] = difference(result["raw"], result["scaled"])
    result["answers"] = answer
    if draws is not None:
        result["conditional_ci"] = {
            k: bootstrap(
                [
                    b[i] - a[i]
                    for a, b in zip(values["raw"], values["scaled"], strict=True)
                ],
                draws,
            )
            for k, i in [("nll", 1), ("brier", 2)]
        }
    return result, values


def primary(results, deltas, cfg, draws):
    """Average each question over technical replicates before resampling theory pairs."""
    w = cfg["primary_width"]
    names = [f"{w}-{t}-{e}" for t in ("python", "rust") for e in cfg["engines"]]
    report = {"width": w, "runs": names}
    for side in ("raw", "scaled", "delta"):
        report[side] = {
            k: mean(results[name]["test"][side][k] for name in names)
            for k in ("nll", "brier", "accuracy", "confidence", "gap", "ece")
        }
    report["conditional_ci"] = {}
    for key in ("nll", "brier"):
        avg = [
            sum(row) / len(names)
            for row in zip(*(deltas[name][key] for name in names), strict=True)
        ]
        if not math.isclose(mean(avg), report["delta"][key], abs_tol=1e-12):
            raise ValueError("Pooled score mismatch")
        report["conditional_ci"][key] = bootstrap(avg, draws)
    return report


def direction_check(rows, scaled, draws):
    """Post hoc only. The ranking check uses the two labels from a complete theory."""
    if len(rows) != len(scaled) or not rows or len(rows) % 2:
        raise ValueError("Expected whole pairs")
    pairs = []
    for a, b in zip(rows[::2], rows[1::2], strict=True):
        if a[1] == b[1]:
            raise ValueError("Expected one positive and one negative")
        pairs.append([a[0], b[0]] if a[1] else [b[0], a[0]])
    chance = [v[1] - math.log(2.0) for v in scaled]
    return {
        "post_hoc": True,
        "yes_predictions": sum(m >= 0 for m, _ in rows),
        "no_predictions": sum(m < 0 for m, _ in rows),
        "min_margin": min(m for m, _ in rows),
        "max_margin": max(m for m, _ in rows),
        "positive_higher": sum(p > n for p, n in pairs),
        "negative_higher": sum(p < n for p, n in pairs),
        "tied_pairs": sum(p == n for p, n in pairs),
        "paired_margins": pairs,
        "scaled_minus_even_nll": mean(chance),
        "scaled_minus_even_interval": bootstrap(chance, draws),
        "extra_inference_calls": 0,
    }
