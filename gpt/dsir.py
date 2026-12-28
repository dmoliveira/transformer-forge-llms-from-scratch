"""Importance resampling on hashed token features, independent of either trainer."""

import hashlib
import math
from collections import defaultdict

import numpy as np


def digest_array(values, dtype="<u2"):
    return hashlib.sha256(np.asarray(values, dtype=dtype).tobytes()).hexdigest()


def features(rows, buckets):
    """Return one bucket per unigram and adjacent bigram, keeping multiplicities.

    Tag unigrams and pairs with disjoint integer ranges before deterministic
    multiplicative hashing. Multiplication wraps at 64 bits by design.
    """
    values = np.asarray(rows)
    if (
        values.ndim != 2
        or not values.size
        or values.dtype.kind not in "iu"
        or values.min() < 0
        or values.max() > 65535
        or buckets < 2
    ):
        raise ValueError("Expected nonempty rows of unsigned 16-bit token values")
    ids = values.astype(np.uint64)
    pairs = 65536 + 65536 * ids[:, :-1] + ids[:, 1:]
    tagged = np.concatenate((ids, pairs), axis=1)
    hashed = (tagged * np.uint64(11400714819323198485)) >> 32
    return (hashed % buckets).astype(np.int64)


def log_distribution(indices, buckets, smoothing):
    if not math.isfinite(smoothing) or smoothing <= 0 or not indices.size:
        raise ValueError("Use a positive smoothing constant and nonempty counts")
    counts = np.bincount(indices.ravel(), minlength=buckets).astype(np.float64)
    if len(counts) != buckets:
        raise ValueError("Feature outside the configured range")
    counts += smoothing
    return np.log(counts) - math.log(counts.sum())


def weights(logits):
    logits = np.asarray(logits, dtype=np.float64)
    if logits.ndim != 1 or not len(logits) or not np.isfinite(logits).all():
        raise ValueError("Use a finite log weight vector")
    values = np.exp(logits - logits.max())
    return values / values.sum()


def effective(logits):
    p = weights(logits)
    return float(1.0 / (p @ p))


def soften(logits, fraction):
    """Find the strongest likelihood ratio satisfying a first-draw ESS floor."""
    if not 0 < fraction <= 1:
        raise ValueError("Invalid effective sample fraction")
    minimum = len(logits) * fraction
    if effective(logits) >= minimum:
        return 1.0
    if fraction == 1:
        return 0.0
    low, high = 0.0, 1.0
    for _ in range(60):
        midpoint = (low + high) / 2
        if effective(logits * midpoint) >= minimum:
            low = midpoint
        else:
            high = midpoint
    return low


def draw(logits, noise, count):
    """Gumbel top-k without replacement. Never exponentiate to rank documents."""
    if (
        logits.ndim != 1
        or noise.shape != logits.shape
        or not 0 < count <= len(logits)
        or not np.isfinite(logits).all()
        or not np.isfinite(noise).all()
    ):
        raise ValueError("Invalid draw or insufficient distinct documents")
    return np.argsort(-(logits + noise), kind="stable")[:count]


def divergence(reference, observed):
    """KL(reference || observed), where both inputs are log probabilities."""
    return float(np.exp(reference) @ (reference - observed))


def diversity(rows):
    values = np.asarray(rows, dtype=np.int64)
    pairs = values[:, :-1] * 65536 + values[:, 1:]
    return {
        "unique_tokens": len(np.unique(values)),
        "unique_bigrams": len(np.unique(pairs)),
        "bigrams": int(pairs.size),
        "repeated_bigram_share": 1 - len(np.unique(pairs)) / pairs.size,
    }


def select(candidates, fitting, target, diagnostic, cfg):
    """Fit on disjoint training-only records. The diagnostic never influences selection."""
    buckets, smoothing = cfg["hash_buckets"], cfg["additive_smoothing"]

    def fit(rows):
        return log_distribution(features(rows, buckets), buckets, smoothing)

    reference = fit(diagnostic)
    numerator = fit(target)
    banks, summaries, selections = {}, {}, defaultdict(dict)
    for j, source in enumerate(cfg["sources"]):
        pool = candidates[source]
        if len(pool) != cfg["candidates_per_source"]:
            raise ValueError("Unexpected candidate count for " + source)
        encoded = features(pool, buckets)
        ratio = (numerator - fit(fitting[source]))[encoded].sum(axis=1)
        scales = {
            "uniform": 0.0,
            "dsir": 1.0,
            "softened": soften(ratio, cfg["ess_fraction"]),
        }
        profiles = {}
        for arm, scale in scales.items():
            logits = ratio * scale
            probabilities = weights(logits)
            profiles[arm] = {
                "exponent": scale,
                "initial_ess": effective(logits),
                "maximum_probability": float(probabilities.max()),
                "top_ten_mass": float(np.sort(probabilities)[-10:].sum()),
                "log_weights_sha256": digest_array(logits, "<f8"),
            }
        summaries[source] = dict(
            candidates=len(pool),
            fit=len(fitting[source]),
            policies=profiles,
            raw_log_weight_quantiles=np.quantile(ratio, [0, 0.1, 0.5, 0.9, 1]).tolist(),
            pool_kl=divergence(reference, fit(pool)),
            **diversity(pool),
        )
        for seed in cfg["selection_seeds"]:
            noise = np.random.default_rng([seed, j, 82]).gumbel(size=len(pool))
            chosen = {}
            for arm, scale in scales.items():
                selected = draw(ratio * scale, noise, cfg["draws_per_source"])
                chosen[arm] = selected
                key = f"{seed}-{arm}"
                subset = pool[selected]
                selections[key][source] = selected.tolist()
                banks.setdefault(key, {})[source] = dict(
                    documents=len(selected),
                    targets=len(selected) * cfg["context"],
                    shortfall=cfg["draws_per_source"] - len(selected),
                    mean_log_ratio=float(ratio[selected].mean()),
                    diagnostic_kl=divergence(reference, fit(subset)),
                    indices_sha256=digest_array(selected, "<u4"),
                    **diversity(subset),
                )
            for arm in scales:
                entry = banks[f"{seed}-{arm}"][source]
                entry["shared_with"] = {
                    other: len(np.intersect1d(chosen[arm], chosen[other]))
                    for other in scales
                    if arm != other
                }
    return summaries, banks, dict(selections)


def ordered_plan(candidates, selections, seed, cfg):
    """The same permutation and source slots apply to all policies for a seed."""
    count = cfg["draws_per_source"]
    rows = []
    for source in cfg["sources"]:
        chosen = selections[source]
        if (
            len(set(chosen)) != count
            or len(chosen) != count
            or min(chosen) < 0
            or max(chosen) >= len(candidates[source])
        ):
            raise ValueError("Missing, duplicated or invalid training draw")
        rows.append(candidates[source][chosen])
    joined = np.concatenate(rows, axis=0)
    if joined.shape != (cfg["steps"] * cfg["batch"], cfg["context"] + 1):
        raise ValueError("Source quotas do not match the configured training budget")
    order = np.random.default_rng([seed, 82, 1]).permutation(len(joined))
    return joined[order].reshape(cfg["steps"], cfg["batch"], -1), order // count
