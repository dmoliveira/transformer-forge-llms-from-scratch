"""Deterministic group-level scoring for the query/value pilot. No network access."""

import math
from statistics import mean

ARMS = ("dense", "lora", "body")
ENGINES = ("python", "rust")
FAMILIES = ("gpt1", "gpt2")
BANKS = ("in_range", "larger")


def require(value, message):
    if not value:
        raise ValueError(message)


def check_recipe(cfg):
    require(
        cfg["study"] == "adapter-001"
        and tuple(cfg["arms"]) == ARMS
        and tuple(cfg["families"]) == FAMILIES
        and cfg["selection_seeds"] == [73, 137, 211]
        and cfg["rank"] == cfg["alpha"] == 4
        and cfg["factor_std"] == 0.02
        and cfg["steps"] == 900
        and cfg["task_batch"] == 32
        and cfg["batch"] == 8
        and cfg["question_tokens"] == cfg["questions_per_group"] == 8
        and cfg["dropout"] == 0
        and cfg["warmup"] == 50
        and cfg["peak_lr"] == 0.001
        and cfg["eval_every"] == 100
        and cfg["factor_seed"] == 8700
        and cfg["threads"] == 1
        and cfg["device"] == "cpu"
        and cfg["dtype"] == "float32"
        and cfg["training_rows"] == 1696
        and cfg["validation_rows"] == 256
        and cfg["test_rows"] == 512
        and cfg["stress_seed"] == 913
        and cfg["optimizer"]
        == {
            "betas": [0.9, 0.999],
            "denominator_epsilon": 1e-8,
            "clip_norm": 1,
            "clip_epsilon": 1e-6,
        }
        and cfg["bootstrap_draws"] == 2000
        and cfg["bootstrap_seed"] == 8719,
        "Unexpected adapter protocol",
    )


def expected_parameters(model, arm):
    c = model["config"]
    width, layers = c["width"], c["layers"]
    if arm == "dense":
        return layers * 2 * width**2
    if arm == "lora":
        return layers * 2 * 2 * width * 4
    require(arm == "body", "Unknown arm")
    return model["parameters"] - width * (
        c["vocab_size"] + (c["context"] if c["rotary"] else 0)
    )


def answer_loss(margin, yes):
    signed = margin if yes else -margin
    require(math.isfinite(signed), "Nonfinite logit margin")
    return max(-signed, 0) + math.log1p(math.exp(-abs(signed)))


def correct_groups(hits, size):
    require(len(hits) % size == 0, "Incomplete answer group")
    return [all(hits[i : i + size]) for i in range(0, len(hits), size)]


def bank_metrics(margins, answers):
    require(
        len(margins) == len(answers) > 0 and len(margins) % 8 == 0,
        "Mismatched question banks",
    )
    require(
        all(answers[i] + answers[i + 1] == 1 for i in range(0, len(answers), 2)),
        "Unpaired question labels",
    )
    guesses = [v >= 0 for v in margins]
    hits = [g == a for g, a in zip(guesses, answers, strict=True)]
    losses = [answer_loss(v, y) for v, y in zip(margins, answers, strict=True)]
    confidence = [1 / (1 + math.exp(-abs(v))) for v in margins]
    pairs = correct_groups(hits, 2)
    groups = correct_groups(hits, 8)
    return {
        "rows": len(answers),
        "loss": mean(losses),
        "correct": sum(hits),
        "accuracy": mean(hits),
        "pairs": sum(pairs),
        "pair_count": len(pairs),
        "groups": sum(groups),
        "group_count": len(groups),
        "more": sum(hits[::2]),
        "less": sum(hits[1::2]),
        "yes": sum(guesses),
        "ties": margins.count(0),
        "confidence": mean(confidence),
        "brier": mean(
            (float(h) - p) ** 2 for h, p in zip(hits, confidence, strict=True)
        ),
    }


def changes(left, right, answers):
    x = [(m >= 0) == y for m, y in zip(left, answers, strict=True)]
    z = [(m >= 0) == y for m, y in zip(right, answers, strict=True)]
    out = {"max_abs_margin": max(abs(a - b) for a, b in zip(left, right, strict=True))}
    for k, n in (("answers", 1), ("pairs", 2), ("groups", 8)):
        a, b = correct_groups(x, n), correct_groups(z, n)
        gains = sum(new and not old for old, new in zip(a, b, strict=True))
        losses = sum(old and not new for old, new in zip(a, b, strict=True))
        out[k] = {
            "n": len(a),
            "previous": sum(a),
            "current": sum(b),
            "gained": gains,
            "lost": losses,
            "delta": gains - losses,
        }
    return out


def choose(cfg, losses):
    require(
        set(losses)
        == {
            f"{f}-{s}-{a}-{t}"
            for f in cfg["families"]
            for a in cfg["arms"]
            for s in cfg["selection_seeds"]
            for t in ENGINES
        },
        "Incomplete validation grid",
    )
    require(
        all(math.isfinite(v) and v >= 0 for v in losses.values()),
        "Invalid validation loss",
    )
    choices = {}
    for f in cfg["families"]:
        choices[f] = {}
        for arm in cfg["arms"]:
            scores = {
                s: mean(losses[f"{f}-{s}-{arm}-{t}"] for t in ENGINES)
                for s in cfg["selection_seeds"]
            }
            best = min(scores, key=lambda s: (scores[s], s))
            choices[f][arm] = {
                "seed": best,
                "loss": scores[best],
                "scores": {str(k): v for k, v in scores.items()},
            }
    return choices


def distinct(meta, shas):
    """The same bytes can share evaluation results, but never suppress a training run."""
    cfg = meta["settings"]
    choose(cfg, dict.fromkeys(shas, 0.0))
    representatives = {}
    lookup = {}
    for f in cfg["families"]:
        key = f + "-parent"
        lookup[key] = key
        for seed in cfg["selection_seeds"]:
            for arm in cfg["arms"]:
                for engine in ENGINES:
                    name = f"{f}-{seed}-{arm}-{engine}"
                    identity = (f, seed, arm, shas[name])
                    lookup[name] = representatives.setdefault(identity, name)
    return lookup
