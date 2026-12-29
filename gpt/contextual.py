"""Binary contextual calibration on shared scores, using only the standard library."""

import argparse
import json
import math
from pathlib import Path
from time import perf_counter


def log_sigmoid(x):
    return min(x, 0.0) - math.log1p(math.exp(-abs(x)))


def log_sum(logs):
    peak = max(logs)
    return peak + math.log(sum(math.exp(x - peak) for x in logs))


def offset(neutral):
    """Log odds of mean probability. Averaging logits is a different estimator."""
    if not neutral or not all(map(math.isfinite, neutral)):
        raise ValueError("Missing or non-finite neutral scores")
    if min(neutral) == max(neutral):
        return neutral[0]
    yes = log_sum([log_sigmoid(m) for m in neutral])
    no = log_sum([log_sigmoid(-m) for m in neutral])
    return yes - no


def apply(margins, shift, swap):
    direction = -1 if swap else 1
    out = [direction * (m - shift) for m in margins]
    if not out or not all(map(math.isfinite, out)):
        raise ValueError("Missing or non-finite corrected scores")
    return out


def measure(values, swap, warm, repetitions):
    if len(values) <= 3 or warm < 0 or repetitions < 1:
        raise ValueError("Expected three neutral scores followed by test scores")
    shift, margins = offset(values[:3]), values[3:]
    clock = []
    for i in range(warm + repetitions):
        start = perf_counter()
        corrected = apply(margins, shift, swap)
        ms = (perf_counter() - start) * 1000
        if i >= warm:
            clock.append(ms)
    return {"offset": shift, "corrected": corrected, "ms": clock}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("swap", type=int, choices=[0, 1])
    parser.add_argument("warm", type=int)
    parser.add_argument("repetitions", type=int)
    options = parser.parse_args()
    values = [float(x) for x in options.data.read_text().split()]
    print(
        json.dumps(
            measure(values, bool(options.swap), options.warm, options.repetitions),
            allow_nan=False,
        )
    )
