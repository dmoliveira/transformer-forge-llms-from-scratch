"""Single-parameter calibration of yes-minus-no margins, using only the standard library."""

import argparse
import json
import math
from pathlib import Path
from time import perf_counter


def sigmoid(z):
    e = math.exp(-abs(z))
    return 1 / (1 + e) if z >= 0 else e / (1 + e)


def validate(rows):
    if not rows or any(not math.isfinite(m) or y not in (0, 1) for m, y in rows):
        raise ValueError("Expected finite margins and binary labels")


def fit(rows, lower=0.01, upper=100.0, steps=64):
    """Minimize NLL in inverse temperature, where the derivative is monotone."""
    validate(rows)
    if not 0 < lower <= 1 <= upper < math.inf or steps < 1:
        raise ValueError("Invalid inverse-temperature bounds or step count")
    signed = [m if y else -m for m, y in rows]
    if not any(signed):
        return 1.0, 0

    def gradient(b):
        # Accumulate in input order for independent replay in Rust.
        total = 0.0
        for value in signed:
            total -= value * sigmoid(-b * value)
        return total

    if gradient(lower) >= 0:
        return lower, 0
    if gradient(upper) <= 0:
        return upper, 0
    for _ in range(steps):
        mid = (lower + upper) / 2
        if gradient(mid) < 0:
            lower = mid
        else:
            upper = mid
    return (lower + upper) / 2, steps


def transform(rows, inverse):
    """Return probability of yes, negative log likelihood and binary Brier score."""
    if not 0 < inverse < math.inf:
        raise ValueError("Expected a positive inverse temperature")
    result = []
    for margin, yes in rows:
        z = margin * inverse
        if not math.isfinite(z):
            raise ValueError("Unrepresentable scaled margin")
        prob = sigmoid(z)
        loss = max(-z if yes else z, 0.0) + math.log1p(math.exp(-abs(z)))
        error = prob - yes
        result.append([prob, loss, error * error])
    return result


def read_margins(path):
    samples = []
    for line in path.read_text().splitlines():
        margin, label = line.split()
        samples.append((float(margin), int(label)))
    validate(samples)
    return samples


def predict(rows, inverse, warm, repeats):
    validate(rows)
    if warm < 0 or repeats < 1:
        raise ValueError("Missing measurement")
    samples = []
    for i in range(warm + repeats):
        start = perf_counter()
        values = transform(rows, inverse)
        elapsed = (perf_counter() - start) * 1000
        if i >= warm:
            samples.append(elapsed)
    return {"values": values, "latency_ms": samples}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["fit", "apply"])
    p.add_argument("file", type=Path)
    p.add_argument("first", type=float)
    p.add_argument("second")
    p.add_argument("count", type=int)
    args = p.parse_args()
    samples = read_margins(args.file)
    if args.action == "fit":
        start = perf_counter()
        inverse, steps = fit(samples, args.first, float(args.second), args.count)
        result = {
            "inverse": inverse,
            "steps": steps,
            "fit_ms": (perf_counter() - start) * 1000,
        }
    else:
        result = predict(samples, args.first, int(args.second), args.count)
    print(json.dumps(result, allow_nan=False, separators=(",", ":")))


if __name__ == "__main__":
    main()
