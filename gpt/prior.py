"""Replay real-question reference scores without supplying labels to the estimator."""

import argparse
import json
import math
import time
from pathlib import Path

from .contextual import apply, offset


def benchmark(op, samples, warm, repetitions):
    if op == "fit":

        def action():
            return [offset(samples)]
    elif op == "apply" and len(samples) > 1:
        shift = samples[0]
        values = samples[1:]

        def action():
            return apply(values, shift, False)
    else:
        raise ValueError("Missing action or scores")
    if (
        warm < 0
        or repetitions < 1
        or not samples
        or not all(map(math.isfinite, samples))
    ):
        raise ValueError("Invalid benchmark")
    timings = []
    for i in range(warm + repetitions):
        before = time.perf_counter_ns()
        output = action()
        elapsed = time.perf_counter_ns() - before
        if i >= warm:
            timings.append(elapsed)
    return {"values": output, "ns": timings}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("fit", "apply"))
    p.add_argument("file", type=Path)
    p.add_argument("warm", type=int)
    p.add_argument("repetitions", type=int)
    args = p.parse_args()
    for line in args.file.read_text().splitlines():
        vals = [float(x) for x in line.split()]
        print(
            json.dumps(
                benchmark(args.mode, vals, args.warm, args.repetitions), allow_nan=False
            )
        )


if __name__ == "__main__":
    main()
