"""Exact, document-bounded overlap masks. Standard library worker, no model calls."""

import struct
import sys
import time
from pathlib import Path

WIDTH = 29
WINDOW = 129
STRIDE = WINDOW - WIDTH + 1
GROUPS = ("fitted", "validation", "main_test", "extra_validation")
SOURCES = (
    "books",
    "code",
    "logic",
    "math",
    "portuguese",
    "reasoning",
    "science",
    "textbooks",
    "web",
)
MAGIC = b"CTX1"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def pack(groups):
    """Private rows are little-endian u16. Packed lengths count tokens."""
    require(len(groups) == len(GROUPS) + len(SOURCES), "Wrong number of groups")
    data = bytearray(MAGIC)
    for group in groups:
        data.extend(struct.pack("<I", len(group)))
        for raw in group:
            require(raw and not len(raw) % 2, "Invalid u16 row")
            data.extend(struct.pack("<I", len(raw) // 2))
            data.extend(raw)
    return bytes(data)


def unpack(data):
    off = 0

    def take(n):
        nonlocal off
        off += n
        require(off <= len(data), "Truncated input")
        return data[off - n : off]

    def number():
        n = int.from_bytes(take(4), "little")
        require(0 < n <= 10_000_000, "Invalid group or row length")
        return n

    require(take(4) == MAGIC, "Invalid worker input")
    result = [[take(2 * number()) for _ in range(number())] for _ in GROUPS + SOURCES]
    require(off == len(data), "Extra input")
    return result


def spans(data):
    return (data[i : i + 2 * WIDTH] for i in range(0, len(data) - 2 * WIDTH + 1, 2))


def build(groups):
    require(len(groups) == 4, "Expected four exposure groups")
    result = {}
    for i, rows in enumerate(groups):
        for row in rows:
            for key in spans(row):
                result[key] = result.get(key, 0) | (1 << i)
    return result


def direct(data, index):
    """Check all 101 spans in every window. Keep simultaneous matches."""
    result = bytearray()
    for i in range(0, len(data) - 2 * WINDOW + 1, 2):
        mask = 0
        for j in range(i, i + 2 * STRIDE, 2):
            mask |= index.get(data[j : j + 2 * WIDTH], 0)
        result.append(mask)
    return bytes(result)


def rolling(data, index):
    """Look up each distinct position once. A match expires after 101 starts."""
    if len(data) < 2 * WINDOW:
        return b""
    result = bytearray()
    last = [-1] * len(GROUPS)
    for i, key in enumerate(spans(data)):
        hits = index.get(key, 0)
        while hits:
            bit = hits & -hits
            last[bit.bit_length() - 1] = i
            hits ^= bit
        first = i + 1 - STRIDE
        if first >= 0:
            result.append(
                (last[0] >= first)
                | ((last[1] >= first) << 1)
                | ((last[2] >= first) << 2)
                | ((last[3] >= first) << 3)
            )
    return bytes(result)


def worker(mode, path):
    run = {"direct": direct, "rolling": rolling}[mode]
    data = unpack(path.read_bytes())
    start = time.perf_counter_ns()
    index = build(data[:4])
    print(time.perf_counter_ns() - start, len(index))
    for records in data[4:]:
        start = time.perf_counter_ns()
        masks = b"".join(run(row, index) for row in records)
        print(time.perf_counter_ns() - start, masks.hex() or "-")


if __name__ == "__main__":
    worker(sys.argv[1], Path(sys.argv[2]))
