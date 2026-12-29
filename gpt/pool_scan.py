"""Exact 29-token matches on little-endian u16 data. No model or tokenizer required."""

import struct
import sys
import time
from pathlib import Path

WIDTH = 29
STEP = 16
ANCHOR = WIDTH - STEP + 1
PAIR = struct.Struct("<II")
ROWS = struct.Struct("<I")


def keys_of(raw):
    if not raw or len(raw) % (2 * WIDTH):
        raise ValueError("Invalid query table")
    keys = {
        raw[j : j + 2 * WIDTH]: j // (2 * WIDTH) for j in range(0, len(raw), 2 * WIDTH)
    }
    if len(keys) * 2 * WIDTH != len(raw):
        raise ValueError("Duplicate query")
    return keys


def index(keys):
    """A 14-token anchor can begin at any of 16 offsets within a query."""
    masks = {}
    for key in keys:
        for j in range(STEP):
            word = key[2 * j : 2 * (j + ANCHOR)]
            masks[word] = masks.get(word, 0) | (1 << j)
    return masks


def direct(seq, keys):
    for j in range(0, len(seq) - 2 * WIDTH + 1, 2):
        hit = keys.get(seq[j : j + 2 * WIDTH])
        if hit is not None:
            yield j // 2, hit


def anchored(seq, keys, masks):
    """Anchor positions 15, 31, … partition all candidate starts into blocks of 16."""
    for j in range(2 * (STEP - 1), len(seq) - 2 * ANCHOR + 1, 2 * STEP):
        flags = masks.get(seq[j : j + 2 * ANCHOR], 0)
        while flags:
            k = flags.bit_length() - 1
            flags ^= 1 << k
            pos = j - 2 * k
            hit = keys.get(seq[pos : pos + 2 * WIDTH])
            if hit is not None:
                yield pos // 2, hit


def records(blob):
    n = 0
    while n < len(blob):
        if n + 4 > len(blob):
            raise ValueError("Invalid length")
        length = ROWS.unpack_from(blob, n)[0]
        n += 4
        if not length or length >= 2**32 - 1 or n + 2 * length > len(blob):
            raise ValueError("Invalid record")
        yield blob[n : n + 2 * length]
        n += 2 * length
    if not n:
        raise ValueError("Missing records")


def main(method, queries, inputs, result):
    if method not in ("direct", "anchored"):
        raise ValueError("Unknown method")
    raw = Path(queries).read_bytes()
    streams = list(records(Path(inputs).read_bytes()))
    before = time.perf_counter_ns()
    keys = keys_of(raw)
    masks = index(keys) if method == "anchored" else None
    init = time.perf_counter_ns() - before
    with open(result, "xb") as writer:
        before = time.perf_counter_ns()
        count = 0
        for seq in streams:
            pairs = direct(seq, keys) if masks is None else anchored(seq, keys, masks)
            for offset, key in pairs:
                writer.write(PAIR.pack(offset, key))
                count += 1
            writer.write(PAIR.pack(2**32 - 1, len(seq) // 2))
        writer.flush()
        elapsed = time.perf_counter_ns() - before
    print(init, elapsed, len(keys), len(masks or ()), len(streams), count)


if __name__ == "__main__":
    main(*sys.argv[1:])
