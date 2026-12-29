"""Exercise off-by-one boundaries, overlapping causes and the held-out sampling rule."""

import random
import struct
import unittest
from collections import Counter

from gpt.context_inputs import (
    centered,
    chunks,
    locations,
    ranges,
    select,
    settings,
    sha,
)
from gpt.context_scan import (
    SOURCES,
    WIDTH,
    WINDOW,
    build,
    direct,
    pack,
    rolling,
    spans,
    unpack,
)
from gpt.context_study import MODES, parse, schedule


def encode(seq):
    return b"".join(struct.pack("<H", x) for x in seq)


class ContextTest(unittest.TestCase):
    def test_private(self):
        rows = [[encode([i] * 29), encode([10, i + 2])] for i in range(13)]
        data = pack(rows)
        self.assertEqual(unpack(data), rows)
        for x in (data[:-1], data + b"!", b"test" + data[4:]):
            with self.assertRaises(ValueError):
                unpack(x)

    def test_both(self):
        data = encode(range(360))

        def span(i):
            return data[2 * i : 2 * (i + WIDTH)]

        index = build([[span(0)], [span(100)], [span(101)], [span(101), span(331)]])
        expected = [3] + [14] * 100 + [12] + [0] * 129 + [8]
        self.assertEqual(list(direct(data, index)), expected)
        self.assertEqual(list(rolling(data, index)), expected)
        self.assertEqual(len(index), 4)
        self.assertEqual(len(set(spans(data))), 332)

    def test_randomized(self):
        rng = random.Random(34057)
        for n in (28, 29, 30, 64, 128, 129, 130, 220, 355, 486):
            data = encode(rng.randrange(40478) for _ in range(n))
            keys = list(spans(data))
            groups = [rng.choices(keys, k=15) if keys else [] for _ in range(4)]
            hits = build(groups)
            expected = []
            for i in range(n + 1 - WINDOW):
                sub = set(keys[i : i + WINDOW - WIDTH + 1])
                expected.append(
                    sum(1 << g for g, b in enumerate(groups) if not sub.isdisjoint(b))
                )
            self.assertEqual(rolling(data, hits), bytes(expected))
            self.assertEqual(direct(data, hits), bytes(expected))

    def test_splits(self):
        eos = 40477
        doc = [eos] + [4] * 131 + [eos, eos] + [5] * 130 + [eos] + [7] * 128
        bounds = list(chunks(doc, eos))
        self.assertEqual(bounds, [(1, 132), (134, 264), (265, 393)])
        self.assertEqual(list(locations(bounds)), [1, 2, 3, 134, 135])
        self.assertEqual(
            ranges(bounds, b"\x08\x08\x09\x09\x09"),
            [[1, 3, 8], [3, 4, 9], [134, 136, 9]],
        )
        self.assertEqual(set(centered("books", bounds)), {(0, 2), (1, 134)})
        self.assertEqual(list(chunks([eos, eos], eos)), [])

    def test_priority(self):
        d = encode(range(WINDOW))
        kept = {}

        def decide(name, x, mask=0, cap=16):
            return select(name, [x], [(0, 129)], bytes([mask]), kept, cap)[0]

        self.assertEqual(decide("books", d, 9)["decision"], "fitted")
        self.assertFalse(kept)
        self.assertEqual(decide("code", d)["sha256"], sha(d))
        self.assertEqual(decide("logic", d, 8)["decision"], "extra_validation")
        self.assertEqual(decide("math", d, 0, 0)["overlap_with"], "code/0")
        self.assertEqual(decide("web", d[::-1], 0, 0)["decision"], "over_cap")
        self.assertEqual(len(kept), 101)

    def test_balance(self):
        trials = list(schedule(settings()))
        self.assertEqual(len(trials), 88)
        counter = Counter(
            (slot, method) for block, slot, method in trials if block >= 0
        )
        self.assertEqual(counter, {(i, k): 5 for i in range(4) for k in MODES})
        for block in range(-2, 20):
            self.assertEqual(
                sorted(k for i, _, k in trials if block == i), sorted(MODES)
            )

    def test_worker_integrity(self):
        manifest = dict(
            index_size=42,
            sources={s: dict(mask_sha256=sha(b"\x08\x00")) for s in SOURCES},
        )
        data = b"170 42\n" + b"75 0800\n" * 9
        self.assertEqual(sum(parse(data, manifest)["scan_ns"].values()), 675)
        for bad in (
            data.replace(b"0800", b"0808"),
            data[:-9],
            data.replace(b"42", b"4"),
        ):
            with self.assertRaises(ValueError):
                parse(bad, manifest)


if __name__ == "__main__":
    unittest.main()
