import random
import struct
import tempfile
import unittest
from collections import Counter
from pathlib import Path

import numpy as np
from gpt.pool_queries import (
    LIMIT,
    describe,
    documents,
    frame,
    layout,
    plan,
    unpack_hits,
)
from gpt.pool_scan import PAIR, WIDTH, anchored, direct, index, keys_of, records
from gpt.pool_study import compare_payload, full_order, schedule

from gpt.context_scan import SOURCES


def tok(seq):
    return np.array(seq, dtype="<u2").tobytes()


class Screen(unittest.TestCase):
    def test_partition_and_sparse_anchors(self):
        rng = random.Random(7)
        for length in range(0, 100):
            seq = [rng.randrange(6) for _ in range(length)]
            q = {tok([3] * WIDTH): 0}
            for start in range(0, length - WIDTH + 1, rng.choice((1, 2, 3))):
                key = tok(seq[start : start + WIDTH])
                q.setdefault(key, len(q))
            data = tok(seq)
            expected = [
                (i, q[tok(seq[i : i + WIDTH])])
                for i in range(length - WIDTH + 1)
                if tok(seq[i : i + WIDTH]) in q
            ]
            self.assertEqual(list(direct(data, q)), expected)
            self.assertEqual(list(anchored(data, q, index(q))), expected)

    def test_repetitions_and_false_anchors(self):
        keys = keys_of(tok([3] * 29))
        fast = index(keys)
        seq = tok([3] * 81)
        self.assertEqual(len(list(anchored(seq, keys, fast))), 53)
        self.assertEqual(list(anchored(tok([4] * 15 + [3] * 14), keys, fast)), [])
        self.assertRaises(ValueError, keys_of, tok([3] * 58))

    def test_carry(self):
        seq = tok(range(260))
        keys = {seq[2 * i : 2 * (i + WIDTH)]: i for i in range(260 - WIDTH + 1)}
        for end in range(28, 61):
            a = list(direct(seq[: 2 * end], keys))
            b = anchored(seq[2 * (end - 28) :], keys, index(keys))
            self.assertEqual(
                a + [(j + end - 28, k) for j, k in b], list(direct(seq, keys))
            )

    def test_bad_frames_and_hits(self):
        rows = [tok([i] * j) for i, j in enumerate([25, 37, 39])]
        self.assertEqual(list(records(frame(rows))), rows)
        for stream in [
            b"",
            b"\0",
            frame(rows)[:-1],
            frame(rows) + struct.pack("<I", 0),
        ]:
            self.assertRaises(ValueError, list, records(stream))
        end = PAIR.pack(LIMIT, 35)
        ok = PAIR.pack(6, 0)
        self.assertEqual(unpack_hits(ok + end, [35], 1)[0].tolist(), [[6, 0]])
        for stream in (
            ok,
            ok + end + b"x",
            ok + ok + end,
            PAIR.pack(7, 0) + end,
            PAIR.pack(0, 1) + end,
            end + end,
        ):
            self.assertRaises(ValueError, unpack_hits, stream, [35], 1)

    def test_duplicates_in_panel(self):
        one, two = tok(range(29)), tok([7] * 29)
        val = [[one, two]] + [[] for _ in SOURCES[1:]]
        payload = [[one], [two], [two], val[0], *val]
        raw, shapes, order, held = layout(payload, val)
        self.assertEqual((raw, order, held), (one + two, [0, 1, 1, 0, 1, 0, 1], {0, 1}))
        self.assertEqual(shapes["extra_test/books"], [29, 29])
        info, hits = describe(
            np.asarray([[0, 0], [4, 1], [35, 0]], dtype="<u4"),
            np.asarray(order),
            np.asarray([False, True]),
            80,
            28,
        )
        self.assertEqual(
            info,
            dict(
                hits=3,
                unique=2,
                protected=1,
                across_seam=2,
                protected_across_seam=1,
                ranges=[[0, 7]],
            ),
        )
        self.assertEqual(hits.tolist(), [56])

    def test_quarantine(self):
        result, reject = documents([0, 34, 35, 120, 272], [1, 36, 38], 305)
        self.assertEqual(np.frombuffer(reject, "<u4").tolist(), [1, 34, 36, 120])
        self.assertEqual(result["fragments"], 4)
        self.assertEqual(result["accepted_tokens"], 183)
        self.assertEqual(result["withheld_tokens"], 117)
        self.assertEqual(result["accepted_33"], 119)
        self.assertEqual(result["accepted_129"], 23)
        self.assertRaises(ValueError, documents, [33], [5], 85)
        self.assertRaises(ValueError, documents, [33], [33], 85)
        self.assertRaises(ValueError, documents, [33], [35, 34], 85)
        self.assertEqual(documents([0, 1], [], 2)[0]["fragments"], 0)

    def test_balanced(self):
        cfg, _, _, table = plan()
        self.assertEqual(
            sum(t["train"] for (s, i), t in table.items() if not i), 1_000_000
        )
        self.assertEqual(
            Counter((m, slot) for b, slot, m in schedule(cfg) if b >= 0),
            Counter({(m, slot): 3 for m in cfg["methods"] for slot in range(4)}),
        )
        self.assertEqual(len(list(full_order(cfg))), 99)

    def test_worker_parity(self):
        import os
        import shutil

        if "FORGE_POOL_BINARY" not in os.environ:
            self.skipTest("Set FORGE_POOL_BINARY to the compiled Rust scanner")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "logs").mkdir()
            (root / "private").mkdir()
            shutil.copy(os.environ["FORGE_POOL_BINARY"], root / "pool-scan")
            (root / "private" / "queries.bin").write_bytes(
                tok(range(29)) + tok([3] * 29)
            )
            rows = [tok([55] * i + list(range(29)) + [3] * 64) for i in range(33)]
            file = root / "prefix.bin"
            file.write_bytes(frame(rows))
            jobs = [
                (m, {})
                for m in (
                    "python-direct",
                    "python-anchored",
                    "rust-direct",
                    "rust-anchored",
                )
            ]
            pairs = compare_payload(
                root, file, "test", [len(r) // 2 for r in rows], 2, jobs
            )
            self.assertTrue(
                all(
                    len(row) == 37 and row[0].tolist() == [i, 0]
                    for i, row in enumerate(pairs)
                )
            )
