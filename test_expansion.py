"""No network or mounted expansion is needed for these checks."""

import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from gpt import expansion_audit as audit
from gpt import expansion_checks as checks
from gpt import expansion_fetch as fetch
from gpt import expansion_replay as replay
from gpt import expansion_sources as raw


class ExpansionTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.orig = b"abcdef"
        self.digest = audit.sha(self.orig)
        self.plan = {
            "web": {
                "revision": "rev",
                "repo": "owner/data",
                "shards": [
                    {"path": "sample/001.parquet", "size": 6, "sha256": self.digest}
                ],
            }
        }
        self.lockfile = self.root / "lock.json"
        self.lockfile.write_text(json.dumps(self.plan))
        self.pin = audit.hash_file(self.lockfile)
        self.file = self.root / "raw" / "web" / "001.parquet"
        self.file.parent.mkdir(parents=True)
        self.part = self.file.with_suffix(".parquet.part")

    def test_length_digest_and_vocabulary_are_independent(self):
        f = self.root / "tokens.bin"
        buf = np.array([0, 40477], dtype="<u2").tobytes()
        f.write_bytes(buf)
        audit.check_ids(f, 2, audit.sha(buf))
        for data, size, error in [
            (b"", 2, "length"),
            (buf + b"!", 2, "length"),
            (buf[::-1], 2, "checksum|vocabulary"),
            (b"\0\0\0\0", 2, "checksum"),
            (np.array([40478], dtype="<u2").tobytes(), 1, "vocabulary"),
        ]:
            f.write_bytes(data)
            with self.assertRaisesRegex(ValueError, error):
                audit.check_ids(f, size, audit.sha(buf))

    def test_mislabelled_or_unlisted_splits_rejected(self):
        folder = self.root / "000-web"
        folder.mkdir()
        (folder / "train.bin").write_bytes(b"\0\0")
        data = {
            "source": "web",
            "index": 0,
            "tokens": {"train": 1},
            "sha256": {"train": audit.sha(b"\0\0")},
            "lock": "a",
            "tokenizer": "b",
        }
        manifest = folder / "manifest.json"
        manifest.write_text(json.dumps(data))
        row = audit.packed(folder, self.plan, "a", "b")
        self.assertEqual(row["train"], 1)
        with self.assertRaisesRegex(ValueError, "plan or tokenizer"):
            audit.packed(folder, self.plan, "a", "wrong")
        (folder / "other.bin").write_bytes(b"\0\0")
        with self.assertRaisesRegex(ValueError, "Unlisted"):
            audit.packed(folder, self.plan, "a", "b")
        manifest.write_text(json.dumps({**data, "index": 2}))
        with self.assertRaisesRegex(ValueError, "identity"):
            audit.packed(folder, self.plan, "a", "b")

    def test_inventory_retains_old_shards(self):
        row = {"source": "web", "index": 0, "train": 12, "manifest_sha256": self.digest}
        old = {"rows": [row]}
        again = audit.relation([row, {**row, "index": 1}], old)
        self.assertEqual(again, {"retained": 1, "added": 1, "added_tokens": 12})
        for invalid in (
            [],
            [row, row],
            [{**row, "train": 13}],
            [{**row, "manifest_sha256": "a" * 64}],
        ):
            with self.assertRaises(ValueError):
                audit.relation(invalid, old)

    def state(self):
        return audit.raw_status(self.root, self.plan)[0]

    def test_short_wrong_missing_and_mismatched_never_verified(self):
        self.assertEqual(self.state()["status"], "missing")
        self.part.write_bytes(self.orig[:4])
        self.assertEqual(self.state()["status"], "partial")
        self.assertEqual(
            raw.verify_file(self.root, self.plan, self.state(), self.pin)["status"],
            "wrong_length",
        )
        for content in (b"a", self.orig + b"+"):
            self.file.write_bytes(content)
            self.assertEqual(self.state()["status"], "wrong_length")
        self.file.write_bytes(self.orig[::-1])
        self.assertEqual(self.state()["status"], "expected_length")
        row = raw.verify_file(self.root, self.plan, self.state(), self.pin)
        self.assertEqual(row["status"], "mismatch")
        with self.assertRaisesRegex(ValueError, "outcome"):
            checks.inspect_scan(self.plan, [dict(row, status="verified")], self.pin)

    def test_raw_audit_keeps_both_attempts(self):
        self.part.write_bytes(self.orig)
        initial = raw.verify_file(self.root, self.plan, self.state(), self.pin)
        self.assertTrue(initial["partial"])
        self.part.rename(self.file)
        current = raw.verify_file(self.root, self.plan, self.state(), self.pin)
        baseline = checks.inspect_scan(self.plan, [initial], self.pin)
        after = checks.inspect_scan(self.plan, [current], self.pin, baseline)
        self.assertTrue(baseline["web", 0]["partial"])
        self.assertFalse(after["web", 0]["partial"])
        for rows in (
            [],
            [current, current],
            [dict(current, index=2)],
            [dict(current, sha256=None)],
            [dict(current, plan_sha256="b")],
        ):
            with self.assertRaises(ValueError):
                checks.inspect_scan(self.plan, rows, self.pin)

    def finish(self, **kwargs):
        with (
            patch.object(fetch, "PLAN", self.lockfile),
            patch.object(fetch, "PIN", self.pin),
            patch.object(fetch, "RESERVE", 0),
        ):
            fetch.finish(self.root, "web", 0, **kwargs)

    def test_partial_is_preserved_and_requires_explicit_install(self):
        self.part.write_bytes(self.orig[:2])
        with patch.object(fetch, "read_range", return_value=self.orig[2:]) as request:
            with self.assertRaisesRegex(ValueError, "Incomplete"):
                self.finish()
            request.assert_not_called()
            self.finish(fetch=True)
            self.assertEqual(request.call_args.args[1:], (2, 5, 6))
            self.assertFalse(self.file.exists())
            self.finish(install=True)
            self.assertEqual(request.call_count, 1)
        self.assertEqual(self.file.read_bytes(), self.orig)
        self.assertEqual(self.part.read_bytes(), self.orig[:2])

    def test_full_partial_can_only_move_when_verified(self):
        self.part.write_bytes(self.orig[::-1])
        with self.assertRaisesRegex(ValueError, "differs"):
            self.finish(install=True)
        self.assertFalse(self.file.exists())
        self.part.write_bytes(self.orig)
        self.finish(install=True)
        self.assertEqual(self.file.read_bytes(), self.orig)
        self.file.write_bytes(self.orig[::-1])
        with self.assertRaisesRegex(ValueError, "Existing"):
            self.finish(install=True, fetch=True)
        self.assertEqual(self.file.read_bytes(), self.orig[::-1])

    def test_http_ignoring_range_rejected_before_any_write(self):
        for status, header, payload, err in (
            (200, "bytes 2-5/6", b"cdef", ValueError),
            (206, "bytes 0-3/6", b"abcd", ValueError),
            (206, "bytes 2-5/6", b"cd", OSError),
        ):
            stream = io.BytesIO(payload)
            stream.status = status
            stream.headers = {"Content-Range": header}
            stream.geturl = lambda: "https://example.org/source"
            with (
                patch.object(fetch, "urlopen", return_value=stream),
                self.assertRaises(err),
            ):
                fetch.read_range("https://example.org/source", 2, 5, 6)

    def test_link_and_lock_changes_fail(self):
        self.file.symlink_to(self.root / "elsewhere")
        with self.assertRaisesRegex(ValueError, "link"):
            self.finish()
        self.lockfile.write_text("{}")
        with self.assertRaisesRegex(ValueError, "lock"):
            self.finish()

    def test_holdout_tails_stay_out_of_training(self):
        blocks = [
            ([1, 2, 3], False),
            ([4], True),
            ([5, 6, 7], True),
            ([8, 9, 10], True),
            ([11], True),
        ]
        it = iter((np.asarray(x, dtype="<u2"), end) for x, end in blocks)
        first, second = replay.split_shards(it, [2, 2], holdout=2)
        self.assertEqual(first["validation"].tolist(), [1, 2])
        self.assertEqual(first["test"].tolist(), [5, 6])
        self.assertEqual(first["train"].tolist(), [8, 9])
        self.assertEqual(second["train"].tolist(), [10, 11])
        self.assertEqual(set(second), {"train"})

    def test_dedup_across_batches_and_document_end(self):
        original = {"prompt": "Hello  world " * 2000, "answer": 0}
        modified = {"prompt": "hello world " * 2000, "answer": 0}
        seen = set()
        chunks = list(replay.documents([original, {"prompt": "ok", "answer": 0}], seen))
        self.assertEqual([end for _, end in chunks], [False, True])
        self.assertTrue(chunks[-1][0].endswith("Answer: 0"))
        self.assertEqual(list(replay.documents([modified], seen)), [])
        self.assertEqual(sum(replay.CUTOFFS), 10**10)

    def test_published_snapshot_can_be_checked_offline(self):
        snap = json.loads(audit.LATEST.read_text())
        bundle = json.loads(checks.LOG.read_text())
        audit.validate(snap)
        self.assertEqual(bundle["snapshot_sha256"], audit.hash_file(audit.LATEST))
        plan = json.loads(audit.PLAN.read_text())
        self.assertEqual(checks.review(bundle, snap, plan)["files"], 96)
        with self.assertRaisesRegex(ValueError, "checksum"):
            checks.review(
                {**bundle, "replay": dict(bundle["replay"], match="0" * 64)}, snap, plan
            )
        altered = json.loads(audit.LATEST.read_text())
        altered["rows"][-1]["train"] += 1
        with self.assertRaises(ValueError):
            audit.validate(altered)


if __name__ == "__main__":
    unittest.main()
