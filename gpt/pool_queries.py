"""The private search table and document-level exclusion ledger for the expansion."""

import json
import struct
from pathlib import Path

from .context_inputs import CONFIG as PRIOR
from .context_inputs import INDEX, checked, sha
from .context_scan import SOURCES, require, spans, unpack
from .pool_scan import ANCHOR, STEP, WIDTH

CONFIG = Path("configs/pool-screen-001.json")
DECISIONS = Path("docs/studies/context-screen-001/decisions.json")
BANDS = ("fitted", "validation", "main_test", "extra_validation", "extra_test")
PANEL = BANDS[:3] + tuple(f"{k}/{src}" for k in BANDS[3:] for src in SOURCES)
LIMIT = 2**32 - 1


def plan():
    cfg = json.loads(CONFIG.read_bytes())
    require(
        cfg["study"] == "pool-screen-001"
        and cfg["revision"] == 1
        and cfg["previous"] == "context-screen-001"
        and cfg["groups"] == 11
        and cfg["total_train"] == 900_000_000
        and cfg["span"] == WIDTH == 29
        and cfg["window"] == 129
        and cfg["anchor"] == ANCHOR == 14
        and cfg["step"] == STEP == 16
        and cfg["carry"] == WIDTH - 1
        and cfg["prefix_groups"] == [0]
        and cfg["eligible_lengths"] == [33, 129]
        and cfg["quarantine"] == "whole-fragment"
        and cfg["diagnostic"] == BANDS[0]
        and tuple(cfg["protected"]) == BANDS[1:]
        and cfg["methods"]
        == ["python-direct", "rust-direct", "rust-anchored", "python-anchored"]
        and cfg["full"] == ["python-anchored", "rust-anchored"]
        and cfg["warmup"] == 2
        and cfg["repetitions"] == 12,
        "Unsupported scan settings",
    )
    prior = json.loads(checked(PRIOR, cfg["prior_config_sha256"]))
    decisions = json.loads(checked(DECISIONS, cfg["decisions_sha256"]))
    snapshot = json.loads(checked(INDEX, prior["packed_index"]))
    table = {(row["source"], row["index"]): row for row in snapshot["rows"]}
    expected = {(src, i) for src in SOURCES for i in range(cfg["groups"])}
    require(
        set(table) == expected
        and len(snapshot["rows"]) == len(expected)
        and snapshot["tokenizer_sha256"] == prior["tokenizer"]
        and tuple(prior["sources"]) == SOURCES
        and prior["delimiter"] == 40477
        and sum(r["train"] for r in table.values()) == cfg["total_train"],
        "Invalid inventory",
    )
    return cfg, prior, decisions, table


def panel(payload, decisions, delimiter):
    """The old four groups combine all expanded validation files. Recover their boundaries."""
    import numpy as np

    groups = unpack(payload)
    require(sha(payload) == decisions["input_sha256"], "Changed input payload")
    for row in (r for rows in groups for r in rows):
        require(
            np.max(np.frombuffer(row, "<u2")) < delimiter,
            "Unexpected separator in query row",
        )
    # The assigned validation source must be verified using the original files.
    return groups


def layout(groups, validation_by_source):
    require(
        [row for seq in validation_by_source for row in seq] == groups[3],
        "Wrong validation order",
    )
    panels = [*groups[:3], *validation_by_source, *groups[4:]]
    require(len(panels) == len(PANEL), "Missing panels")
    ids = {}
    ordinals = []
    shapes = {}
    protected = set()
    for name, rows in zip(PANEL, panels, strict=True):
        shapes[name] = [len(row) // 2 for row in rows]
        for row in rows:
            for key in spans(row):
                idx = ids.setdefault(key, len(ids))
                ordinals.append(idx)
                if name != "fitted":
                    protected.add(idx)
    return b"".join(ids), shapes, ordinals, protected


def ranges(positions):
    intervals = []
    for i in positions:
        if intervals and intervals[-1][1] == i:
            intervals[-1][1] += 1
        else:
            intervals.append([i, i + 1])
    return intervals


def unpack_hits(raw, lengths, nkeys):
    """Parse ordered pairs. Each member ends with the length of the scanned stream."""
    import numpy as np

    require(len(raw) % 8 == 0 and len(lengths) > 0, "Malformed output")
    all_pairs = np.frombuffer(raw, dtype="<u4").reshape(-1, 2)
    sentinels = np.flatnonzero(all_pairs[:, 0] == LIMIT)
    require(
        len(sentinels) == len(lengths) and int(sentinels[-1]) == len(all_pairs) - 1,
        "Wrong record count",
    )
    result = []
    p = 0
    for end, n in zip(sentinels, lengths, strict=True):
        rows = all_pairs[p:end]
        require(
            int(all_pairs[end, 1]) == n
            and (
                not len(rows)
                or (
                    int(rows[-1, 0]) + WIDTH <= n
                    and int(rows[:, 1].max()) < nkeys
                    and (rows[1:, 0] > rows[:-1, 0]).all()
                )
            ),
            "Invalid or unordered hits",
        )
        result.append(rows)
        p = end + 1
    return result


def describe(pairs, ordinals, protected, offset, prefix):
    """Public ranges refer to query occurrences, never to vocabulary IDs."""
    import numpy as np

    keys = pairs[:, 1]
    seen = np.zeros(len(protected), dtype=bool)
    seen[keys] = True
    cover = ranges(np.flatnonzero(seen[ordinals]).tolist())
    keep = protected[keys]
    sites = pairs[:, 0][keep].astype(np.int64) + offset - prefix
    return dict(
        hits=len(keys),
        unique=int(seen.sum()),
        protected=len(sites),
        across_seam=int((pairs[:, 0] < prefix).sum()),
        protected_across_seam=int((sites < offset).sum()),
        ranges=cover,
    ), sites


def documents(stops, hits, total):
    """Offsets are global within a single source. Omit EOS and empty fragments."""
    import numpy as np

    ends = np.concatenate([np.asarray(stops, dtype=np.int64), [total]])
    starts = np.concatenate([[0], ends[:-1] + 1])
    require(total > 0 and (ends >= starts).all(), "Out-of-order separator")
    matches = np.asarray(hits, dtype=np.int64)
    require(
        not len(matches)
        or (
            matches[0] >= 0
            and matches[-1] + WIDTH <= total
            and (matches[1:] > matches[:-1]).all()
        ),
        "Invalid match start",
    )
    blocked = np.zeros(len(starts), dtype=bool)
    if len(matches):
        slots = ends.searchsorted(matches)
        require(
            (matches + WIDTH <= ends[slots]).all(), "Match crosses a record boundary"
        )
        blocked[slots] = True
    lengths = ends - starts
    valid = lengths > 0
    rejected = (
        np.stack((starts[blocked], ends[blocked]), axis=1).astype("<u4").tobytes()
    )
    result = dict(
        tokens=total,
        delimiters=len(stops),
        fragments=int(valid.sum()),
        withheld=int(blocked.sum()),
        withheld_tokens=int(lengths[blocked].sum()),
        accepted_tokens=int(lengths[~blocked].sum()),
        quarantine_sha256=sha(rejected),
    )
    for w in (33, 129):
        windows = np.maximum(lengths - w + 1, 0)
        result[f"starts_{w}"] = int(windows.sum())
        result[f"accepted_{w}"] = int(windows[~blocked].sum())
    return result, rejected


def build_query(previous, library):
    import numpy as np

    from .context_inputs import chunks, collect

    cfg, prior, decisions, _ = plan()
    payload, manifest = collect(prior, previous, library=library)
    require(decisions == manifest, "Previous context screen no longer reproduces")
    groups = panel(payload, decisions, prior["delimiter"])
    validation = []
    for src in SOURCES:
        pin = decisions["sources"][src]["pins"]["validation"]
        raw = checked(library / "packed/forge" / f"000-{src}" / "validation.bin", pin)
        seq = np.frombuffer(raw, "<u2")
        validation.append(
            [raw[2 * a : 2 * b] for a, b in chunks(seq.tolist(), prior["delimiter"])]
        )
    keys, shapes, ordinals, protected = layout(groups, validation)
    flags = np.zeros(len(keys) // (WIDTH * 2), dtype=bool)
    flags[list(protected)] = True
    return keys, shapes, np.asarray(ordinals, dtype=np.uint32), flags


def frame(rows):
    return b"".join(struct.pack("<I", len(row) // 2) + row for row in rows)
