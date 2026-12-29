"""Build a private overlap workload and a bounded selection of long-context windows."""

import hashlib
import json
from pathlib import Path

from .context_scan import (
    GROUPS,
    SOURCES,
    WIDTH,
    WINDOW,
    build,
    pack,
    require,
    rolling,
    spans,
)

INDEX = Path("docs/research/packed.json")
LIBRARY = Path("datasets/extended/forge-10b")
CONFIG = Path("configs/context-screen-001.json")


def sha(data):
    return hashlib.sha256(data).hexdigest()


def checked(path, expected):
    raw = path.read_bytes()
    require(sha(raw) == expected, "Input checksum mismatch: " + path.name)
    return raw


def settings(path=CONFIG):
    cfg = json.loads(path.read_bytes())
    require(
        cfg["span"] == WIDTH
        and cfg["window"] == WINDOW
        and tuple(cfg["exposure"]) == GROUPS
        and tuple(cfg["sources"]) == SOURCES
        and cfg["targets"] == 32
        and cfg["contexts"] == [32, 64, 128]
        and cfg["index"] == 0
        and cfg["split_length"] == 4096
        and cfg["cap"] == 16
        and cfg["order"] == "forge-positions:v1"
        and cfg["delimiter"] == 40477
        and list(cfg["plans"]) == ["73", "137", "211"],
        "Unsupported context screen",
    )
    return cfg


def chunks(seq, eos):
    """Respect EOS. Keep a final unterminated fragment without inferring a source ID."""
    begin = 0
    for i, token in enumerate(seq):
        if token == eos:
            if begin < i:
                yield begin, i
            begin = i + 1
    if begin < len(seq):
        yield begin, len(seq)


def centered(source, bounds):
    choices = []
    for record, (first, end) in enumerate(bounds):
        n = (end - first) // WINDOW
        left = first + (end - first - WINDOW * n) // 2
        for j in range(n):
            start = left + j * WINDOW
            order = sha(f"forge-positions:v1:{source}:{start}".encode())
            choices.append((j, order, record, start))
    return [(record, start) for _, _, record, start in sorted(choices)]


def locations(bounds):
    for first, end in bounds:
        yield from range(first, end - WINDOW + 1)


def select(source, records, bounds, masks, kept, cap=16):
    """First block exposures. Next check earlier retained windows in global order."""
    result = []
    count = 0
    starts = list(locations(bounds))
    require(len(starts) == len(masks), "Wrong number of decisions")
    flags = dict(zip(starts, masks, strict=True))
    for record, start in centered(source, bounds):
        left = start - bounds[record][0]
        window = records[record][2 * left : 2 * (left + WINDOW)]
        require(len(window) == 2 * WINDOW, "Window beyond record")
        keys = set(spans(window))
        mask = flags[start]
        row = dict(record=record, start=start, mask=mask)
        if mask:
            row["decision"] = GROUPS[(mask & -mask).bit_length() - 1]
        elif hits := keys.intersection(kept):
            row["decision"] = "other_selected"
            row["overlap_with"] = min(kept[k] for k in hits)
        elif count >= cap:
            row["decision"] = "over_cap"
        else:
            row.update(decision="kept", sha256=sha(window))
            kept.update({k: f"{source}/{start}" for k in keys})
            count += 1
        result.append(row)
    return result


def ranges(bounds, masks):
    """Record-local maximal runs of equal masks. File offsets are half-open."""
    out = []
    for start, mask in zip(locations(bounds), masks, strict=True):
        if out and out[-1][1] == start and out[-1][2] == mask:
            out[-1][1] += 1
        else:
            out.append([start, start + 1, mask])
    return out


def collect(cfg, base, library=LIBRARY, index=INDEX):
    """Pin the actual prior windows and the shards. Never load a training shard."""
    import numpy as np
    from safetensors.numpy import load

    def rows(payload, name, shape):
        v = load(payload)[name]
        require(
            v.shape == shape
            and v.dtype.kind in "iu"
            and int(v.min()) >= 0
            and int(v.max()) <= cfg["delimiter"],
            "Wrong prior row specification",
        )
        return [x.tobytes() for x in v.astype("<u2").reshape(-1, 33)]

    fits = []
    validation = []
    for seed, pin in cfg["plans"].items():
        data = checked(base / f"plan-{seed}.safetensors", pin)
        fits.extend(rows(data, "train", (48, 8, 33)))
        sample = rows(data, "validation", (192, 33))
        require(not validation or validation == sample, "Changing validation")
        validation = sample
    main = rows(checked(base / "test.safetensors", cfg["test"]), "ids", (576, 33))
    snapshot = json.loads(checked(index, cfg["packed_index"]))
    require(cfg["tokenizer"] == snapshot["tokenizer_sha256"], "Different tokenizer")
    checked(library / "tokenizer.json", cfg["tokenizer"])
    first = [r for r in snapshot["rows"] if r["index"] == 0]
    require(tuple(sorted(r["source"] for r in first)) == SOURCES, "Wrong sources")
    held = []
    test = {}
    bounds = {}
    pins = {}
    for src in SOURCES:
        pins[src] = {}
        record = next(r for r in first if r["source"] == src)
        for split in ("validation", "test"):
            pin = record["sha256"][split]
            pins[src][split] = pin
            raw = checked(
                library / "packed/forge" / ("000-" + src) / (split + ".bin"), pin
            )
            seq = np.frombuffer(raw, dtype="<u2")
            require(
                seq.shape == (4096,) and int(seq.max()) <= cfg["delimiter"],
                "Bad held-out shard",
            )
            fragments = list(chunks(seq.tolist(), cfg["delimiter"]))
            rows_ = [raw[a * 2 : b * 2] for a, b in fragments]
            if split == "validation":
                held.extend(rows_)
            else:
                test[src] = rows_
                bounds[src] = [list(x) for x in fragments]
    groups = [fits, validation, main, held]
    keys = build(groups)
    require(
        not any((m & 7).bit_count() > 1 for m in keys.values()),
        "Earlier splits overlap",
    )
    sites = {}
    kept = {}
    for source in SOURCES:
        data = test[source]
        offsets = bounds[source]
        masks = b"".join(rolling(row, keys) for row in data)
        choices = select(source, data, offsets, masks, kept, cfg["cap"])
        sites[source] = dict(
            pins=pins[source],
            bounds=offsets,
            ranges=ranges(offsets, masks),
            mask_sha256=sha(masks),
            centered=choices,
        )
    payload = pack([*groups, *test.values()])
    counts = {
        name: {
            "rows": len(group),
            "spans": sum(bool(m & (1 << i)) for m in keys.values()),
        }
        for i, (name, group) in enumerate(zip(GROUPS, groups, strict=True))
    }
    manifest = dict(
        input_sha256=sha(payload), groups=counts, index_size=len(keys), sources=sites
    )
    return payload, manifest


def retained(manifest, library=LIBRARY):
    """Recreate a [windows,129] matrix from reviewed offsets for downstream evaluation."""
    import numpy as np

    windows = []
    spans_seen = set()
    for src in SOURCES:
        info = manifest["sources"][src]
        raw = checked(
            library / "packed/forge" / ("000-" + src) / "test.bin", info["pins"]["test"]
        )
        for row in info["centered"]:
            if row["decision"] != "kept":
                continue
            i = row["start"]
            block = raw[i * 2 : (i + WINDOW) * 2]
            require(
                not row["mask"]
                and len(block) == 2 * WINDOW
                and sha(block) == row["sha256"],
                "Retained window changed",
            )
            keys = set(spans(block))
            require(keys.isdisjoint(spans_seen), "Duplicate retained span")
            spans_seen.update(keys)
            windows.append(np.frombuffer(block, dtype="<u2"))
    return np.asarray(windows, dtype="<i8")
