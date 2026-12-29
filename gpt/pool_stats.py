"""Reconstruct overlap masks for every test start from public ordinal intervals."""

import math
from statistics import mean

from .context_inputs import locations
from .context_scan import SOURCES, require
from .pool_queries import PANEL, ranges
from .pool_scan import WIDTH


def combine(masks):
    """Union half-open intervals without double-counting repeated evidence."""
    result = set()
    for mask in masks:
        for a, b in mask:
            result.update(range(a, b))
    return result


def layout(meta, previous):
    shapes = meta["query_rows"]
    require(
        tuple(shapes) == PANEL
        and [shapes[k] for k in PANEL[:3]] == [[33] * n for n in (1152, 192, 576)],
        "Wrong prior plans",
    )
    fields = {}
    p = 0
    for panel, lengths in shapes.items():
        require(
            lengths and all(type(n) is int and 1 <= n <= 4096 for n in lengths),
            "Wrong shape",
        )
        if panel.startswith("extra_"):
            require(sum(lengths) + len(lengths) - 1 <= 4096, "Fragments exceed file")
        if panel.startswith("extra_test/"):
            source = panel.split("/")[1]
            require(
                lengths == [e - s for s, e in previous["sources"][source]["bounds"]],
                "Wrong test layout",
            )
        rows = []
        for n in lengths:
            q = p + max(0, n - WIDTH + 1)
            rows.append((p, q, n))
            p = q
        fields[panel] = rows
    require(
        p == meta["occurrences"] and 0 < meta["protected"] <= meta["unique"] <= p,
        "Invalid query totals",
    )
    return fields


def panels(fields, matched):
    result = {}
    for k, rows in fields.items():
        used = hits = windows = 0
        for first, end, n in rows:
            count = sum(i in matched for i in range(first, end))
            used += count > 0
            hits += count
            windows += end - first
        result[k] = dict(records=len(rows), affected=used, spans=windows, matched=hits)
    return result


def old_offsets(previous):
    lookup = {}
    for src in SOURCES:
        info = previous["sources"][src]
        old = {i for a, b, m in info["ranges"] if m for i in range(a, b)}
        sample = {row["start"] for row in info["centered"] if row["decision"] == "kept"}
        legal = set(locations(info["bounds"]))
        require(old <= legal and sample <= legal - old, "Invalid earlier starts")
        lookup[src] = (legal, old, sample)
    return lookup


def new_offsets(fields, previous, matched):
    result = {}
    for src in SOURCES:
        info = previous["sources"][src]
        found = set()
        for (a, b, _), (s, e) in zip(
            fields["extra_test/" + src], info["bounds"], strict=True
        ):
            # Each matching span invalidates up to 101 consecutive starts within this fragment.
            if e - s < 129:
                continue
            limit = e - s - 129
            last = -1
            for i in range(a, b):
                if i in matched:
                    begin = max(last + 1, i - a - 100, 0)
                    last = min(limit, i - a)
                    found.update(range(s + begin, s + last + 1))
        result[src] = found
    return result


def screen(old, offsets):
    out = {}
    for src, (legal, prior, sample) in old.items():
        current = offsets[src]
        require(current <= legal, "Unexpected start")
        out[src] = dict(
            legal=len(legal),
            prior=len(prior),
            pool=len(current),
            both=len(current & prior),
            added=len(current - prior),
            clear=len(legal - (prior | current)),
            retained=len(sample),
            affected=len(sample & current),
            survive=len(sample - current),
        )
    out["total"] = {
        k: sum(row[k] for row in out.values()) for k in next(iter(out.values()))
    }
    return out


def overlap(meta, previous, matches, table):
    fields = layout(meta, previous)
    old = old_offsets(previous)
    cfg = meta["settings"]
    trajectory = []
    covered = set()
    tokens = 0
    by_pair = {(row["source"], row["index"]): row for row in matches}
    for i in range(cfg["groups"]):
        covered.update(combine(by_pair[s, i]["ranges"] for s in SOURCES))
        tokens += sum(table[s, i]["train"] for s in SOURCES)
        offsets = new_offsets(fields, previous, covered)
        trajectory.append(
            dict(
                index=i,
                tokens=tokens,
                summary=screen(old, offsets),
                panels=panels(fields, covered),
            )
        )
    total = trajectory[-1]["summary"]["total"]
    require(
        (total["legal"], total["prior"], total["retained"]) == (30534, 1119, 124),
        "Changed previous screen",
    )
    affected = {}
    for src in SOURCES:
        affected[src] = dict(
            train_intervals=ranges(sorted(offsets[src])),
            affected_retained=sorted(old[src][2] & offsets[src]),
            surviving_retained=sorted(old[src][2] - offsets[src]),
        )
    matrix = {}
    for src in SOURCES:
        hits = combine(by_pair[src, i]["ranges"] for i in range(cfg["groups"]))
        matrix[src] = dict(
            summary=screen(old, new_offsets(fields, previous, hits)),
            panels=panels(fields, hits),
        )
    return dict(trajectory=trajectory, exposure=matrix, decisions=affected)


def stats(values):
    x = sorted(values)

    def q(level):
        rank = (len(x) - 1) * level
        i = math.floor(rank)
        return x[i] + (x[math.ceil(rank)] - x[i]) * (rank - i)

    return dict(
        n=len(x),
        mean=mean(x),
        min=x[0],
        p50=q(0.5),
        p95=q(0.95),
        p99=q(0.99),
        max=x[-1],
    )


def measures(r):
    return dict(
        wall_ms=r["wall_ns"] / 1e6,
        cpu_ms=(r["user_s"] + r["system_s"]) * 1e3,
        index_ms=r["index_ns"] / 1e6,
        scan_ms=r["scan_ns"] / 1e6,
        peak_mib=r["peak_bytes"] / 2**20,
    )


def clocks(rows):
    values = [measures(r) for r in rows]
    return {k: stats([x[k] for x in values]) for k in values[0]}


def total(rows):
    values = [measures(r) for r in rows]
    result = {k: sum(v[k] for v in values) for k in values[0]}
    result["peak_mib"] = max(v["peak_mib"] for v in values)
    return dict(workers=len(values), **result)


def timings(cfg, rows):
    prefix = [r for r in rows if r["phase"] == "prefix"]
    timed = [r for r in prefix if r["block"] >= 0]
    full = [r for r in rows if r["phase"] == "pool"]
    ref = {(r["block"], r["method"]): measures(r) for r in timed}
    ratios = {}
    pairs = [
        ("python-direct", "python-anchored"),
        ("rust-direct", "rust-anchored"),
        ("python-direct", "rust-direct"),
        ("python-anchored", "rust-anchored"),
    ]
    for a, b in pairs:
        cols = {}
        for k in measures(timed[0]):
            factors = [ref[i, a][k] / ref[i, b][k] for i in range(cfg["repetitions"])]
            cols[k] = dict(
                **stats(factors),
                faster=sum(x > 1 for x in factors),
                slower=sum(x < 1 for x in factors),
            )
        ratios[a + "/" + b] = cols
    return dict(
        all_workers=total(rows),
        warmups=total([r for r in prefix if r["block"] < 0]),
        paired=ratios,
        prefix={
            method: clocks([r for r in timed if r["method"] == method])
            for method in cfg["methods"]
        },
        full={m: total([r for r in full if r["method"] == m]) for m in cfg["full"]},
        by_source={
            s: {
                m: total([r for r in full if r["method"] == m and r["source"] == s])
                for m in cfg["full"]
            }
            for s in SOURCES
        },
    )
