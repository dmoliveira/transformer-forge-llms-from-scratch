"""Publish counts, hashes and clocks. Replay from public ranges or verify the private data."""

import argparse
import csv
import importlib.util
import io
import json
import math
import re
from collections import Counter
from pathlib import Path

from .context_inputs import (
    CONFIG,
    INDEX,
    centered,
    checked,
    collect,
    locations,
    ranges,
    retained,
    settings,
    sha,
)
from .context_scan import GROUPS, SOURCES, STRIDE, WIDTH, WINDOW, require
from .context_study import FILES, MODES, RUN, parse, schedule

SITE = Path("docs/studies/context-screen-001")
BASE = Path("runs/moment-001")
STAGES = (*GROUPS, "other_selected", "over_cap", "kept")
MATCHUPS = (
    ("python-direct", "python-rolling"),
    ("rust-direct", "rust-rolling"),
    ("python-direct", "rust-direct"),
    ("python-rolling", "rust-rolling"),
)
ASSETS = ("metadata.json", "decisions.json", "observations.jsonl")


def valid_digest(value):
    return isinstance(value, str) and bool(re.fullmatch("[0-9a-f]{64}", value))


def check_decisions(manifest, cfg):
    """Reconstruct every mask and sampling decision whose evidence is public."""
    pins = {
        r["source"]: r["sha256"]
        for r in json.loads(checked(INDEX, cfg["packed_index"]))["rows"]
        if r["index"] == cfg["index"]
    }
    require(
        tuple(manifest["sources"]) == SOURCES and tuple(manifest["groups"]) == GROUPS,
        "Source or exposure order changed",
    )
    require(
        [r["rows"] for r in manifest["groups"].values()][:3] == [1152, 192, 576],
        "Different earlier panels",
    )
    require(
        0
        < manifest["index_size"]
        <= sum(r["spans"] for r in manifest["groups"].values()),
        "Index size",
    )
    seen = set()
    stats = {}
    for source, info in manifest["sources"].items():
        require(
            info["pins"]
            == {split: pins[source][split] for split in ("validation", "test")},
            "Holdout pins differ",
        )
        bounds = info["bounds"]
        previous = -1
        for a, b in bounds:
            require(previous < a < b <= cfg["split_length"], "Invalid record bounds")
            previous = b
        masks = bytearray()
        offsets = list(locations(bounds))
        for a, b, mask in info["ranges"]:
            require(
                0 <= a < b <= cfg["split_length"]
                and type(mask) is int
                and 0 <= mask < 16,
                "Bad overlap interval",
            )
            require(
                offsets[len(masks) : len(masks) + (b - a)] == list(range(a, b)),
                "Interval omitted or repeated",
            )
            masks.extend(bytes([mask]) * (b - a))
        require(
            ranges(bounds, masks) == info["ranges"]
            and sha(masks) == info["mask_sha256"],
            "Mask checksum mismatch",
        )
        flags = dict(zip(offsets, masks, strict=True))
        exposed = Counter()
        records = set()
        chosen = 0
        order = centered(source, bounds)
        for row, (record, start) in zip(info["centered"], order, strict=True):
            mask = flags[start]
            require(
                (row["record"], row["start"], row["mask"]) == (record, start, mask),
                "Different candidate or exposure",
            )
            kind = row["decision"]
            if mask:
                require(
                    kind == GROUPS[(mask & -mask).bit_length() - 1],
                    "Wrong first exposure",
                )
            elif kind == "other_selected":
                require(row["overlap_with"] in seen, "Unknown earlier window")
            elif chosen == cfg["cap"]:
                require(kind == "over_cap", "Over cap")
            else:
                require(
                    kind == "kept" and valid_digest(row["sha256"]),
                    "Bad retained digest",
                )
                seen.add(f"{source}/{start}")
                records.add(record)
                chosen += 1
            exposed[kind] += 1
        stats[source] = dict(
            records=len(bounds),
            eligible_records=sum(b - a >= WINDOW for a, b in bounds),
            used_records=len(records),
            starts=len(offsets),
            clear=masks.count(0),
            blocked=len(offsets) - masks.count(0),
            multiple=sum(x.bit_count() > 1 for x in masks),
            **{
                "hits_" + k: sum(bool(m & (1 << i)) for m in masks)
                for i, k in enumerate(GROUPS)
            },
            centered=len(order),
            **{k: exposed[k] for k in STAGES},
            targets=chosen * cfg["targets"],
            direct_lookups=len(offsets) * STRIDE,
            rolling_lookups=sum(
                b - a - WIDTH + 1 for a, b in bounds if b - a >= WINDOW
            ),
        )
    total = {k: sum(r[k] for r in stats.values()) for k in stats[SOURCES[0]]}
    return {"overall": total, **stats}


def spread(xs):
    a = sorted(xs)

    def pct(p):
        i = (len(a) - 1) * p
        return a[int(i)] + (i - int(i)) * (a[math.ceil(i)] - a[int(i)])

    return dict(
        lo=a[0], p50=pct(0.50), p95=pct(0.95), p99=pct(0.99), hi=a[-1], total=sum(a)
    )


def validate(root):
    meta, manifest = [json.loads((root / file).read_bytes()) for file in ASSETS[:2]]
    cfg = settings()
    require(
        meta["settings"] == cfg
        and set(meta["sources"]) == {p.as_posix() for p in FILES},
        "Settings or source list changed",
    )
    checked(CONFIG, meta["sources"][str(CONFIG)])
    require(
        re.fullmatch("[0-9a-f]{40}", meta["git_revision"])
        and valid_digest(meta["rust_binary_sha256"])
        and all(valid_digest(v) for v in meta["sources"].values())
        and meta["workers"] == 1,
        "Invalid provenance",
    )
    checked(root / "decisions.json", meta["decisions_sha256"])
    require(
        valid_digest(manifest["input_sha256"])
        and manifest["input_sha256"] == meta["input_sha256"],
        "Private input checksum mismatch",
    )
    stats = check_decisions(manifest, cfg)
    trials = [json.loads(line) for line in (root / ASSETS[2]).read_bytes().splitlines()]
    expected = {source: r["mask_sha256"] for source, r in manifest["sources"].items()}
    for i, (r, (block, slot, method)) in enumerate(
        zip(trials, schedule(cfg), strict=True)
    ):
        require(
            (r["index"], r["block"], r["slot"], r["method"], r["warmup"])
            == (i, block, slot, method, block < 0),
            "Order mismatch",
        )
        require(
            r["hashes"] == expected and valid_digest(r["log_sha256"]),
            "Worker disagreement",
        )
        require(
            tuple(r["scan_ns"]) == SOURCES
            and min(r["scan_ns"].values()) > 0
            and r["wall_ns"] >= sum(r["scan_ns"].values()) + r["index_ns"] > 0
            and r["index_ns"] > 0
            and r["user_s"] > 0
            and r["system_s"] >= 0
            and r["peak_bytes"] > 0
            and r["load1"] >= 0,
            "Invalid worker measurement",
        )
    return meta, manifest, stats, trials


def summary(trials, stats):
    out = {}
    for k in MODES:
        rows = [r for r in trials if r["method"] == k and not r["warmup"]]

        def scan(x):
            return sum(x["scan_ns"].values()) / 1e6

        out[k] = dict(
            trials=len(rows),
            wall_ms=spread([r["wall_ns"] / 1e6 for r in rows]),
            index_ms=spread([r["index_ns"] / 1e6 for r in rows]),
            scan_ms=spread([scan(r) for r in rows]),
            cpu_ms=spread([(r["user_s"] + r["system_s"]) * 1000 for r in rows]),
            peak_mib=spread([r["peak_bytes"] / 2**20 for r in rows]),
            starts_per_scan_s=spread(
                [stats["overall"]["starts"] * 1000 / scan(r) for r in rows]
            ),
            sources={s: spread([r["scan_ns"][s] / 1e6 for r in rows]) for s in SOURCES},
        )
    return out


def compare(tool, stats, trials):
    spec = importlib.util.spec_from_file_location("evaluate_efficiency", tool)
    evaluator = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(evaluator)

    def tasks(key):
        # One task is one whole source scan in one measured block. No model calls.
        return [
            dict(
                task_id=f"{r['block']}/{src}",
                passed=True,
                turns=1,
                prompt_tokens=0,
                completion_tokens=0,
                cached_prompt_tokens=0,
                session_prompts=[[[0, 0]]],
            )
            for r in trials
            if r["method"] == key and not r["warmup"]
            for src in SOURCES
        ]

    def pair(a, b):
        before, after = tasks(a), tasks(b)
        result = evaluator.compare_results(
            {"baseline": before, "candidate": after}, compact=True
        )
        return dict(
            before=a,
            after=b,
            source_passes=len(before),
            passed=result["passed"],
            flags=result["flags"],
            matched_starts=stats["overall"]["starts"] * len(before) // len(SOURCES),
        )

    return dict(
        tool_sha256=sha(tool.read_bytes()),
        comparisons=[pair(*args) for args in MATCHUPS],
    )


def report(root, stats, trials, eff):
    require(
        valid_digest(eff["tool_sha256"]) and len(eff["comparisons"]) == 4,
        "Unknown efficiency result",
    )
    n = sum(not r["warmup"] for r in trials) // len(MODES)
    for (a, b), comparison in zip(MATCHUPS, eff["comparisons"], strict=True):
        require(
            comparison
            == dict(
                before=a,
                after=b,
                source_passes=n * len(SOURCES),
                passed=True,
                flags=[],
                matched_starts=stats["overall"]["starts"] * n,
            ),
            "Efficiency or pass regression",
        )
    cost = {}
    for label, warm in (("timed", False), ("warmup", True)):
        rows = [r for r in trials if r["warmup"] == warm]
        cost[label] = dict(
            workers=len(rows),
            wall_s=sum(r["wall_ns"] for r in rows) / 1e9,
            cpu_s=sum(r["user_s"] + r["system_s"] for r in rows),
            peak_mib=max(r["peak_bytes"] for r in rows) / 2**20,
            load1=spread([r["load1"] for r in rows]),
            decisions=len(rows) * stats["overall"]["starts"],
        )
    methods = summary(trials, stats)
    pairs = []
    for a, b in MATCHUPS:
        before, after = [
            [r for r in trials if r["method"] == k and not r["warmup"]] for k in (a, b)
        ]

        def paired(fn):
            return spread([fn(y) / fn(x) for x, y in zip(before, after, strict=True)])

        pairs.append(
            dict(
                before=a,
                after=b,
                wall_ratio=paired(lambda x: x["wall_ns"]),
                cpu_ratio=paired(lambda x: x["user_s"] + x["system_s"]),
                scan_ratio=paired(lambda x: sum(x["scan_ns"].values())),
                rss_ratio=paired(lambda x: x["peak_bytes"]),
            )
        )
    return dict(
        study=SITE.name,
        stats=stats,
        cost=cost,
        methods=methods,
        pairs=pairs,
        efficiency=eff,
        files={f: sha((root / f).read_bytes()) for f in ASSETS},
    )


def table(stats):
    buf = io.StringIO()
    writer = csv.DictWriter(
        buf, fieldnames=["source", *stats["overall"]], lineterminator="\n"
    )
    writer.writeheader()
    for key, row in stats.items():
        writer.writerow(dict(source=key, **row))
    return buf.getvalue()


def replay(raw, base, meta, manifest, trials, tool):
    require(tool is not None, "Supply the matched efficiency tool")
    for path, expected in meta["sources"].items():
        checked(Path(path), expected)
    checked(raw / "private.bin", meta["input_sha256"])
    checked(raw / "context-scan", meta["rust_binary_sha256"])
    payload, review = collect(meta["settings"], base)
    require(
        sha(payload) == meta["input_sha256"] and review == manifest,
        "Different private data or selection",
    )
    windows = retained(review)
    require(
        windows.shape
        == (
            sum(
                r["decision"] == "kept"
                for v in review["sources"].values()
                for r in v["centered"]
            ),
            WINDOW,
        ),
        "Different retained windows",
    )
    for r in trials:
        data = checked(raw / f"trial-{r['index']:03}.log", r["log_sha256"])
        require(
            all(r[k] == v for k, v in parse(data, manifest).items()),
            "Worker record changed",
        )
    print(
        "Reverified",
        len(windows),
        "retained windows and",
        len(trials),
        "worker outputs",
    )


def audit(site=SITE, raw=None, base=BASE, tool=None):
    result = json.loads((site / "report.json").read_bytes())
    meta, manifest, stats, trials = validate(site)
    if raw:
        for path in ASSETS:
            require(
                (raw / path).read_bytes() == (site / path).read_bytes(),
                "Archive differs from raw " + path,
            )
        replay(raw, base, meta, manifest, trials, tool)
    matched = compare(tool, stats, trials) if tool else result["efficiency"]
    require(report(site, stats, trials, matched) == result, "Statistics changed")
    require(
        (site / "sources.csv").read_text() == table(stats), "Different source breakdown"
    )
    print(
        len(trials),
        "workers ·",
        stats["overall"]["starts"],
        "starts ·",
        stats["overall"]["kept"],
        "retained ·",
        stats["overall"]["targets"],
        "matched targets",
    )


def export(raw, site, base, tool):
    meta, manifest, stats, trials = validate(raw)
    replay(raw, base, meta, manifest, trials, tool)
    summary = report(raw, stats, trials, compare(tool, stats, trials))
    site.mkdir(parents=True)
    for name in ASSETS:
        (site / name).write_bytes((raw / name).read_bytes())
    (site / "report.json").write_text(
        json.dumps(summary, allow_nan=False, indent=2) + "\n"
    )
    (site / "sources.csv").write_text(table(stats))
    audit(site)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--site", type=Path, default=SITE)
    p.add_argument("--raw", type=Path)
    p.add_argument("--tool", type=Path)
    p.add_argument("--base", type=Path, default=BASE)
    p.add_argument("--export", action="store_true")
    a = p.parse_args()
    if a.export:
        require(a.site != SITE, "Review in runs/ first")
        export(a.raw or RUN, a.site, a.base, a.tool)
    else:
        audit(a.site, a.raw, a.base, a.tool)


if __name__ == "__main__":
    main()
