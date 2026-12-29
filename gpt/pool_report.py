"""Validate both sides of the pool screen. Public replay needs no training text or packages."""

import argparse
import csv
import importlib.util
import io
import json
import math
import re
import zlib
from pathlib import Path

from .context_inputs import LIBRARY, checked, sha
from .context_report import check_decisions, valid_digest
from .context_scan import SOURCES, require
from .pool_queries import build_query, describe, documents, plan, unpack_hits
from .pool_stats import combine, layout, overlap, timings
from .pool_study import FILES, full_order, read_group, schedule

SITE = Path("docs/studies/pool-screen-001")
ARTIFACTS = (
    "metadata.json",
    "observations.jsonl",
    "matches.jsonl",
    "fragments.jsonl",
    "complete.json",
)


def read_rows(path):
    return [json.loads(line) for line in path.read_bytes().splitlines()]


def check_logs(cfg, meta, rows, matches, table):
    cmds = [
        dict(phase="prefix", block=b, slot=j, method=m) for b, j, m in schedule(cfg)
    ]
    cmds.extend(
        dict(phase="pool", source=s, index=i, slot=j, method=m)
        for s, i, methods in full_order(cfg)
        for j, m in enumerate(methods)
    )
    require(len(cmds) == len(rows) == 254 and len(matches) == 99, "Incomplete workers")
    by_group = {}
    nanchors = None
    for record, job in zip(rows, cmds, strict=True):
        require({k: record[k] for k in job} == job, "Unbalanced order")
        batch = record["phase"] == "prefix"
        key = ("prefix", 0) if batch else (record["source"], record["index"])
        require(
            record["keys"] == meta["unique"]
            and record["streams"] == (9 if batch else 1)
            and all(valid_digest(record[k]) for k in ("log_sha256", "result_sha256"))
            and all(
                type(record[k]) is int and record[k] > 0
                for k in ("peak_bytes", "index_ns", "scan_ns", "wall_ns")
            )
            and all(
                math.isfinite(x) and x >= 0
                for x in [record["user_s"], record["system_s"], *record["load"]]
            )
            and record["user_s"] + record["system_s"] > 0
            and record["wall_ns"] >= record["index_ns"] + record["scan_ns"],
            "Invalid clock",
        )
        if record["method"].endswith("direct"):
            require(record["anchors"] == 0, "Direct anchor table")
        else:
            if nanchors is None:
                nanchors = record["anchors"]
            require(0 < nanchors == record["anchors"], "Changing anchors")
        value = record["result_sha256"], record["hits"]
        require(
            by_group.setdefault(key, value) == value, "Pair digest or count mismatch"
        )
    require(
        by_group[("prefix", 0)][1] == sum(by_group[(s, 0)][1] for s in SOURCES),
        "Prefix hit counts changed",
    )
    for rec, (src, i, _) in zip(matches, full_order(cfg), strict=True):
        require((src, i) == (rec["source"], rec["index"]), "Wrong shard")
        lim = table[src, i]["train"]
        require(
            0 <= rec["protected"] <= rec["hits"] == by_group[src, i][1] <= lim
            and 0 <= rec["unique"] <= min(rec["hits"], meta["unique"])
            and 0
            <= rec["protected_across_seam"]
            <= min(rec["protected"], rec["across_seam"])
            and rec["across_seam"] <= min(rec["hits"], 28 if i else 0),
            "Invalid hit count",
        )
        cursor = -1
        for a, b in rec["ranges"]:
            require(
                type(a) is int
                and type(b) is int
                and cursor < a < b <= meta["occurrences"],
                "Overlapping, unordered or adjacent matched intervals",
            )
            cursor = b
        n = sum(b - a for a, b in rec["ranges"])
        require(
            rec["unique"] <= n and bool(rec["unique"]) == bool(n) == bool(rec["hits"]),
            "Missing evidence",
        )


def check_fragments(fragments, matches, table, first_protected):
    require(len(fragments) == 9, "Missing training source")
    for src, rec in zip(SOURCES, fragments, strict=True):
        n = sum(t["train"] for (s, i), t in table.items() if s == src)
        group = [r for r in matches if r["source"] == src]
        for r in group:
            require(
                any(b > first_protected for _, b in r["ranges"])
                == bool(r["protected"]),
                "Protected status inconsistent with query ranges",
            )
        num = sum(r["protected"] for r in group)
        require(
            src == rec["source"]
            and n
            == rec["tokens"]
            == rec["delimiters"] + rec["accepted_tokens"] + rec["withheld_tokens"]
            and all(
                type(v) is int and v >= 0
                for k, v in rec.items()
                if k not in ("source", "quarantine_sha256")
            )
            and 0 < rec["fragments"] <= rec["delimiters"] + 1
            and valid_digest(rec["quarantine_sha256"])
            and 0 <= rec["withheld"] <= min(num, rec["fragments"])
            and bool(num) == bool(rec["withheld"]) == bool(rec["withheld_tokens"])
            and num + 28 * rec["withheld"] <= rec["withheld_tokens"]
            and rec["accepted_129"] <= rec["accepted_33"] <= rec["accepted_tokens"]
            and rec["starts_129"] <= rec["starts_33"] <= n,
            "Fragment reconciliation failed",
        )
        for w in (33, 129):
            require(
                rec[f"accepted_{w}"] <= rec[f"starts_{w}"]
                and rec[f"starts_{w}"] - rec[f"accepted_{w}"] <= rec["withheld_tokens"],
                "Wrong exclusion cost",
            )


def validate(root):
    cfg, prior, previous, table = plan()
    check_decisions(previous, prior)
    meta = json.loads((root / "metadata.json").read_bytes())
    require(
        meta["settings"] == cfg
        and set(meta["sources"]) == set(map(str, FILES))
        and all(valid_digest(v) for v in meta["sources"].values())
        and all(valid_digest(meta[k]) for k in ("binary_sha256", "query_sha256"))
        and re.fullmatch("[a-f0-9]{40}", meta["git_revision"])
        and meta["tokenizer_sha256"] == prior["tokenizer"]
        and meta["previous_payload_sha256"] == previous["input_sha256"],
        "Incorrect source pins",
    )
    fields = layout(meta, previous)
    complete = json.loads((root / "complete.json").read_bytes())
    rows, matches, fragments = [read_rows(root / k) for k in ARTIFACTS[1:4]]
    check_logs(cfg, meta, rows, matches, table)
    check_fragments(fragments, matches, table, fields["validation"][0][0])
    require(
        sum(r["wall_ns"] for r in rows) <= complete["elapsed_ns"],
        "Workers longer than total",
    )
    return meta, rows, matches, fragments, complete


def ordered_matches(raw, training, keys):
    """Verify every reported 29-token equality in bounded batches, independent of the index."""
    import numpy as np
    from numpy.lib.stride_tricks import sliding_window_view

    blocks = sliding_window_view(np.frombuffer(training, "<u2"), 29)
    query = np.frombuffer(keys, "<u2").reshape(-1, 29)
    for first in range(0, len(raw), 16384):
        subset = raw[first : first + 16384]
        require(
            np.array_equal(blocks[subset[:, 0]], query[subset[:, 1]]),
            "Wrong exact match",
        )


def replay(root, base, library, content):
    import numpy as np

    meta, rows, matches, fragments, complete = content
    cfg, prior, _, table = plan()
    for path, pin in meta["sources"].items():
        checked(Path(path), pin)
    checked(root / "pool-scan", meta["binary_sha256"])
    keys, shapes, ordinals, protected = build_query(base, library)
    require(
        keys == checked(root / "private/queries.bin", meta["query_sha256"])
        and shapes == meta["query_rows"]
        and len(ordinals) == meta["occurrences"]
        and int(protected.sum()) == meta["protected"]
        and len(protected) == meta["unique"],
        "Different search table",
    )
    digests = {}
    for rec in rows:
        if rec["phase"] == "prefix":
            slug = "prefix"
            log = f"{slug}-{rec['block']}-{rec['slot']}-{rec['method']}"
        else:
            slug = f"{rec['source']}-{rec['index']:03}"
            log = slug + "-" + rec["method"]
        data = checked(root / "logs" / (log + ".txt"), rec["log_sha256"])
        require(
            list(map(int, data.split()))
            == [
                rec[k]
                for k in ("index_ns", "scan_ns", "keys", "anchors", "streams", "hits")
            ],
            "Different worker log",
        )
        digests[slug] = rec["result_sha256"]

    def output(tag, lengths):
        raw = zlib.decompress((root / "private" / (tag + ".pairs.z")).read_bytes())
        require(sha(raw) == digests[tag], "Different pair list")
        return unpack_hits(raw, lengths, len(protected))

    prefix = output("prefix", [table[s, 0]["train"] for s in SOURCES])
    for rec in matches:
        src = rec["source"]
        i = rec["index"]
        if not i:
            print("Checking exact matches in", src, flush=True)
            carry = b""
            offset = 0
            ends = []
            sites = []
        data = read_group(library, table[src, i])
        seq = carry + data
        (pairs,) = output(f"{src}-{i:03}", [len(seq) // 2])
        ordered_matches(pairs, seq, keys)
        if not i:
            require(
                np.array_equal(pairs, prefix[SOURCES.index(src)]),
                "Different direct result",
            )
        result, hits = describe(pairs, ordinals, protected, offset, len(carry) // 2)
        require(dict(source=src, index=i, **result) == rec, "Changed ordinal intervals")
        sites.append(hits)
        ends.append(
            np.flatnonzero(np.frombuffer(data, "<u2") == prior["delimiter"]) + offset
        )
        offset += len(data) // 2
        carry = data[-2 * cfg["carry"] :]
        if i == cfg["groups"] - 1:
            summary, rejected = documents(
                np.concatenate(ends), np.concatenate(sites), offset
            )
            require(
                dict(source=src, **summary) == fragments[SOURCES.index(src)]
                and rejected
                == (root / "private" / (src + ".excluded.bin")).read_bytes(),
                "Incorrect exclusion list",
            )


def efficiency(tool, rows):
    spec = importlib.util.spec_from_file_location("evaluate_efficiency", tool)
    evaluator = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(evaluator)

    def tasks(phase, method):
        return [
            dict(
                task_id=f"{r['block']}"
                if phase == "prefix"
                else f"{r['source']}/{r['index']}",
                passed=True,
                turns=1,
                prompt_tokens=0,
                completion_tokens=0,
                cached_prompt_tokens=0,
                session_prompts=[[[0, 0]]],
            )
            for r in rows
            if r["phase"] == phase and r["method"] == method and r.get("block", 0) >= 0
        ]

    comparisons = []
    for phase, a, b in (
        ("prefix", "python-direct", "python-anchored"),
        ("prefix", "rust-direct", "rust-anchored"),
        ("prefix", "python-direct", "rust-direct"),
        ("prefix", "python-anchored", "rust-anchored"),
        ("pool", "python-anchored", "rust-anchored"),
    ):
        left, right = tasks(phase, a), tasks(phase, b)
        result = evaluator.compare_results(
            dict(baseline=left, candidate=right), compact=True
        )
        comparisons.append(
            dict(
                phase=phase,
                before=a,
                after=b,
                passes=len(left),
                passed=result["passed"],
                flags=result["flags"],
            )
        )
    return dict(tool_sha256=sha(tool.read_bytes()), comparisons=comparisons)


def report(root, content, eff):
    meta, rows, matches, fragments, complete = content
    cfg, _, previous, table = plan()
    result = overlap(meta, previous, matches, table)
    totals = {
        k: sum(r[k] for r in fragments)
        for k in fragments[0]
        if k not in ("source", "quarantine_sha256")
    }
    totals.update(
        {
            k: sum(r[k] for r in matches)
            for k in ("hits", "across_seam", "protected", "protected_across_seam")
        }
    )
    totals["distinct_evaluation_positions"] = len(combine(r["ranges"] for r in matches))
    require(
        valid_digest(eff["tool_sha256"]) and len(eff["comparisons"]) == 5,
        "Missing comparisons",
    )
    return dict(
        study=cfg["study"],
        metadata=meta,
        complete=complete,
        efficiency=eff,
        files={k: sha((root / k).read_bytes()) for k in ARTIFACTS},
        totals=totals,
        fragments={r["source"]: r for r in fragments},
        timings=timings(cfg, rows),
        **result,
    )


def table(summary):
    out = io.StringIO()
    writer = csv.writer(out, lineterminator="\n")
    fields = list(summary["fragments"]["books"])[1:]
    measures = list(summary["trajectory"][-1]["summary"]["total"])
    writer.writerow(["source", *fields, *("test_" + k for k in measures)])
    for src in SOURCES:
        train = summary["fragments"][src]
        test = summary["trajectory"][-1]["summary"][src]
        writer.writerow(
            [src, *(train[k] for k in fields), *(test[k] for k in measures)]
        )
    return out.getvalue()


def audit(
    site=SITE,
    raw=None,
    base=Path("runs/moment-001"),
    library=LIBRARY,
    tool=None,
    write=False,
):
    require(not write or (raw and tool), "Private replay and efficiency tool required")
    root = raw if raw else site
    content = validate(root)
    if raw:
        replay(raw, base, library, content)
    if write:
        eff = efficiency(tool, content[1])
        result = report(raw, content, eff)
        site.mkdir(parents=True)
        for name in ARTIFACTS:
            (site / name).write_bytes((raw / name).read_bytes())
        (site / "report.json").write_text(
            json.dumps(result, allow_nan=False, indent=2) + "\n"
        )
        (site / "sources.csv").write_text(table(result))
    public = validate(site)
    if raw:
        require(public == content, "Private and public observations differ")
    result = json.loads((site / "report.json").read_bytes())
    checks = efficiency(tool, public[1]) if tool else result["efficiency"]
    require(
        report(site, public, checks) == result
        and table(result) == (site / "sources.csv").read_text(),
        "Different public counts, source rows or clocks",
    )
    print(
        "Verified 254 workers",
        result["totals"],
        result["trajectory"][-1]["summary"]["total"],
    )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--site", type=Path, default=SITE)
    parser.add_argument("--raw", type=Path)
    parser.add_argument("--library", type=Path, default=LIBRARY)
    parser.add_argument("--base", type=Path, default=Path("runs/moment-001"))
    parser.add_argument("--tool", type=Path)
    parser.add_argument("--write", action="store_true")
    audit(**vars(parser.parse_args()))
