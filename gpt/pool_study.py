"""Read the 99 sealed training shards once and test every possible 29-token start."""

import argparse
import json
import os
import platform
import subprocess
import sys
import tempfile
import time
import zlib
from datetime import UTC, datetime
from pathlib import Path

from .context_inputs import INDEX, LIBRARY, checked, sha
from .context_scan import SOURCES, require
from .pool_queries import (
    CONFIG,
    DECISIONS,
    PRIOR,
    build_query,
    describe,
    documents,
    frame,
    plan,
    unpack_hits,
)
from .source_pins import pin_sources

ROOT = Path("runs/pool-screen-001")
RUST = Path("rust/examples/pool_scan.rs")
FILES = [
    CONFIG,
    DECISIONS,
    PRIOR,
    INDEX,
    RUST,
    Path("POOL_SCREEN.md"),
    *(
        Path("gpt") / (s + ".py")
        for s in (
            "__init__",
            "context_scan",
            "context_inputs",
            "pool_queries",
            "pool_scan",
            "pool_study",
            "source_pins",
        )
    ),
]


def dump(obj):
    return json.dumps(obj, allow_nan=False, separators=(",", ":")) + "\n"


def stamp():
    return datetime.now(UTC).isoformat(timespec="seconds")


def schedule(cfg):
    for block in range(-cfg["warmup"], cfg["repetitions"]):
        for slot, order in enumerate((0, 1, 3, 2)):
            yield block, slot, cfg["methods"][(block + order) % 4]


def full_order(cfg):
    for j, src in enumerate(SOURCES):
        for i in range(cfg["groups"]):
            methods = cfg["full"][:: (-1 if (j + i) % 2 else 1)]
            yield src, i, methods


def read_group(root, row):
    import numpy as np

    folder = root / "packed/forge" / ("{:03d}-{}".format(row["index"], row["source"]))
    file = folder / "train.bin"
    require(
        not folder.is_symlink() and not file.is_symlink() and file.is_file(),
        "Missing regular shard",
    )
    data = checked(file, row["sha256"]["train"])
    require(
        len(data) == 2 * row["train"] and np.frombuffer(data, "<u2").max() <= 40477,
        "Changed training bytes",
    )
    return data


def worker(root, method, slug, payload, nkeys, sizes):
    engine, mode = method.split("-")
    command = (
        [sys.executable, "-SB", "-m", "gpt.pool_scan"]
        if engine == "python"
        else [str(root / "pool-scan")]
    )
    path = root / "private" / (slug + ".pairs")
    log = root / "logs" / (slug + ".txt")
    load = os.getloadavg()
    with log.open("xb") as f:
        start = time.perf_counter_ns()
        with subprocess.Popen(
            [*command, mode, root / "private" / "queries.bin", payload, path], stdout=f
        ) as proc:
            _, status, usage = os.wait4(proc.pid, 0)
            proc.returncode = os.waitstatus_to_exitcode(status)
        wall = time.perf_counter_ns() - start
    require(proc.returncode == 0, "Worker failed: " + slug)
    line = log.read_bytes()
    init, scan, keys, anchors, streams, count = map(int, line.split())
    require(
        keys == nkeys
        and (anchors > 0) == (mode == "anchored")
        and streams == len(sizes)
        and init > 0
        and scan > 0
        and init + scan <= wall,
        "Worker header changed",
    )
    data = path.read_bytes()
    pairs = unpack_hits(data, sizes, nkeys)
    require(sum(map(len, pairs)) == count, "Wrong hit count")
    stats = dict(
        method=method,
        keys=keys,
        anchors=anchors,
        streams=streams,
        hits=count,
        index_ns=init,
        scan_ns=scan,
        wall_ns=wall,
        peak_bytes=usage.ru_maxrss * (1 if sys.platform == "darwin" else 1024),
        user_s=usage.ru_utime,
        system_s=usage.ru_stime,
        load=list(load),
        log_sha256=sha(line),
        result_sha256=sha(data),
    )
    return stats, path, data, pairs


def record(root, group, obs):
    with (root / (group + ".jsonl")).open("a") as out:
        out.write(dump(obs))


def compare_payload(root, file, slug, dims, nkeys, jobs):
    """Protect diagnostics on mismatch. Compact identical, private ordered pairs after verification."""
    first = None
    for method, extra in jobs:
        name = f"{slug}-{method}"
        if "block" in extra:
            name = f"{slug}-{extra['block']}-{extra['slot']}-{method}"
        stats, path, raw, pairs = worker(root, method, name, file, nkeys, dims)
        record(root, "observations", dict(**extra, **stats))
        if first is None:
            first = raw
            packed = zlib.compress(raw, level=3)
            with (root / "private" / (slug + ".pairs.z")).open("xb") as dst:
                dst.write(packed)
        else:
            require(raw == first, "Pair mismatch at " + name)
        # Keep one lossless copy of verified output, plus every worker's clock and digest.
        path.unlink()
    return pairs


def measure(root, base, library):
    import numpy as np

    began = stamp()
    run_start = time.perf_counter_ns()
    cfg, prior, decisions, table = plan()
    revision, pins = pin_sources(FILES)
    require(
        root.resolve().is_relative_to(Path("runs").resolve()) and not root.is_symlink(),
        "Use a private runs directory",
    )
    root.mkdir(mode=0o700, parents=True)
    (root / "private").mkdir(mode=0o700)
    (root / "logs").mkdir()
    keys, shapes, ordinals, protected = build_query(base, library)
    nkeys = len(protected)
    (root / "private" / "queries.bin").write_bytes(keys)
    binary = root / "pool-scan"
    flags = ["--edition=2021", "-O"]
    subprocess.run(["rustc", *flags, RUST, "-o", binary], check=True)
    cpu = platform.processor()
    if sys.platform == "darwin":
        cpu = subprocess.check_output(
            ["sysctl", "-n", "machdep.cpu.brand_string"], text=True
        ).strip()
    meta = dict(
        began=began,
        settings=cfg,
        git_revision=revision,
        sources=pins,
        processor=cpu,
        platform=sys.platform,
        architecture=platform.machine(),
        python=platform.python_version(),
        rust=subprocess.check_output(["rustc", "--version"], text=True).strip(),
        flags=flags,
        numpy=np.__version__,
        binary_sha256=sha(binary.read_bytes()),
        query_sha256=sha(keys),
        query_rows=shapes,
        occurrences=len(ordinals),
        unique=nkeys,
        protected=int(protected.sum()),
        tokenizer_sha256=prior["tokenizer"],
        previous_payload_sha256=decisions["input_sha256"],
    )
    (root / "metadata.json").write_text(dump(meta))
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        path = Path(tmp) / "input.bin"
        prefix = {src: read_group(library, table[src, 0]) for src in SOURCES}
        sizes = [len(v) // 2 for v in prefix.values()]
        path.write_bytes(frame(prefix.values()))
        jobs = (
            (m, dict(phase="prefix", block=b, slot=slot))
            for b, slot, m in schedule(cfg)
        )
        print("Comparing every prefix decision", flush=True)
        first = compare_payload(root, path, "prefix", sizes, nkeys, jobs)
        for src, i, methods in full_order(cfg):
            if not i:
                previous = b""
                offset = 0
                ends = []
                sites = []
            tag = f"{src}-{i:03}"
            print("Checking", tag, flush=True)
            data = prefix[src] if not i else read_group(library, table[src, i])
            stops = np.flatnonzero(np.frombuffer(data, "<u2") == prior["delimiter"])
            ends.append(stops + offset)
            carry = len(previous) // 2
            material = previous + data
            path.write_bytes(frame([material]))
            jobs = (
                (m, dict(phase="pool", source=src, index=i, slot=slot))
                for slot, m in enumerate(methods)
            )
            (pairs,) = compare_payload(
                root, path, tag, [len(material) // 2], nkeys, jobs
            )
            if i == 0:
                require(
                    np.array_equal(pairs, first[SOURCES.index(src)]),
                    "Different prefix pairs",
                )
            result, locations = describe(pairs, ordinals, protected, offset, carry)
            sites.append(locations)
            record(root, "matches", dict(source=src, index=i, **result))
            previous = data[-2 * cfg["carry"] :]
            offset += len(data) // 2
            if i == cfg["groups"] - 1:
                summary, excluded = documents(
                    np.concatenate(ends), np.concatenate(sites), offset
                )
                (root / "private" / (src + ".excluded.bin")).write_bytes(excluded)
                record(root, "fragments", dict(source=src, **summary))
    end = dict(ended=stamp(), elapsed_ns=time.perf_counter_ns() - run_start)
    (root / "complete.json").write_text(dump(end))
    print("Verified all 99 shards", end, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT)
    parser.add_argument("--base", type=Path, default=Path("runs/moment-001"))
    parser.add_argument("--library", type=Path, default=LIBRARY)
    args = parser.parse_args()
    measure(args.output, args.base, args.library)
