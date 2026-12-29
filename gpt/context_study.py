"""Measure direct and rolling overlap screening on exactly the same private bytes."""

import argparse
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

from .context_inputs import CONFIG, INDEX, checked, collect, settings, sha
from .context_scan import SOURCES, require
from .source_pins import pin_sources

RUST = Path("rust/examples/context_scan.rs")
FILES = [
    CONFIG,
    INDEX,
    RUST,
    Path("CONTEXT_SCREEN.md"),
    *(
        Path(f"gpt/{name}.py")
        for name in (
            "__init__",
            "context_inputs",
            "context_scan",
            "context_study",
            "source_pins",
        )
    ),
]
RUN = Path("runs/context-screen-001")
MODES = ("python-direct", "rust-direct", "rust-rolling", "python-rolling")


def dump(value):
    return json.dumps(value, separators=(",", ":"), allow_nan=False) + "\n"


def schedule(cfg):
    """Balance order across blocks of four, including both reversal directions."""
    methods = cfg["methods"]
    require(
        tuple(methods) == MODES and cfg["warmup"] == 2 and cfg["repetitions"] == 20,
        "Bad schedule",
    )
    for block in range(-cfg["warmup"], cfg["repetitions"]):
        for slot, offset in enumerate((0, 1, 3, 2)):
            yield block, slot, methods[(offset + block) % 4]


def parse(raw, manifest):
    lines = raw.decode("ascii").splitlines()
    require(len(lines) == len(SOURCES) + 1, "Incomplete output")
    ns, n = map(int, lines[0].split())
    require(n == manifest["index_size"] and ns > 0, "Invalid index")
    result = {"index_ns": ns, "scan_ns": {}, "hashes": {}}
    for key, line in zip(SOURCES, lines[1:], strict=True):
        elapsed, masks = line.split()
        data = bytes.fromhex(masks) if masks != "-" else b""
        digest = sha(data)
        require(
            int(elapsed) > 0 and digest == manifest["sources"][key]["mask_sha256"],
            "Different decisions: " + key,
        )
        result["scan_ns"][key] = int(elapsed)
        result["hashes"][key] = digest
    return result


def worker(cmd, log, manifest):
    """Use per-child resource values, including startup and writing all decisions."""
    with log.open("xb") as stream:
        started = time.perf_counter_ns()
        with subprocess.Popen(cmd, stdout=stream) as child:
            _, status, usage = os.wait4(child.pid, 0)
            child.returncode = os.waitstatus_to_exitcode(status)
        elapsed = time.perf_counter_ns() - started
        require(child.returncode == 0, f"Worker failed: {log.name}")
    raw = log.read_bytes()
    rss = usage.ru_maxrss * (1 if sys.platform == "darwin" else 1024)
    return dict(
        **parse(raw, manifest),
        wall_ns=elapsed,
        peak_bytes=rss,
        user_s=usage.ru_utime,
        system_s=usage.ru_stime,
        log_sha256=sha(raw),
    )


def prepare(root, base):
    revision, pins = pin_sources(FILES)
    cfg = settings()
    root.mkdir(parents=True)
    before = time.perf_counter_ns()
    payload, manifest = collect(cfg, base)
    prep = time.perf_counter_ns() - before
    (root / "private.bin").write_bytes(payload)
    (root / "decisions.json").write_text(dump(manifest))
    binary = root / "context-scan"
    options = ["--edition=2021", "-O"]
    subprocess.run(["rustc", *options, RUST, "-o", binary], check=True)
    processor = platform.processor()
    if sys.platform == "darwin":
        processor = subprocess.check_output(
            ["sysctl", "-n", "machdep.cpu.brand_string"], text=True
        ).strip()
    meta = dict(
        settings=cfg,
        git_revision=revision,
        sources=pins,
        preparation_ns=prep,
        rust=subprocess.check_output(["rustc", "--version"], text=True).strip(),
        rust_flags=options,
        rust_binary_sha256=sha(binary.read_bytes()),
        system=platform.system(),
        release=platform.release(),
        machine=platform.machine(),
        processor=processor,
        python=platform.python_version(),
        workers=1,
        start_load=list(os.getloadavg()),
        input_sha256=sha(payload),
        decisions_sha256=sha((root / "decisions.json").read_bytes()),
    )
    (root / "metadata.json").write_text(dump(meta))
    print(
        "Pinned",
        revision,
        len(payload),
        "private bytes",
        manifest["index_size"],
        "keys",
        flush=True,
    )


def run(root):
    meta = json.loads((root / "metadata.json").read_bytes())
    require(
        meta["settings"] == settings() and platform.python_version() == meta["python"],
        "Environment or settings changed",
    )
    for name, expected in meta["sources"].items():
        checked(Path(name), expected)
    manifest = json.loads(checked(root / "decisions.json", meta["decisions_sha256"]))
    binary = root / "context-scan"
    checked(binary, meta["rust_binary_sha256"])
    private = root / "private.bin"
    checked(private, meta["input_sha256"])
    with (root / "observations.jsonl").open("x") as out:
        started = time.perf_counter()
        for i, (block, slot, key) in enumerate(schedule(meta["settings"])):
            engine, mode = key.split("-")
            cmd = (
                [sys.executable, "-S", "-B", "-m", "gpt.context_scan"]
                if engine == "python"
                else [binary]
            )
            log = root / f"trial-{i:03}.log"
            estimate = os.getloadavg()[0]
            metrics = worker([*cmd, mode, private], log, manifest)
            entry = dict(
                index=i,
                block=block,
                slot=slot,
                method=key,
                warmup=block < 0,
                load1=estimate,
                **metrics,
            )
            out.write(dump(entry))
            out.flush()
            if slot == 3:
                print(
                    "Verified block",
                    block,
                    "elapsed",
                    round(time.perf_counter() - started, 2),
                    "s",
                    flush=True,
                )
    checked(private, meta["input_sha256"])
    checked(binary, meta["rust_binary_sha256"])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, default=RUN)
    p.add_argument("--base", type=Path, default=Path("runs/moment-001"))
    p.add_argument("--mode", choices=["prepare", "run", "all"], default="all")
    args = p.parse_args()
    if args.mode in ("prepare", "all"):
        prepare(args.output, args.base)
    if args.mode in ("run", "all"):
        run(args.output)


if __name__ == "__main__":
    main()
