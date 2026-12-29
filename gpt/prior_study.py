"""Time independent Python and Rust reference estimates and predictions on saved margins."""

import argparse
import hashlib
import json
import math
import platform
import subprocess
import sys
from pathlib import Path

from .calibration_data import checked
from .calibration_study import run_worker, seal, sealed
from .contextual import apply, offset
from .prior_data import CONFIG, TEST, digest, inputs, read, reference, test_bank

BINARY = Path("runs/prior-001-tools/prior")
PINS = [
    CONFIG,
    Path("PRIOR_PLAN.md"),
    Path("rust/src/bin/prior.rs"),
    *(
        Path("gpt") / (n + ".py")
        for n in (
            "prior",
            "prior_data",
            "prior_study",
            "contextual",
            "calibration_data",
            "calibration_study",
        )
    ),
]


def serialize(rows):
    return "".join(" ".join(map(repr, v)) + "\n" for v in rows.values())


def verify(rows, records, mode, cfg):
    if len(rows) != len(records):
        raise ValueError("Missing numerical comparison")
    result = {}
    for (name, values), record in zip(rows.items(), records, strict=True):
        expected = (
            [offset(values)] if mode == "fit" else apply(values[1:], values[0], False)
        )
        actual = record["values"]
        error = max(abs(a - b) for a, b in zip(expected, actual, strict=True))
        if error > 1e-12 or any(
            not math.isfinite(b) or (a >= 0) != (b >= 0)
            for a, b in zip(expected, actual, strict=True)
        ):
            raise ValueError("Different reference or answer")
        if (
            len(record["ns"]) != cfg["repetitions"]
            or min(record["ns"]) < 0
            or sum(record["ns"]) <= 0
        ):
            raise ValueError("Incomplete timer")
        result[name] = {"max_abs": error, "ns": record["ns"]}
    return result


def measure(root, mode, rows, binary, cfg):
    source = root / (mode + ".txt")
    raw = serialize(rows)
    if not source.exists():
        with source.open("x") as f:
            f.write(raw)
    if source.read_text() != raw:
        raise ValueError("Changed scores")
    results = {}
    for engine in cfg["engines"][:: (1 if mode == "fit" else -1)]:
        first = (
            [sys.executable, "-S", "-m", "gpt.prior"]
            if engine == "python"
            else [binary]
        )
        command = [*first, mode, source, str(cfg["warmup"]), str(cfg["repetitions"])]
        path = run_worker(
            root, f"{mode}-{engine}", command, {"inputs_sha256": digest(source)}
        )
        records = [json.loads(line) for line in path.read_text().splitlines()]
        results[engine] = verify(rows, records, mode, cfg)
    return results


def fit(root, binary):
    if (
        root.exists()
        or root.is_symlink()
        or not root.resolve().is_relative_to(Path("runs").resolve())
    ):
        raise ValueError("Choose a new private run directory")
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    sources = {}
    for p in PINS:
        sha = hashlib.sha256(
            subprocess.check_output(["git", "show", f"{revision}:{p}"])
        ).hexdigest()
        checked(p, sha)
        sources[str(p)] = sha
    cfg = read(CONFIG)
    meta = {
        "settings": cfg,
        "git_revision": revision,
        "sources": sources,
        "binary_sha256": digest(binary),
        "environment": {
            "cpu": platform.machine(),
            "os": platform.system(),
            "python": platform.python_version(),
            "rust": subprocess.check_output(["rustc", "--version"], text=True).strip(),
            "shared_host": True,
            "device": "cpu",
            "dtype": "float64",
            "threads": 1,
            "rss_interval_ms": 10,
        },
    }
    bank = reference(cfg)
    root.mkdir(mode=0o700)
    seal(root, "metadata", meta)
    measure(root, "fit", bank, binary, cfg)
    shifts = {k: offset(v) for k, v in bank.items()}
    seal(root, "offsets", shifts)
    print(
        "Locked",
        len(shifts),
        "reference estimates from study 83 calibration inputs only",
    )


def replay(root, binary):
    meta = sealed(root, "metadata")
    cfg = meta["settings"]
    checked(binary, meta["binary_sha256"])
    for path, sha in meta["sources"].items():
        checked(Path(path), sha)
    shifts = sealed(root, "offsets")
    if shifts != {k: offset(s) for k, s in reference(cfg).items()}:
        raise ValueError("Unexpected estimates")
    _, bank = test_bank(cfg)
    rows = inputs(cfg, shifts, bank)
    measure(root, "apply", rows, binary, cfg)
    seal(
        root,
        "test",
        {
            "report_sha256": digest(TEST / "report.json"),
            "scores_sha256": digest(TEST / "margins.jsonl"),
        },
    )
    print("Applied all estimates to identical saved margins in Python and Rust")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode", choices=("fit", "apply"), required=True)
    p.add_argument("--binary", type=Path, default=BINARY)
    p.add_argument("--output", type=Path, default=Path("runs/prior-001"))
    args = p.parse_args()
    (fit if args.mode == "fit" else replay)(args.output, args.binary)
