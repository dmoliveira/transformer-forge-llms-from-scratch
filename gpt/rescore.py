"""Re-evaluate saved checkpoints on each historical row, retaining the original measurements."""

import argparse
import platform
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch
from safetensors.numpy import load_file, save_file

from .benchmark import digest, launch, write
from .report import read

FAMILIES = {"gpt1": "paired-005", "gpt2": "paired-006"}
STAGES = ("parent", "base", "literature", "math", "logic")
ENGINES = ("python", "rust")
CODE = (
    "gpt/rescore.py",
    "gpt/benchmark.py",
    "gpt/model.py",
    "gpt/measure.py",
    "rust/src/main.rs",
    "rust/src/model.rs",
    "rust/src/bench.rs",
    "rust/Cargo.lock",
)


def run(folder, out, binary):
    settings = read(Path("configs/sampling.json"))
    screen = Path("docs/studies") / settings["screen"] / "report.json"
    if digest(screen) != settings["screen_sha256"]:
        raise ValueError("Start with the frozen screen")
    audit = read(screen)
    out.mkdir(parents=True, exist_ok=False)
    rows = []
    for name, expected in audit["test_hashes"].items():
        file = folder / FAMILIES["gpt2"] / (name + ".safetensors")
        if digest(file) != expected:
            raise ValueError("Changed test input")
        rows.extend(load_file(file)["ids"])
    test = out / "all.safetensors"
    save_file({"ids": np.stack(rows)}, test)
    metadata = {
        "screen": settings["screen"],
        "screen_sha256": digest(screen),
        "test_sha256": digest(test),
        "batch": 1,
        "threads": 1,
        "device": "cpu",
        "dtype": "float32",
        "rss_interval_ms": 10,
        "sources": {k: digest(Path(k)) for k in CODE},
        "order": [],
        "families": FAMILIES,
        "machine": platform.machine(),
        "system": platform.system(),
        "torch": str(torch.__version__),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "rust": subprocess.check_output(["rustc", "--version"], text=True).strip(),
        "rust_binary": digest(binary),
        "reports": {},
    }
    todo = []
    for i, (arch, suite) in enumerate(FAMILIES.items()):
        summary = Path("docs/experiments") / suite / "report.json"
        record = read(summary)
        metadata["reports"][suite] = digest(summary)
        meta = record["metadata"]
        if audit["test_hashes"] != {k: v["test_sha256"] for k, v in meta["datasets"].items()}:
            raise ValueError("Expected identical test windows")
        root = folder / suite
        for j, stage in enumerate(STAGES):
            for backend in ENGINES if (i + j) % 2 == 0 else ENGINES[::-1]:
                label = f"{stage}-{backend}"
                if stage == "parent":
                    weights = root / "initial.safetensors"
                    config = root / "base.json"
                    expected = meta["init_sha256"]
                    params = record["runs"]["base-python"]["config"]
                else:
                    weights = root / label / "weights.safetensors"
                    config = root / label / "config.json"
                    expected = record["runs"][label]["weights_sha256"]
                    params = record["runs"][label]["config"]
                if digest(weights) != expected or read(config) != params:
                    raise ValueError(f"Wrong saved checkpoint {arch} {label}")
                key = f"{arch}-{label}"
                metadata["order"].append(key)
                todo.append((key, backend, config, weights, expected, params))
    write(out / "metadata.json", metadata)
    for key, backend, config, weights, expected, params in todo:
        print(key, flush=True)
        if (
            digest(test) != metadata["test_sha256"]
            or digest(binary) != metadata["rust_binary"]
            or digest(weights) != expected
            or read(config) != params
        ):
            raise ValueError("Evaluation input changed")
        cmd = [sys.executable, "-m", "gpt.measure"] if backend == "python" else [binary]
        cmd += ["--config", config, "--weights", weights, "--threads", "1"]
        if backend == "rust":
            cmd += ["bench"]
        log = out / (key + ".jsonl")
        phase = launch([*cmd, "--batch", "1", "--input", test], log)
        write(
            out / (key + ".json"),
            {"phase": phase, "weights_sha256": expected, "config": params, "log": digest(log)},
        )
    print("Complete", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("runs"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--binary", type=Path, default=Path("rust/target/debug/transformer-forge"))
    args = parser.parse_args()
    run(args.root, args.output, args.binary)
