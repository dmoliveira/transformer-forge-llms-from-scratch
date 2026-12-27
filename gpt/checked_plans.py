"""Prepare three whole-record plans, or verify a local copy without reopening the corpus."""

import argparse
import hashlib
import json
from pathlib import Path

PROFILES = Path("docs/studies/coverage-001/report.json")
SEEDS = (73, 137, 211)


def verify(folder, profiles=PROFILES):
    lookup = json.loads(profiles.read_text())["plans"]
    if folder.is_symlink() or not folder.is_dir():
        raise ValueError("Use the plan directory itself")
    files = []
    for seed in SEEDS:
        key = f"whole-{seed}"
        file = folder / (key + ".safetensors")
        if (
            file.is_symlink()
            or not file.is_file()
            or file.stat().st_size > 1024 * 1024
            or hashlib.sha256(file.read_bytes()).hexdigest() != lookup[key]["sha256"]
        ):
            raise ValueError(f"Plan differs from the published {key} digest. Pick a new output folder.")
        files.append(file)
    return files


def prepare(root, folder):
    if not (folder.exists() or folder.is_symlink()):
        from .whole_windows import build

        build(root, Path("configs/sampling.json"), folder)
    return verify(folder)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=Path("datasets/with-proofs"))
    p.add_argument("--output", type=Path, default=Path("runs/whole-plans"))
    args = p.parse_args()
    for f in prepare(args.data, args.output):
        print("Verified", f.name, f.stat().st_size, "bytes")
