"""Compare the fixed balanced controls with the same draws shifted to cover complete records."""

import argparse
import platform
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from safetensors.numpy import load_file

from .benchmark import digest, write
from .report import read
from .sampling_study import SOURCES, check_disjoint, schedule
from .whole_windows import TASKS


def extra_order(settings):
    """Use the opposite backend order to the saved balanced pair at each start."""
    return [
        (arch, seed, "whole", "rust" if engine == "python" else "python")
        for arch, seed, policy, engine in schedule(settings)
        if policy == "balanced"
    ]


def validate_plan(a, b, streams, reference):
    if set(a) != {"train", "validation"} or set(b) != set(a):
        raise ValueError("Malformed plan")
    if not np.array_equal(a["validation"], b["validation"]):
        raise ValueError("Validation changed")
    for key, shape in (("train", (56, 1, 257)), ("validation", (14, 257))):
        if any(x[key].shape != shape or x[key].dtype != np.int64 for x in (a, b)):
            raise ValueError("Unexpected shapes or datatypes")
    moved = int(np.any(a["train"] != b["train"], axis=(1, 2)).sum())
    if moved != sum(s["moved"] for s in streams.values()):
        raise ValueError("Incorrect number of shifts")
    if len(set(t.tobytes() for t in b["train"])) != len(b["train"]):
        raise ValueError("Repeated training draw")
    if set(streams) != set(reference):
        raise ValueError("Unexpected streams")
    for k, rec in streams.items():
        if rec["windows"] != reference[k] or rec["windows"] != 4:
            raise ValueError("Changed training allocation")
        if k in TASKS:
            if rec["with_record"] != 4 or rec["complete"] < 4:
                raise ValueError("A task window lacks a whole record")
        elif rec["moved"]:
            raise ValueError("An unrelated window moved")


def prepare(args):
    prior = args.reference
    control = read(args.control)
    meta = read(prior / "metadata.json")
    cfg = meta["settings"]
    if (
        meta != control["metadata"]
        or len(control["runs"]) != 24
        or cfg != read(Path("configs/sampling.json"))
    ):
        raise ValueError("Use the measured 24-run control without changes")
    if (
        digest(args.binary) != meta["rust_binary"]
        or args.device != meta["training_device"]
        or platform.machine() != meta["machine"]
        or platform.system() != meta["system"]
        or str(torch.__version__) != meta["torch"]
        or np.__version__ != meta["numpy"]
        or platform.python_version() != meta["python"]
    ):
        raise ValueError("Runtime differs from the original study")
    folder = args.plans
    records = read(folder / "records.json")
    if (
        records["settings"] != cfg
        or records["hashes"] != meta["hashes"]
        or records["script_sha256"] != digest(Path(__file__).with_name("whole_windows.py"))
        or any(records["plans"][k]["sha256"] != p["sha256"] for k, p in meta["plans"].items())
    ):
        raise ValueError("Plans no longer reproduce the recorded draws")
    destination = args.output
    if destination.exists() or destination.is_symlink():
        raise FileExistsError("Choose a fresh study folder")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as tmp:
        stage = Path(tmp) / "study"
        stage.mkdir()

        def verified(path, expected):
            if digest(path) != expected:
                raise ValueError("Study input changed")
            target = stage / path.name
            shutil.copyfile(path, target)
            if digest(target) != expected:
                raise ValueError("Copy failed verification")

        for name, sha in meta["inputs"].items():
            verified(prior / (name + ".safetensors"), sha)
        test = load_file(stage / "test.safetensors")["ids"]
        for arch, s in meta["models"].items():
            for seed, sha in s["initial"].items():
                verified(prior / f"{arch}-{seed}.safetensors", sha)
        plans = {}
        for seed in cfg["seeds"]:
            key = f"whole-{seed}"
            new = records["plans"][key]
            name = f"balanced-{seed}"
            old = prior / (name + ".safetensors")
            if digest(old) != meta["plans"][name]["sha256"]:
                raise ValueError("Original balanced plan changed")
            verified(folder / (key + ".safetensors"), new["sha256"])
            data = load_file(stage / (key + ".safetensors"))
            validate_plan(load_file(old), data, new["streams"], meta["plans"][name]["windows"])
            check_disjoint(data["train"], test)
            check_disjoint(data["validation"], test)
            plans[key] = {"windows": meta["plans"][name]["windows"], "sha256": new["sha256"]}
        files = (*SOURCES, "gpt/whole_windows.py", "gpt/whole_study.py")
        meta.update(
            order=extra_order(cfg),
            plans=plans,
            coverage_sha256=digest(folder / "records.json"),
            control={"study": "sampling-001", "sha256": digest(args.control)},
            sources={name: digest(Path(name)) for name in files},
        )
        write(stage / "metadata.json", meta)
        stage.rename(destination)
    return meta


def run(args):
    from .sampling_study import run_workers

    torch.set_num_threads(1)
    if args.device == "mps" and not torch.backends.mps.is_available():
        raise ValueError("MPS unavailable")
    meta = prepare(args)
    print("Controls, whole records and fixed inputs verified", flush=True)
    run_workers(args, meta)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--plans", type=Path, default=Path("runs/whole-plans"))
    p.add_argument("--reference", type=Path, default=Path("runs/sampling-001"))
    p.add_argument("--control", type=Path, default=Path("docs/studies/sampling-001/report.json"))
    p.add_argument("--binary", type=Path, default=Path("rust/target/debug/transformer-forge"))
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--device", choices=("mps", "cpu"), default="cpu")
    run(p.parse_args())
