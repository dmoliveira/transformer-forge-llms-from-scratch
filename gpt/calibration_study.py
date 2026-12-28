"""Collect matched frozen margins, lock temperatures, and replay identical scores."""

import argparse
import hashlib
import json
import math
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import psutil
from safetensors.numpy import load_file

from .calibration import transform
from .calibration_data import CONFIG, PREVIOUS, REPORT, build, checked, read, sha

MODEL = Path("rust/target/debug/transformer-forge")
CALIBRATOR = Path("runs/calibration-001-tools/calibration")
SOURCES = [
    CONFIG,
    Path("CALIBRATION_PLAN.md"),
    *(
        Path("gpt") / (name + ".py")
        for name in (
            "calibration",
            "calibration_data",
            "calibration_study",
            "tokenizer",
            "decide",
            "model",
            "tasks",
            "aligned_adam",
            "train",
        )
    ),
    Path("rust/src/bin/calibration.rs"),
    Path("rust/Cargo.lock"),
    Path("rust/Cargo.toml"),
    *sorted(Path("rust/src").glob("*.rs")),
]


def store(path, record):
    with path.open("x") as dest:
        json.dump(record, dest, indent=2, allow_nan=False)
        dest.write("\n")


def seal(root, name, result):
    path = root / f"{name}.json"
    store(path, result)
    with (root / f"{name}.sha256").open("x") as dest:
        dest.write(sha(path) + "\n")


def sealed(root, name):
    expected = (root / f"{name}.sha256").read_text().strip()
    return read(checked(root / f"{name}.json", expected))


def measure(cmd, path):
    """One POSIX child. Keep both the kernel high-water mark and sampled resident memory."""
    before = time.perf_counter()
    samples = []
    with path.open("x") as out, subprocess.Popen(cmd, stdout=out) as child:
        watcher = psutil.Process(child.pid)
        while True:
            pid, status, usage = os.wait4(child.pid, os.WNOHANG)
            if pid:
                child.returncode = os.waitstatus_to_exitcode(status)
                break
            try:
                samples.append(watcher.memory_info().rss)
            except psutil.NoSuchProcess:
                pass
            time.sleep(0.01)
        if child.returncode != 0:
            raise subprocess.CalledProcessError(child.returncode, cmd)
    return {
        "wall_s": time.perf_counter() - before,
        "user_s": usage.ru_utime,
        "system_s": usage.ru_stime,
        "cpu_s": usage.ru_utime + usage.ru_stime,
        "peak_rss_mib": usage.ru_maxrss / (2**20 if sys.platform == "darwin" else 1024),
        "sampled_peak_rss_mib": max(samples) / 2**20
        if samples and max(samples)
        else None,
        "rss_samples": len(samples),
        "log_sha256": sha(path),
    }


def pinned_sources():
    rev = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    files = {}
    for path in SOURCES:
        expected = hashlib.sha256(
            subprocess.check_output(["git", "show", f"{rev}:{path}"])
        ).hexdigest()
        checked(path, expected)
        files[str(path)] = expected
    return rev, files


def labels(cfg):
    for w in cfg["widths"]:
        for model in cfg["models"]:
            yield str(w), model


def model_info(cfg):
    previous = read(REPORT)
    records = {}
    for w, name in labels(cfg):
        folder = PREVIOUS / w
        meta = previous["metadata"]["models"][w]
        config = folder / "config.json"
        if read(config) != meta["config"]:
            raise ValueError("Model configuration differs")
        if name == "parent":
            digest = meta["initial"]
            if any(
                previous["phases"][f"{w}-{e}-parent"]["weights"] != digest
                for e in cfg["engines"]
            ):
                raise ValueError("Unmatched parents")
        else:
            digest = previous["phases"][f"{w}-{name}-test"]["weights"]
        weight = checked(folder / (name + ".safetensors"), digest)
        records[f"{w}-{name}"] = {
            "config": meta["config"],
            "config_sha256": sha(config),
            "weights_sha256": digest,
            "weight_bytes": weight.stat().st_size,
            "adaptation_updates": 0
            if name == "parent"
            else previous["metadata"]["settings"]["steps"],
        }
    return records


def prepare(root, source, binary):
    if (
        root.exists()
        or root.is_symlink()
        or not root.resolve().is_relative_to(Path("runs").resolve())
    ):
        raise ValueError("Use a fresh private runs directory")
    rev, files = pinned_sources()
    settings = read(CONFIG)
    start, cpu = time.perf_counter(), time.process_time()
    root.mkdir(mode=0o700)
    previous = read(REPORT)["metadata"]
    if (
        settings["model_warmup"] != 3
        or settings["widths"] != previous["settings"]["contexts"]
    ):
        raise ValueError("Unmatched decision study settings")
    meta = {
        "settings": settings,
        "git_revision": rev,
        "sources": files,
        "previous_sha256": sha(REPORT),
        "previous_training": previous["settings"],
        "corpus": previous["corpus"],
        "models": model_info(settings),
        "inputs": build(source, settings, root),
        "binaries": {"model": sha(MODEL), "calibration": sha(binary)},
        "environment": {
            "os": platform.system(),
            "machine": platform.machine(),
            "python": platform.python_version(),
            "numpy": np.__version__,
            "psutil": psutil.__version__,
            "rust": subprocess.check_output(["rustc", "--version"], text=True).strip(),
            "torch": subprocess.check_output(
                [sys.executable, "-c", "import torch; print(torch.__version__)"],
                text=True,
            ).strip(),
            "cpu": subprocess.check_output(
                ["sysctl", "-n", "machdep.cpu.brand_string"], text=True
            ).strip()
            if sys.platform == "darwin"
            else platform.processor(),
            "device": "cpu",
            "model_dtype": "float32",
            "calibration_dtype": "float64",
            "rss_interval_ms": 10,
        },
    }
    meta["preparation"] = {
        "wall_s": time.perf_counter() - start,
        "cpu_s": time.process_time() - cpu,
    }
    seal(root, "metadata", meta)
    print("Pinned nine models, three contexts, and two disjoint banks", flush=True)


def verify(root, binary):
    meta = sealed(root, "metadata")
    checked(REPORT, meta["previous_sha256"])
    for name, digest in meta["sources"].items():
        checked(Path(name), digest)
    checked(MODEL, meta["binaries"]["model"])
    checked(binary, meta["binaries"]["calibration"])
    if model_info(meta["settings"]) != meta["models"]:
        raise ValueError("Model inputs changed")
    return meta


def inputs(root, meta, split, width):
    info = meta["inputs"]["splits"][split]
    path = checked(
        root / split / width / "ruletaker-test.safetensors", info["files"][width]
    )
    rows = load_file(path)["ids"]
    if rows.shape != (info["rows"], int(width) + 3) or not np.all(
        rows[::2, -1] + rows[1::2, -1] == 1
    ):
        raise ValueError("Not a balanced set of paired claims")
    return path, rows


def run_worker(root, key, cmd, pins):
    record = root / (key + ".json")
    log = root / (key + ".jsonl")
    if not record.exists():
        print("Measuring", key, flush=True)
        result = measure(cmd, log)
        store(record, {**result, **pins})
    receipt = read(record)
    if not all(receipt[k] == v for k, v in pins.items()):
        raise ValueError("Incompatible replay")
    return checked(log, receipt["log_sha256"])


def extract(log, labels, batch):
    obs = [json.loads(line) for line in log.read_text().splitlines()]
    if len(obs) * batch != len(labels):
        raise ValueError("Incomplete prediction log")
    rows = []
    for i, r in enumerate(obs):
        if (
            set(r) != {"task", "index", "margins", "loss", "ms"}
            or r["index"] != i * batch
            or len(r["margins"]) != batch
            or r["task"] != "ruletaker"
            or not 0 < r["ms"] < math.inf
        ):
            raise ValueError("Unexpected batch fields")
        # Rust prints the shortest round-trip decimal representation of f32.
        values = [
            (float(np.float32(m)), int(labels[i * batch + j]))
            for j, m in enumerate(r["margins"])
        ]
        mean_loss = sum(v[1] for v in transform(values, 1.0)) / batch
        if not math.isclose(mean_loss, r["loss"], abs_tol=2e-6, rel_tol=2e-6):
            raise ValueError("Margin and candidate order do not reproduce model loss")
        rows.extend(values)
    return rows, obs


def score(root, meta, split):
    cfg = meta["settings"]
    for idx, (w, model) in enumerate(labels(cfg)):
        data, tensors = inputs(root, meta, split, w)
        folder = PREVIOUS / w
        name = f"{w}-{model}"
        weights = folder / (model + ".safetensors")
        for engine in cfg["engines"][
            :: (-1 if (idx + int(split == "test")) % 2 else 1)
        ]:
            key = f"{split}-{name}-{engine}"
            command = (
                [sys.executable, "-m", "gpt.decide"] if engine == "python" else [MODEL]
            )
            command += [
                "--threads",
                str(cfg["threads"]),
                "--config",
                folder / "config.json",
                "--weights",
                weights,
                "--seed",
                str(cfg["seed"]),
            ]
            if engine == "rust":
                command += ["--device", "cpu", "decide"]
            command += [
                "--task",
                "ruletaker",
                "--shortlist",
                "--data",
                data.parent,
                "--batch",
                str(cfg["batch"]),
            ]
            log = run_worker(
                root,
                key,
                command,
                {"inputs_sha256": sha(data), "weights_sha256": sha(weights)},
            )
            values, _ = extract(log, tensors[:, -1], cfg["batch"])
            target = root / (key + ".tsv")
            raw = "".join(f"{m!r} {y}\n" for m, y in values).encode()
            if not target.exists():
                with target.open("xb") as out:
                    out.write(raw)
            if target.read_bytes() != raw:
                raise ValueError("Saved margins changed")


def postprocess(root, binary, lang, key, source, args):
    prefix = (
        [sys.executable, "-S", "-m", "gpt.calibration"]
        if lang == "python"
        else [binary]
    )
    verb, *values = args
    command = [*prefix, verb, source, *map(str, values)]
    path = run_worker(
        root,
        key,
        command,
        {"inputs_sha256": sha(source), "action": verb, "arguments": list(values)},
    )
    return read(path)


def fit_all(root, binary):
    meta = verify(root, binary)
    cfg = meta["settings"]
    if (root / "temperatures.json").exists() or any(root.glob("test-*.jsonl")):
        raise FileExistsError("Retain the original lock before scoring")
    score(root, meta, "calibration")
    results = {}
    for i, (width, model) in enumerate(labels(cfg)):
        label = f"{width}-{model}"
        source = root / ("calibration-" + label + "-python.tsv")
        fits = {}
        for lang in cfg["engines"][:: (-1 if i % 2 else 1)]:
            output = postprocess(
                root,
                binary,
                lang,
                f"fit-{label}-{lang}",
                source,
                ["fit", *cfg["inverse_temperature"], cfg["bisection_steps"]],
            )
            fits[lang] = output
        a, b = fits["python"], fits["rust"]
        if (
            not math.isclose(a["inverse"], b["inverse"], rel_tol=1e-12, abs_tol=1e-12)
            or a["steps"] != b["steps"]
        ):
            raise ValueError("Disagreement between independent fits")
        results[label] = {
            "inverse": a["inverse"],
            "temperature": 1 / a["inverse"],
            "fits": fits,
            "margins_sha256": sha(source),
        }
    seal(root, "temperatures", results)
    print("Locked", len(results), "calibration-only temperatures", flush=True)


def evaluate(root, binary):
    meta = verify(root, binary)
    cfg = meta["settings"]
    locked = sealed(root, "temperatures")
    if set(locked) != {f"{w}-{m}" for w, m in labels(cfg)}:
        raise ValueError("Incomplete lock")
    for base, params in locked.items():
        checked(root / f"calibration-{base}-python.tsv", params["margins_sha256"])
    score(root, meta, "test")
    for idx, (w, model) in enumerate(labels(cfg)):
        base = f"{w}-{model}"
        for j, engine in enumerate(cfg["engines"]):
            key = f"{base}-{engine}"
            source = root / f"test-{key}.tsv"
            for k, (method, b) in enumerate(
                (("raw", 1.0), ("scaled", locked[base]["inverse"]))
            ):
                for lang in cfg["engines"][:: (-1 if (idx + j + k) % 2 else 1)]:
                    out = postprocess(
                        root,
                        binary,
                        lang,
                        f"apply-{key}-{method}-{lang}",
                        source,
                        [
                            "apply",
                            b,
                            cfg["calibrator_warmup"],
                            cfg["calibrator_repetitions"],
                        ],
                    )
                    if (
                        len(out["values"]) != 2 * cfg["test_theories"]
                        or len(out["latency_ms"]) != cfg["calibrator_repetitions"]
                    ):
                        raise ValueError("Missing transform measurements")
    print("All frozen comparisons complete", flush=True)


def main():
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("--mode", required=True, choices=["prepare", "fit", "test"])
    args.add_argument("--source", type=Path, default=Path("runs/rules-stage"))
    args.add_argument("--output", type=Path, default=Path("runs/calibration-001"))
    args.add_argument("--binary", type=Path, default=CALIBRATOR)
    opt = args.parse_args()
    if opt.mode == "prepare":
        prepare(opt.output, opt.source, opt.binary)
    elif opt.mode == "fit":
        fit_all(opt.output, opt.binary)
    else:
        evaluate(opt.output, opt.binary)


if __name__ == "__main__":
    main()
