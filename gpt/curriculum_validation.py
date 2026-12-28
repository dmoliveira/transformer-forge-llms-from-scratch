"""Score held-out language validation and select the adaptive-plan seed."""

import argparse
import json
import os
import sys
from pathlib import Path
from statistics import mean

import numpy as np
import torch
from safetensors.torch import load_file, save_file

from .benchmark import digest, launch, write
from .rehearsal_study import POOL_DIR, SCORING, fingerprints


def prepare(root):
    meta = json.loads((root / "metadata.json").read_text())
    data = root / "validation-language.safetensors"
    details = root / "validation-language.json"
    if data.exists() or details.exists():
        raise FileExistsError("Keep the original validation selection")
    if digest(POOL_DIR / "validation.bin") != meta["validation_pool_sha256"] or digest(SCORING) != meta["language_test_sha256"]:
        raise ValueError("Validation or test source changed")
    validation = np.fromfile(POOL_DIR / "validation.bin", dtype="<u2")
    if len(validation) != 3200:
        raise ValueError("Expected the original 96-window validation pool")
    rows = validation[:3168].reshape(96, 33)
    test = load_file(SCORING)["ids"].numpy()
    denied = fingerprints(test)
    keep = [i for i, row in enumerate(rows) if not (fingerprints([row]) & denied)]
    names = meta["source_names"]
    counts = {name: sum(i // 8 == j for i in keep) for j, name in enumerate(names)}
    if not all(counts.values()):
        raise ValueError("Every source needs an independent validation window")
    save_file({"ids": torch.as_tensor(rows[keep].astype(np.int64))}, data)
    os.chmod(data, 0o600)
    write(details, dict(sha256=digest(data), source_counts=counts, original=96, retained=len(keep),
                        excluded_exact_29_overlap=96-len(keep), test_sha256=meta["language_test_sha256"]))
    print("Prepared", len(keep), "language-validation windows across", len(names), "sources;", 96-len(keep),
          "excluded for exact 29-token test overlap", flush=True)


def collect(root):
    meta = json.loads((root / "metadata.json").read_text())
    selection = json.loads((root / "validation-language.json").read_text())
    data = root / "validation-language.safetensors"
    binary = Path("rust/target/debug/transformer-forge")
    if digest(data) != selection["sha256"] or digest(binary) != meta["rust_binary"]:
        raise ValueError("Validation input or binary changed")
    work = []
    for family in meta["settings"]["families"]:
        parent = Path("runs") / meta["models"][family]["parent"] / "weights.safetensors"
        if digest(parent) != meta["models"][family]["parent_sha256"]:
            raise ValueError("Parent weights changed")
        work.extend((f"{family}-parent-validation-{engine}", family, parent, engine) for engine in ("python", "rust"))
        for seed in meta["settings"]["plan_seeds"]:
            for trainer in ("python", "rust"):
                name = f"{family}-{seed}-adaptive-{trainer}"
                phase = root / (name + "-train.json")
                if not phase.is_file():
                    raise FileNotFoundError("Training has not finished: " + name)
                weight = root / name / "weights.safetensors"
                if digest(weight) != json.loads(phase.read_text())["weights_sha256"]:
                    raise ValueError("Adaptive checkpoint changed: " + name)
                work.extend((f"{name}-validation-{engine}", family, weight, engine) for engine in ("python", "rust"))
    for key, family, weight, engine in work:
        log, phase = root / (key + ".jsonl"), root / (key + ".json")
        if phase.is_file():
            if digest(log) != json.loads(phase.read_text())["sha256"]:
                raise ValueError("Validation log changed")
            continue
        if phase.exists() or log.exists():
            raise FileExistsError("Preserve partial validation: " + key)
        command = [sys.executable, "-m", "gpt.measure"] if engine == "python" else [str(binary)]
        command += ["--config", str(root / (family + "-config.json")), "--weights", str(weight), "--threads", "1"]
        if engine == "rust":
            command.append("bench")
        command += ["--input", str(data), "--batch", "1"]
        print("Validating", key, flush=True)
        result = launch(command, log)
        write(phase, {**result, "sha256": digest(log)})
    print("Completed", len(work), "validation workers", flush=True)


def summarize(root, destination):
    meta = json.loads((root / "metadata.json").read_text())
    selection = json.loads((root / "validation-language.json").read_text())
    names = meta["source_names"]
    counts = selection["source_counts"]
    results = {}
    for family in meta["settings"]["families"]:
        labels = [f"{family}-parent"]
        labels += [f"{family}-{seed}-adaptive-{trainer}" for seed in meta["settings"]["plan_seeds"] for trainer in ("python", "rust")]
        for label in labels:
            for engine in ("python", "rust"):
                key = f"{label}-validation-{engine}"
                path = root / (key + ".jsonl")
                phase = json.loads((root / (key + ".json")).read_text())
                if digest(path) != phase["sha256"]:
                    raise ValueError("Validation output changed")
                rows = [json.loads(line) for line in path.read_text().splitlines()]
                if len(rows) != selection["retained"] or any(r["tokens"] != 32 for r in rows):
                    raise ValueError("Incomplete validation output")
                index = 0
                sources = {}
                for source in names:
                    group = rows[index:index + counts[source]]
                    sources[source] = mean(r["loss"] for r in group)
                    index += counts[source]
                results[key] = dict(loss=mean(sources.values()), sources=sources,
                                    wall_s=phase["wall_s"], peak_rss_mib=phase["peak_rss_mib"],
                                    log_sha256=phase["sha256"])
    selected = {}
    for family in meta["settings"]["families"]:
        choices = {}
        for seed in meta["settings"]["plan_seeds"]:
            values = [results[f"{family}-{seed}-adaptive-{trainer}-validation-{engine}"]["loss"]
                      for trainer in ("python", "rust") for engine in ("python", "rust")]
            choices[str(seed)] = mean(values)
        seed = min(meta["settings"]["plan_seeds"], key=lambda value: (choices[str(value)], value))
        selected[family] = dict(seed=seed, candidate_loss=choices)
    if destination.exists():
        raise FileExistsError("Keep the original validation summary")
    write(destination, dict(validation=selection, results=results, selected=selected,
                            criterion="Lowest equal-source validation loss averaged across both trainers and inference runtimes; ties choose lower seed."))
    print("Validation-selected seeds:", {family: result["seed"] for family, result in selected.items()}, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("runs/curriculum-001"))
    parser.add_argument("--mode", choices=("prepare", "collect", "summarize"), required=True)
    args = parser.parse_args()
    if args.mode == "prepare":
        prepare(args.output)
    elif args.mode == "collect":
        collect(args.output)
    else:
        summarize(args.output, args.output / "validation-summary.json")


if __name__ == "__main__":
    main()
