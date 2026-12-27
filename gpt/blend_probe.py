"""Evaluate the frozen parent and every mixture on identical, unrenamed binary questions."""

import argparse
import sys
from pathlib import Path

from safetensors.numpy import load_file

from .benchmark import digest, launch, write
from .choice_report import BACKENDS, PROBES, compare, tested
from .report import read, rows


def probe(folder, data, binary):
    meta = read(folder / "metadata.json")
    cfg = meta["settings"]
    if not cfg.get("blend"):
        raise ValueError("Use a paired mixture folder")
    manifest = read(data / "manifest.json")
    truth = {}
    inputs = {k: manifest["splits"]["test"][k] for k in PROBES}
    for name, spec in inputs.items():
        path = data / f"{name}-test.safetensors"
        if digest(path) != spec["sha256"] or spec["rows"] != 256:
            raise ValueError("Probe input mismatch")
        truth[name] = load_file(path)["ids"][:, -1]
    if inputs["ordering"]["sha256"] != meta["ordering_sha256"]:
        raise ValueError("Ordering test changed")
    runs, checks = {}, {}
    target = folder / "diagnostics"
    target.mkdir(exist_ok=True)
    for i, stage in enumerate(["parent", *[item["name"] for item in cfg["iterations"]]]):
        logits = {}
        for engine in BACKENDS if i % 2 == 0 else BACKENDS[::-1]:
            key = f"{stage}-{engine}"
            if stage == "parent":
                config, weights = folder / "base.json", folder / "initial.safetensors"
                if digest(weights) != meta["init_sha256"]:
                    raise ValueError("Parent changed")
            else:
                config, weights = folder / key / "config.json", folder / key / "weights.safetensors"
                if not (folder / key / "phases.json").exists():
                    raise ValueError(f"Incomplete run {key}")
            identity = dict(
                config_sha256=digest(config),
                weights_sha256=digest(weights),
                binary=digest(binary),
                scorer=digest(Path("gpt/decide.py")),
            )
            log = target / f"{key}.jsonl"
            info = target / f"{key}.json"
            if info.exists():
                phase = read(info)
                if phase["identity"] != identity or phase["sha256"] != digest(log):
                    raise ValueError("Unexpected prior measurement")
            else:
                cmd = [sys.executable, "-m", "gpt.decide"] if engine == "python" else [binary]
                cmd += [
                    "--threads",
                    str(cfg["threads"]),
                    "--seed",
                    str(cfg["seed"]),
                    "--config",
                    config,
                    "--weights",
                    weights,
                ]
                if engine == "rust":
                    cmd.append("decide")
                cmd += ["--data", data, "--batch", "32", "--shortlist"]
                print(key, flush=True)
                phase = launch(cmd, log)
                phase.update(identity=identity, sha256=digest(log))
                write(info, phase)
            records = rows(log)
            if any(set(row) != {"task", "index", "ms", "margins", "loss"} for row in records):
                raise ValueError("Unexpected content in public logs")
            results, logits[engine] = tested(records, truth, 32)
            runs[key] = dict(**results, phase=phase)
        checks[stage] = compare(logits["python"], logits["rust"])
    write(
        folder / "diagnostics.json",
        dict(
            runs=runs,
            inputs=inputs,
            checks=checks,
            projection="two tied rows",
            alias=False,
            warmup_batches=3,
            training_steps=0,
            total_s=sum(r["phase"]["wall_s"] for r in runs.values()),
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--binary", type=Path, default=Path("rust/target/debug/transformer-forge"))
    parser.add_argument("--data", type=Path, default=Path("datasets/extended/tasks"))
    args = parser.parse_args()
    probe(args.folder, args.data, args.binary)
