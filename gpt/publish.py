"""Stage only named public files locally. Upload is a separate reviewed action."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil

from safetensors.torch import load_file
import torch

from .model import Config, build_model

ROOT = "https://dmoliveira.github.io/transformer-forge-llms-from-scratch/"


def digest(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()


def stage(run, report, output, name):
    public = json.loads(report.read_text())
    if run.parent.name != public["id"]:
        raise ValueError("Run and experiment IDs differ")
    entry = public["runs"][run.name]
    config = Config.load(run / "config.json")
    if json.loads((run / "config.json").read_text()) != entry["config"]:
        raise ValueError("Configuration mismatch")
    weights = run / "weights.safetensors"
    if digest(weights) != entry["weights_sha256"]:
        raise ValueError("Unreported checkpoint")
    model = build_model(config)
    model.load_state_dict(load_file(weights))
    if not all(torch.isfinite(p).all() for p in model.parameters()):
        raise ValueError("Non-finite weights")
    output.mkdir(exist_ok=True, parents=True)
    for filename, suffix in [(weights, ".safetensors"), (run / "config.json", ".json")]:
        dest = output / (name + suffix)
        if dest.exists() and digest(dest) != digest(filename):
            raise FileExistsError(dest)
        shutil.copyfile(filename, dest)
        print(digest(dest), " " + dest.name)


def table(report):
    public = json.loads(report.read_text())
    probe = public["metadata"]["settings"].get("ordering")
    extra = " Ordering | Both |" if probe else ""
    print(f'[Full report and logs]({ROOT}benchmarks.html?experiment={public["id"]})\n')
    print("| Run | Val | Test | Top-1 | P95 generation | Train RSS |" + extra)
    print("|---|---:|---:|---:|---:|---:|" + ("---:|---:|" if probe else ""))
    for name, run in public["runs"].items():
        line = (f'| {name} | {run["final_val"]:.3f} | {run["test"]["loss"]:.3f} | '
                f'{run["test"]["top1"]:.2f}% | {run["inference"]["p95"]:.1f} ms | '
                f'{run["phases"]["train"]["peak_rss_mib"]:.1f} MiB |')
        if probe:
            line += f' {run["ordering"]["accuracy"]:.2f}% | {run["ordering"]["both"]:.2f}% |'
        print(line)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    parser.add_argument("--run", type=Path)
    parser.add_argument("--name")
    parser.add_argument("--output", type=Path, default=Path("runs/hf-export"))
    args = parser.parse_args()
    if args.run:
        if not args.name or not args.name.replace("-", "").isalnum():
            parser.error("Give the checkpoint a safe --name")
        torch.set_num_threads(1)
        stage(args.run, args.report, args.output, args.name)
    else:
        table(args.report)
