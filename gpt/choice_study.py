"""Matched closed-set fine-tuning and frozen-checkpoint throughput study."""
import argparse
import json
from pathlib import Path
import platform
import subprocess
import sys

import torch
from safetensors.torch import load_file

from .benchmark import launch, write, digest
from .download import resolve_run
from .model import Config
from .tasks import TASKS


def run(options):
    folder, data, binary = options.output, options.data, options.binary
    cfg = json.loads(options.config.read_text())
    base = resolve_run(cfg["initial"])
    config = vars(Config.load(base / "config.json")).copy()
    config.update(peak_lr=cfg["peak_lr"], warmup=cfg["warmup"], batch_size=cfg["batch"])
    inputs = json.loads((data / "manifest.json").read_text())
    for split, sources in inputs["splits"].items():
        for tag, spec in sources.items():
            if digest(data / f"{tag}-{split}.safetensors") != spec["sha256"]:
                raise ValueError("Input drift")
    weights = base / "weights.safetensors"
    meta = dict(settings=cfg, config=config, inputs=inputs, device="cpu", dtype="float32",
                machine=platform.machine(), os=platform.system(), torch=torch.__version__,
                python=platform.python_version(), rust_binary=digest(binary), initial_sha256=digest(weights),
                rust=subprocess.check_output(["rustc","--version"], text=True).strip(),
                optimizer="Adam", betas=[0.9,0.999], epsilon=1e-8, grad_clip=1., frozen=["tokens.weight"],
                schedule="linear warmup, cosine decay", task_cycle=TASKS, warmup_batches=3,
                sources={str(p):digest(p) for p in (Path("gpt/tasks.py"),Path("gpt/decide.py"),
                  Path("gpt/model.py"),Path("gpt/train.py"),Path("gpt/choice_study.py"),
                  Path("rust/src/model.rs"),Path("rust/src/decide.rs"),Path("rust/src/main.rs"))})
    folder.mkdir(parents=True)
    write(folder / "metadata.json", meta)
    write(folder / "config.json", config)

    def worker(key, backend, seed, checkpoint, flags):
        prefix = [sys.executable, "-m", "gpt.decide"] if backend == "python" else [binary]
        prefix.extend(["--config",folder/"config.json","--weights",checkpoint,"--seed",str(seed),
                       "--threads",str(cfg["threads"])])
        if backend == "rust":
            prefix.append("decide")
        print(key, flush=True)
        phase = launch([*prefix,"--data",data,*flags],folder/f"{key}.jsonl")
        write(folder/f"{key}.json",phase)
    # Each timed choice variant uses the same frozen checkpoint on the same 1,024 inputs.
    methods = [("dense",1,[]), ("pair",1,["--shortlist"]), ("batch",cfg["speed_batch"],["--shortlist"])]
    for trial in range(cfg["trials"]):
        for pos, (tag,batch,flags) in enumerate(methods[trial%3:]+methods[:trial%3]):
            for engine in order(trial + pos):
                worker(f"speed-{trial}-{tag}-{engine}",engine,73,weights,["--batch",str(batch),*flags])
    for i, seed in enumerate(cfg["seeds"]):
        for j, (tag, flags) in enumerate([("dense",[]), ("pair",["--shortlist"]),
                                           ("alias",["--shortlist","--alias"])]):
            for backend in order(i+j):
                key = f"{tag}-{seed}-{backend}"
                path = folder / f"{key}.safetensors"
                common = ["--batch",str(cfg["batch"]),*flags]
                worker("train-"+key, backend, seed, weights, common + ["--steps",str(cfg["steps"]),
                       "--output",path,"--eval-every",str(cfg["eval_every"])])
                worker("test-"+key, backend, seed, path, common)


def order(index):
    return ["rust","python"] if index%2 else ["python","rust"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/choices.json"))
    parser.add_argument("--binary", type=Path, default=Path("rust/target/debug/transformer-forge"))
    parser.add_argument("--data", type=Path, default=Path("datasets/extended/tasks"))
    parser.add_argument("--output", type=Path, required=True)
    run(parser.parse_args())
