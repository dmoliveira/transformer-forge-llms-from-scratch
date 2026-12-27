"""Compare size-proportional sampling and equal windows per stream with matched starts."""

import argparse
import platform
import subprocess
import sys
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from safetensors.numpy import save_file
from safetensors.torch import load_file

from .benchmark import digest, launch, write
from .initial_weights import initialize
from .link_data import NAMES
from .model import Config
from .pack_windows import extract, select
from .report import read
from .tokenizer import SHA256

STREAMS = (*NAMES, "proofs")
POLICIES = ("proportional", "balanced")
ENGINES = ("python", "rust")
SOURCES = (
    "gpt/sampling_study.py",
    "gpt/window_audit.py",
    "gpt/pack_windows.py",
    "gpt/initial_weights.py",
    "gpt/benchmark.py",
    "gpt/link_data.py",
    "gpt/model.py",
    "gpt/plan.py",
    "gpt/train.py",
    "gpt/measure.py",
    "rust/src/main.rs",
    "rust/src/bench.rs",
    "rust/src/plan.rs",
    "rust/src/model.rs",
    "rust/Cargo.lock",
)


def schedule(settings):
    for index, seed in enumerate(settings["seeds"]):
        for j, model in enumerate(settings["models"]):
            policies = POLICIES if (index + j) % 2 == 0 else POLICIES[::-1]
            for k, policy in enumerate(policies):
                engines = ENGINES if (index + j + k) % 2 == 0 else ENGINES[::-1]
                for engine in engines:
                    yield model, seed, policy, engine


def sweep(root, names, records, split, shape, plans):
    """Coalesce all seeds and sampling policies into one sequential read per stream."""
    stride = int(np.prod(shape[:-1]))
    data = np.empty((len(plans) * stride, shape[-1]), dtype=np.int64)
    selections = defaultdict(list)
    counts = {}
    for j, (seed, policy) in enumerate(plans):
        offsets = select(records, split, shape, seed, balanced=(policy == "balanced"))
        totals = {k: len(offsets.get(i, ())) for i, k in enumerate(names)}
        if sum(totals.values()) != stride:
            raise ValueError("Incomplete selection")
        counts[seed, policy] = totals
        for i, items in offsets.items():
            if items:
                selections[i].extend((offset, slot + j * stride) for offset, slot in items)
    for i, items in selections.items():
        p = root / "packed" / names[i] / "v1" / (split + ".bin")
        extract(p, records[i]["checksums"][split], records[i]["tokens"][split], data, items)
    if data.min() < 0 or data.max() >= 40478:
        raise ValueError("Invalid token in selection")
    return data.reshape((len(plans), *shape)), counts


def evaluation(source, out, cfg):
    meta = read(Path("docs/experiments") / cfg["reference"] / "report.json")["metadata"]
    tests = list(meta["datasets"])
    if tests != list(STREAMS[:-2]) or meta["tokenizer_sha256"].removeprefix("sha256:") != SHA256:
        raise ValueError("Wrong historical evaluation inventory")

    def ids(name, expected):
        f = source / (name + ".safetensors")
        if digest(f) != expected:
            raise ValueError(f"Changed reference input {name}")
        return load_file(f)["ids"].numpy()

    test = np.stack([ids(name, meta["datasets"][name]["test_sha256"]) for name in tests])
    if test.shape != (len(tests), cfg["test_windows"], cfg["test_context"] + 1):
        raise ValueError("Unexpected held-out windows")
    screen = Path("docs/studies") / cfg["screen"] / "report.json"
    if digest(screen) != cfg["screen_sha256"] or cfg["test_batch"] != 1:
        raise ValueError("Use the frozen screen and one record per test observation")
    audit = read(screen)
    if audit["test_hashes"] != {k: v["test_sha256"] for k, v in meta["datasets"].items()}:
        raise ValueError("Screened data differs from reference")
    kept = {k: audit["sources"][k]["keep"] for k in tests}
    flat = np.concatenate([test[i, kept[name]] for i, name in enumerate(tests)])
    if len(flat) != audit["eligible"] or len({row.tobytes() for row in flat}) != len(flat):
        raise ValueError("Invalid filtered test set")
    save_file({"ids": flat}, out / "test.safetensors")
    for name in ("prompts", "ordering"):
        a = ids(name, meta[name + "_sha256"])
        if name == "prompts" and a.shape != (cfg["requests"], cfg["prompt_tokens"]):
            raise ValueError("Unexpected generation prompts")
        save_file({"ids": a}, out / (name + ".safetensors"))
    return flat, {
        "test_sources": tests,
        "test_counts": {k: len(v) for k, v in kept.items()},
        "inputs": {k: digest(out / (k + ".safetensors")) for k in ("test", "ordering", "prompts")},
    }


def check_disjoint(selected, test):
    """Reject a complete 33-ID held-out example anywhere in the sampled training windows."""
    width = test.shape[1]
    protected = {a.tobytes() for a in np.ascontiguousarray(test, dtype="<u2")}
    for row in np.ascontiguousarray(selected, dtype="<u2").reshape(-1, selected.shape[-1]):
        for window in np.lib.stride_tricks.sliding_window_view(row, width):
            if window.tobytes() in protected:
                raise ValueError("Full held-out sequence appears in the sampled training windows")


def prepare(args, cfg):
    out = args.output
    out.mkdir(parents=True, exist_ok=False)
    inventory = read(args.data / "inventory.json")
    records = [inventory["sources"][k] for k in STREAMS]
    if (
        set(inventory["sources"]) != set(STREAMS)
        or records[-1].get("derived_from") != "ruletaker"
        or any(r["tokenizer_sha256"] != SHA256 for r in records)
    ):
        raise ValueError("Expected the linked 14-stream inventory")
    audit = read(Path("docs/studies") / cfg["screen"] / "report.json")
    for name, record in zip(STREAMS, records, strict=True):
        for split in ("train", "validation"):
            if record["checksums"][split] != audit["checked"][f"linked/{name}/{split}"]["sha256"]:
                raise ValueError("Rescreen a changed library before running")
    test, evaluate = evaluation(args.reference, out, cfg)
    plans = [(s, p) for s in cfg["seeds"] for p in POLICIES]
    train, counts = sweep(args.data, STREAMS, records, "train", [cfg["steps"], 1, 257], plans)
    valid, _ = sweep(
        args.data, STREAMS, records, "validation", [cfg["eval_windows"], 257], [(73, "balanced")]
    )
    check_disjoint(train, test)
    check_disjoint(valid, test)
    batches = {}
    for i, (seed, policy) in enumerate(plans):
        key = f"{policy}-{seed}"
        path = out / (key + ".safetensors")
        save_file({"train": train[i], "validation": valid[0]}, path)
        batches[key] = {"windows": counts[seed, policy], "sha256": digest(path)}
    models = {}
    for name, config in cfg["models"].items():
        model = Config.load(config)
        if model.architecture != name or (model.batch_size, model.context) != (1, 256):
            raise ValueError("Use a 256-token model with a single window per step")
        initial = {
            str(seed): initialize(model, seed, out / f"{name}-{seed}.safetensors")
            for seed in cfg["seeds"]
        }
        models[name] = {"config": asdict(model), "initial": initial, "sha256": digest(Path(config))}
    meta = dict(
        settings=cfg,
        streams=list(STREAMS),
        plans=batches,
        models=models,
        **evaluate,
        order=list(schedule(cfg)),
        available=inventory["training_tokens"],
        stream_tokens={name: r["tokens"]["train"] for name, r in zip(STREAMS, records)},
        hashes={name: r["checksums"] for name, r in zip(STREAMS, records)},
        tokenizer_sha256=SHA256,
        training_device=args.device,
        evaluation_device="cpu",
        dtype="float32",
        optimizer="Adam",
        betas=[0.9, 0.999],
        epsilon=1e-8,
        grad_clip=1.0,
        lr_schedule="linear warmup, cosine decay",
        warmup_requests=3,
        temperature=0.8,
        top_k=40,
        system=platform.system(),
        machine=platform.machine(),
        torch=str(torch.__version__),
        python=platform.python_version(),
        numpy=np.__version__,
        rust=subprocess.check_output(["rustc", "--version"], text=True).strip(),
        rust_binary=digest(args.binary),
        sources={f: digest(Path(f)) for f in SOURCES},
        rss_interval_ms=10,
    )
    write(out / "metadata.json", meta)
    return meta


def run(args):
    cfg = read(args.config)
    torch.set_num_threads(cfg["threads"])
    if args.device == "mps" and not torch.backends.mps.is_available():
        raise ValueError("MPS unavailable")
    meta = prepare(args, cfg)
    print("All training and validation draws checked against the twelve held-out tests", flush=True)
    run_workers(args, meta)


def run_workers(args, meta):
    """Run the already verified plan and record each independent worker."""
    cfg = meta["settings"]
    out = args.output
    for model, seed, policy, engine in meta["order"]:
        key = f"{model}-{seed}-{policy}-{engine}"
        print(key, flush=True)
        path = out / key
        config = Path(cfg["models"][model])
        start = out / f"{model}-{seed}.safetensors"
        version = f"{policy}-{seed}"
        plan = out / (version + ".safetensors")
        if (
            digest(config) != meta["models"][model]["sha256"]
            or digest(args.binary) != meta["rust_binary"]
            or digest(start) != meta["models"][model]["initial"][str(seed)]
            or digest(plan) != meta["plans"][version]["sha256"]
        ):
            raise ValueError("Training inputs changed")

        def command(train, weights, engine=engine, config=config, seed=seed):
            cmd = (
                [sys.executable, "-m", "gpt.train" if train else "gpt.measure"]
                if engine == "python"
                else [args.binary]
            )
            cmd += [
                "--config",
                config,
                "--weights",
                weights,
                "--threads",
                str(cfg["threads"]),
                "--seed",
                str(seed if train else cfg["sampling_seed"]),
            ]
            if train:
                cmd += ["--device", args.device]
            if engine == "rust":
                cmd += ["train" if train else "bench"]
            return cmd

        train = command(True, start) + [
            "--batch-plan",
            plan,
            "--step-seed",
            str(seed),
            "--metrics",
            "--output",
            path,
        ]
        for field in ("steps", "eval_every", "eval_windows", "micro_batch"):
            train += ["--" + field.replace("_", "-"), str(cfg[field])]
        phases = {"train": launch(train, out / (key + ".log"))}
        weights = path / "weights.safetensors"
        files = {"metrics": digest(path / "metrics.jsonl"), "weights": digest(weights)}
        for stage, file, extra in (
            ("test", "test", ["--batch", str(cfg["test_batch"])]),
            ("ordering", "ordering", ["--ordering", "--batch", str(cfg["test_batch"])]),
            ("inference", "prompts", ["--generate", str(cfg["generated_tokens"])]),
        ):
            src = out / (file + ".safetensors")
            if digest(src) != meta["inputs"][file] or digest(weights) != files["weights"]:
                raise ValueError("Evaluation inputs changed")
            log = path / (stage + ".jsonl")
            phases[stage] = launch(command(False, weights) + ["--input", src] + extra, log)
            files[stage] = digest(log)
        write(
            path / "measured.json",
            {"files": files, "phases": phases, "initial": digest(start), "plan": digest(plan)},
        )
    print("Complete", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=Path("datasets/with-proofs"))
    p.add_argument("--config", type=Path, default=Path("configs/sampling.json"))
    p.add_argument("--binary", type=Path, default=Path("rust/target/debug/transformer-forge"))
    p.add_argument("--reference", type=Path, default=Path("runs/paired-006"))
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--device", choices=("mps", "cpu"), default="cpu")
    run(p.parse_args())
