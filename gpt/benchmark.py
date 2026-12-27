"""Run paired, CPU-only GPT experiments. Local inputs and weights stay under runs/."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time

import numpy as np
import psutil
from safetensors.torch import save_file
import torch

from .download import resolve_run
from .model import Config, build_model
from .tokenizer import SHA256


def write(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def build_inputs(root, out, settings, context):
    """Split each held-out shard at a document boundary and keep the training IDs intact."""
    sources = {}
    prompts = []
    for name in settings["sources"]:
        paths = sorted((root / "packed" / name).glob("*/manifest.json"))
        if not paths:
            raise ValueError(f"Prepare {name} first")
        summary = dict(train_tokens=0, validation_tokens=0, test_tokens=0, shards=[])
        windows = []
        for path in paths:
            manifest = json.loads(path.read_text())
            if manifest["tokenizer_sha256"] != SHA256:
                raise ValueError("Tokenizer mismatch")
            target = out / "data" / "packed" / name / path.parent.name
            target.mkdir(parents=True)
            train = path.parent / "train.bin"
            valid = path.parent / "validation.bin"
            if any(p.stat().st_size != 2 * manifest["tokens"][p.stem] for p in [train, valid]):
                raise ValueError(f"Corrupt shard {path}")
            (target / "train.bin").symlink_to(train.resolve())
            summary["train_tokens"] += manifest["tokens"]["train"]
            shard = dict(file=manifest["file"], revision=manifest["source"]["revision"],
                         sha256=manifest["sha256"], train_tokens=manifest["tokens"]["train"],
                         train_documents=manifest["documents"]["train"])
            if "window_fallbacks" in manifest:
                shard["window_fallbacks"] = manifest["window_fallbacks"]
                shard["raw_files"] = manifest["source"]["shards"]
            shard["packed_sha256"] = digest(train)
            shard["held_out_sha256"] = digest(valid)
            split = 0
            if valid.stat().st_size:
                ids = np.memmap(valid, dtype="<u2", mode="r")
                ends = np.flatnonzero(ids == 40477) + 1
                if len(ends) != manifest["documents"]["validation"] or len(ends) < 2:
                    raise ValueError(f"Expected newline-delimited documents in {valid}")
                boundary = len(ends) // 2
                split = int(ends[boundary - 1])
                ids[:split].tofile(target / "validation.bin")
                summary["validation_tokens"] += split
                summary["test_tokens"] += len(ids) - split
                starts = np.r_[split, ends[boundary:-1]]
                starts = starts[ends[boundary:] - starts > context]
                windows.extend(ids[i:i + context + 1] for i in starts)
                shard.update(validation_documents=boundary, test_documents=len(ends)-boundary,
                             validation_tokens=split, test_tokens=len(ids)-split)
            else:
                (target / "validation.bin").touch()
            write(target / "manifest.json", shard)
            summary["shards"].append(shard)
        count = settings["test_windows_per_source"]
        if len(windows) < count:
            raise ValueError(f"Too few eligible test documents for {name}")
        rows = np.stack([windows[i * len(windows) // count] for i in range(count)])
        test = out / f"{name}.safetensors"
        save_file({"ids": torch.tensor(rows, dtype=torch.long)}, test)
        summary["test_sha256"] = digest(test)
        summary["eligible_test_documents"] = len(windows)
        sources[name] = summary
        prompts.append(rows[:, :settings["prompt_tokens"]])
    mixed = np.stack(prompts, axis=1).reshape(-1, settings["prompt_tokens"])
    prompts = mixed[:settings["requests"]]
    if len(prompts) != settings["requests"]:
        raise ValueError("Too many requests for available test windows")
    save_file({"ids": torch.tensor(prompts, dtype=torch.long)}, out / "prompts.safetensors")
    return sources


def launch(command, path):
    """Sample process RSS including runtime and model, without timing process startup as a request."""
    start = time.perf_counter()
    samples = []
    with path.open("w") as log, subprocess.Popen(command, stdout=log) as process:
        watcher = psutil.Process(process.pid)
        while process.poll() is None:
            try:
                samples.append(watcher.memory_info().rss)
            except psutil.NoSuchProcess:
                break
            time.sleep(0.01)
        if process.wait():
            raise subprocess.CalledProcessError(process.returncode, command)
    return dict(wall_s=time.perf_counter()-start, peak_rss_mib=max(samples)/2**20, rss_samples=len(samples))


def run(args):
    settings = json.loads(args.config.read_text())
    model = Config.load(settings["model"])
    names = [item["name"] for item in settings["iterations"]]
    if len(names) < 2 or len(set(names)) != len(names):
        raise ValueError("Provide at least two uniquely named iterations")
    if not settings["sources"] or len(set(settings["sources"])) != len(settings["sources"]):
        raise ValueError("Specify distinct sources")
    for key in ("steps", "eval_every", "eval_windows", "test_windows_per_source",
                "threads", "micro_batch", "requests", "prompt_tokens", "generated_tokens"):
        if not isinstance(settings[key], int) or settings[key] < 1:
            raise ValueError(f"Expected positive integer {key}")
    if settings["prompt_tokens"] > model.context:
        raise ValueError("Prompt length exceeds model context")
    if settings["test_windows_per_source"] % settings["micro_batch"]:
        raise ValueError("Choose a test window count divisible by the microbatch size")
    out = args.output
    out.mkdir(parents=True)
    torch.set_num_threads(settings["threads"])
    torch.manual_seed(settings["seed"])
    weights = out / "initial.safetensors"
    net = build_model(model)
    if "initial" in settings:
        import shutil
        shutil.copyfile(resolve_run(settings["initial"]) / "weights.safetensors", weights)
    else:
        save_file(net.state_dict(), weights)
    data = build_inputs(args.root, out, settings, model.context)
    source_files = [*sorted(Path("gpt").glob("*.py")), *sorted(Path("rust/src").glob("*.rs")),
                    Path("rust/Cargo.lock"), Path("rust/Cargo.toml")]
    metadata = dict(settings=settings, datasets=data, init_sha256=digest(weights),
                    source_hashes={str(p): digest(p) for p in source_files},
                    prompts_sha256=digest(out / "prompts.safetensors"), tokenizer_sha256=SHA256,
                    parameters=sum(p.numel() for p in net.parameters()),
                    platform=platform.system(), machine=platform.machine(),
                    python=platform.python_version(), torch=torch.__version__, numpy=np.__version__,
                    psutil=psutil.__version__, cpu_count=psutil.cpu_count(logical=True),
                    rust=subprocess.check_output(["rustc","--version"], text=True).strip(),
                    rust_binary_sha256=digest(args.binary), device="cpu", dtype="float32",
                    optimizer="Adam", betas=[0.9,0.999], epsilon=1e-8, grad_clip=1.0,
                    temperature=0.8, top_k=40, warmup_requests=3, rss_interval_ms=10,
                    git_base=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip())
    if settings.get("blend"):
        from .blend import build_pools
        metadata["pools"] = build_pools(out, settings, model.context)
    if settings.get("ordering"):
        from .reasoning import prepare, mix_training
        synthetic = prepare(out, settings["seed"])
        if any(item.get("curriculum") for item in settings["iterations"]):
            mix_training(out, settings["sources"], synthetic)
            metadata["curriculum_sha256"] = hashlib.sha256(synthetic.tobytes()).hexdigest()
        metadata["ordering_sha256"] = digest(out / "ordering.safetensors")
    # Matched fresh starts for the normalization and residual scaling ablations.
    def start_key(item):
        return (item.get("architecture", model.architecture),
                item.get("scale_residual", model.scale_residual))

    initial = {start_key({}): (weights, metadata["parameters"])}
    starts = {}
    for iteration in settings["iterations"]:
        key = start_key(iteration)
        if key not in initial:
            if "initial" in settings or key not in (("gpt1", False), ("gpt2", False)):
                raise ValueError("Use fresh starts for the normalization controls")
            torch.manual_seed(settings["seed"])
            variant = Config(**{**vars(model), "architecture": key[0], "scale_residual": key[1]})
            control = build_model(variant)
            path = out / f"{key[0]}-unscaled.safetensors"
            save_file(control.state_dict(), path)
            initial[key] = (path, sum(p.numel() for p in control.parameters()))
        path, count = initial[key]
        starts[iteration["name"]] = dict(init_sha256=digest(path), parameters=count)
    if len(initial) > 1:
        metadata["starts"] = starts
    write(out / "metadata.json", metadata)
    common = ["--threads", str(settings["threads"]), "--seed", str(settings["seed"])]
    for index, iteration in enumerate(settings["iterations"]):
        name = iteration["name"]
        if not name.isidentifier() and not name.replace("-", "_").isidentifier():
            raise ValueError("Invalid iteration name")
        config = out / f"{name}.json"
        overrides = {k: iteration[k] for k in ("peak_lr", "rotary", "passes", "architecture", "scale_residual") if k in iteration}
        weights, _ = initial[start_key(iteration)]
        write(config, {**vars(model), **overrides})
        root = out / ("curriculum" if iteration.get("curriculum") else "data")
        training_sources = settings["sources"]
        if settings.get("blend"):
            root = out / "pools" / name
            training_sources = ["blend"]
        for backend in (["python", "rust"] if index % 2 == 0 else ["rust", "python"]):
            print(f"Running {name} / {backend}", flush=True)
            path = out / f"{name}-{backend}"
            python = backend == "python"
            prefix = [sys.executable, "-m", "gpt.train"] if python else [args.binary]
            prefix.extend([*common, "--config", config, "--weights", weights])
            if not python:
                prefix.append("train")
            train = [*prefix, "--metrics", "--root", root, "--output", path,
                     "--steps", str(settings["steps"]), "--eval-every", str(settings["eval_every"]),
                     "--eval-windows", str(settings["eval_windows"]), "--micro-batch", str(settings["micro_batch"]),
                     "--sources", *training_sources]
            if settings.get("ordering"):
                train.extend(["--step-seed", str(settings["seed"])])
            phases = {"train": launch(train, out / f"{path.name}.log")}
            prefix = [sys.executable, "-m", "gpt.measure"] if python else [args.binary]
            prefix.extend([*common, "--config", config, "--weights", path / "weights.safetensors"])
            if not python:
                prefix.append("bench")
            for source in settings["sources"]:
                phases[source] = launch([*prefix, "--input", out / f"{source}.safetensors",
                                         "--batch", str(settings["micro_batch"])], path / f"{source}.jsonl")
            phases["inference"] = launch([*prefix, "--input", out / "prompts.safetensors",
                                          "--generate", str(settings["generated_tokens"])], path / "inference.jsonl")
            if settings.get("ordering"):
                phases["ordering"] = launch([*prefix, "--input", out / "ordering.safetensors",
                                              "--ordering"], path / "ordering.jsonl")
            write(path / "phases.json", phases)
            print(f"Saved {path}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/benchmark.json"))
    parser.add_argument("--root", type=Path, default=Path(os.getenv("FORGE_DATA", "datasets")))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--binary", type=Path, default=Path("rust/target/debug/transformer-forge"))
    run(parser.parse_args())


if __name__ == "__main__":
    main()
