"""Post-training numeric diagnostic, separate from checkpoint selection and test timing."""

import argparse
import subprocess
import time
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

from .benchmark import digest, write
from .dsir_data import check, read
from .dsir_study import BINARY, ENGINES, candidates, checked_metadata, checkpoint
from .model import Config, build_model


def compare_logits(a, b):
    """Measure the whole vocabulary. A shared top token alone is insufficient."""
    if a.shape != b.shape or not torch.isfinite(a).all() or not torch.isfinite(b).all():
        raise ValueError("Incompatible or nonfinite logits")
    delta = (a - b).abs()
    return {
        "count": delta.numel(),
        "max_abs": delta.max().item(),
        "mean_abs": delta.double().mean().item(),
        "nonidentical": int(torch.count_nonzero(delta)),
        "top1_changed": int((a.argmax(-1) != b.argmax(-1)).sum()),
    }


def comparisons(output, cfg, files):
    """Reopen every saved tensor to make the comparison independently replayable."""

    def fetch(label, engine):
        path = check(output / f"{label}-{engine}.safetensors", files[label][engine])
        values = load_file(path)
        if set(values) != {"logits"} or tuple(values["logits"].shape) != (
            1,
            cfg["context"],
            40478,
        ):
            raise ValueError("Expected full-vocabulary logits")
        return values["logits"]

    pairs = {}
    for label in candidates(cfg):
        a, b = (fetch(label, engine) for engine in ENGINES)
        pairs[label + "-runtimes"] = compare_logits(a, b)
        if label.endswith("-python"):
            other = label.removesuffix("-python") + "-rust"
            for engine, left in zip(ENGINES, (a, b), strict=True):
                pairs[f"{label}-{engine}-trainers"] = compare_logits(
                    left, fetch(other, engine)
                )
    return pairs


def replay(root, output, info):
    meta = read(root / "metadata.json")
    cfg = meta["settings"]
    torch.set_num_threads(cfg["threads"])
    if info != read(output / "logits.json"):
        raise ValueError("Logit summary changed")
    for label in candidates(cfg):
        check(checkpoint(root, label, meta), info["files"][label]["weights"])
    if comparisons(output, cfg, info["files"]) != info["pairs"]:
        raise ValueError("Recomputed logits differ")


@torch.no_grad()
def run(root, output):
    meta = checked_metadata(root)
    if (
        output.exists()
        or output.is_symlink()
        or not output.resolve().is_relative_to(Path("runs").resolve())
    ):
        raise ValueError("Choose a fresh private diagnostics folder")
    output.mkdir(mode=0o700)
    cfg = meta["settings"]
    inputs = check(
        root / "validation.safetensors", meta["evaluation"]["validation"]["sha256"]
    )
    check(
        root / "validation-summary.json",
        (root / "selection.sha256").read_text().strip(),
    )
    ids = load_file(inputs)["ids"][0:1, : cfg["context"]].contiguous()
    torch.set_num_threads(cfg["threads"])
    start = time.perf_counter()
    files = {}
    for label in candidates(cfg):
        family = label.split("-")[0]
        config = root / f"{family}-config.json"
        weights = checkpoint(root, label, meta)
        model = build_model(Config.load(config))
        model.load_state_dict(load_file(weights))
        model.eval()
        python = model(ids)
        dest = output / (label + "-python.safetensors")
        save_file({"logits": python}, dest)
        rust_path = output / (label + "-rust.safetensors")
        command = [
            str(BINARY),
            "--config",
            str(config),
            "--weights",
            str(weights),
            "--threads",
            str(cfg["threads"]),
            "--device",
            "cpu",
            "logits",
            "--ids",
            ",".join(map(str, ids[0].tolist())),
            "--output",
            str(rust_path),
        ]
        process = subprocess.run(command, capture_output=True, check=False)
        if process.returncode:
            (output / "failed-worker.log").write_bytes(process.stderr)
            raise RuntimeError("Rust logit diagnostic failed: " + label)
        files[label] = {
            "python": digest(dest),
            "rust": digest(rust_path),
            "weights": digest(weights),
        }
        print("Checked logits", label, flush=True)
    pairs = comparisons(output, cfg, files)
    result = {
        "scope": "Post-training diagnostic on the first validation window only. Independent of validation selection and test metrics.",
        "source_sha256": digest(Path(__file__)),
        "study_source": meta["git_revision"],
        "split_sha256": digest(inputs),
        "row": 0,
        "source": cfg["sources"][0],
        "context": cfg["context"],
        "vocab_size": 40478,
        "forward_calls": 2 * len(files),
        "wall_s": time.perf_counter() - start,
        "files": files,
        "pairs": pairs,
    }
    write(output / "logits.json", result)
    print(
        result["forward_calls"], "extra diagnostic calls, excluded from study timings"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("runs/dsir-001"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run(args.input, args.output)
