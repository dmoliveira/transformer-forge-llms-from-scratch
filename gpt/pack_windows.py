"""Read each required source once and retain just the selected train and validation windows."""

import argparse
from bisect import bisect_right
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import re
import shutil
from tempfile import TemporaryDirectory

import numpy as np
from safetensors.numpy import save_file
import torch

from .model import Config
from .tokenizer import SHA256


def checksum(file):
    with file.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def extract(source, expected_hash, count, windows, selected, chunk_bytes=4 * 1024 * 1024):
    """Sweep a packed uint16 stream with enough overlap for windows spanning reads."""
    width = windows.shape[1]
    if chunk_bytes < 2 * width or chunk_bytes % 2:
        raise ValueError("Use whole tokens and a buffer at least one window wide")
    remaining = sorted(selected, reverse=True)
    if (
        not remaining
        or remaining[-1][0] < 0
        or remaining[0][0] + width > count
        or source.stat().st_size != 2 * count
    ):
        raise ValueError("Invalid offsets or stream length")
    sha = hashlib.sha256()
    stop = 0
    overlap = b""
    with source.open("rb") as reader:
        while chunk := reader.read(chunk_bytes):
            sha.update(chunk)
            base = stop - len(overlap) // 2
            stop += len(chunk) // 2
            block = overlap + chunk
            ids = np.frombuffer(block, dtype="<u2")
            while remaining and remaining[-1][0] + width <= stop:
                start, index = remaining.pop()
                windows[index] = ids[start - base : start - base + width]
            overlap = block[-2 * (width - 1) :]
    if remaining or stop != count or sha.hexdigest() != expected_hash:
        raise ValueError(f"Input checksum or window count changed for {source.name}")


def select(records, split, shape, seed, balanced=False):
    """Match Windows.batch with --step-seed and one microbatch per effective batch."""
    ends = np.cumsum([x["tokens"][split] - shape[-1] + 1 for x in records]).tolist()
    if not ends or any(b <= a for a, b in zip([0] + ends, ends)):
        raise ValueError("Sources must each contain a complete window")
    total = ends[-1]
    selections = defaultdict(list)
    if balanced:
        n = shape[0] * (shape[1] if split == "train" else 1)
        if n < len(records):
            raise ValueError("Balanced sampling requires at least one window per stream in both splits")
        gen = torch.Generator().manual_seed(seed)
        # Use complete rounds, then the first streams for a partial round. Shuffle training slots.
        order = torch.randperm(n, generator=gen).tolist() if split == "train" else list(range(n))
        for i, end in enumerate(ends):
            size = end - (ends[i - 1] if i else 0)
            slots = order[i :: len(records)]
            if split == "train":
                starts = torch.randint(size, (len(slots),), generator=gen).tolist()
            else:
                if len(slots) > size:
                    raise ValueError("Too few distinct validation starts for balanced sampling")
                starts = [j * size // len(slots) for j in range(len(slots))]
            selections[i] = list(zip(starts, slots, strict=True))
        return selections
    if split == "train":
        gen = torch.Generator()
        indices = (
            offset
            for step in range(1, shape[0] + 1)
            for offset in torch.randint(
                total, (shape[1],), generator=gen.manual_seed(seed + step)
            ).tolist()
        )
    else:
        indices = (i * total // shape[0] for i in range(shape[0]))
    for row, offset in enumerate(indices):
        i = bisect_right(ends, offset)
        start = offset - (ends[i - 1] if i else 0)
        selections[i].append((start, row))
    return selections


def pack(root, sources, config, output, steps, seed, eval_windows, balanced=False):
    """Publish a private plan atomically. Never replace a plan belonging to another recipe."""
    if min(steps, eval_windows, config.context, config.batch_size) < 1:
        raise ValueError("Choose positive dimensions and counts")
    if (
        not sources
        or len(sources) != len(set(sources))
        or any(not re.fullmatch("[a-z0-9_]+", k) for k in sources)
    ):
        raise ValueError("Choose distinct stream identifiers")
    inventory = json.loads((root / "inventory.json").read_text())["sources"]
    if not set(sources) <= set(inventory):
        raise ValueError("Unknown stream for this inventory")
    records = [inventory[k] for k in sources]
    if any(item["tokenizer_sha256"] != SHA256 for item in records):
        raise ValueError("Unexpected tokenizer")
    plan = output / "windows.safetensors"
    shapes = {
        "train": [steps, config.batch_size, config.context + 1],
        "validation": [eval_windows, config.context + 1],
    }
    spec = dict(
        sources=list(sources),
        tokenizer_sha256=SHA256,
        shapes=shapes,
        step_seed=seed,
        hashes=[x["checksums"] for x in records],
        torch=str(torch.__version__),
        version=1,
    )
    if balanced:
        spec["sampling"] = "balanced"
        if min(steps * config.batch_size, eval_windows) < len(sources):
            raise ValueError("Balanced sampling requires at least one window per stream in both splits")
    if output.exists() or output.is_symlink():
        meta = output / "manifest.json"
        if (
            not (output.is_symlink() or plan.is_symlink() or meta.is_symlink())
            and meta.is_file()
            and plan.is_file()
        ):
            prior = json.loads(meta.read_text())
            if spec == prior["recipe"] and checksum(plan) == prior["sha256"]:
                return prior
        raise FileExistsError("Use a different output directory for a different or invalid plan")
    output.parent.mkdir(parents=True, exist_ok=True)
    nbytes = (steps * config.batch_size + eval_windows) * (config.context + 1) * 8
    if shutil.disk_usage(output.parent).free < nbytes + 4096:
        raise ValueError("Insufficient room for the plan")
    tables = {}
    counts = {}
    for split, shape in shapes.items():
        offsets = select(records, split, shape, seed, balanced)
        table = np.empty(shape, dtype=np.int64)
        counts[split] = {k: len(offsets.get(j, ())) for j, k in enumerate(sources)}
        for i, selected in offsets.items():
            file = root / "packed" / sources[i] / "v1" / (split + ".bin")
            extract(
                file,
                records[i]["checksums"][split],
                records[i]["tokens"][split],
                table.reshape(-1, shape[-1]),
                selected,
            )
        if table.max() >= config.vocab_size:
            raise ValueError("Token outside vocabulary")
        tables[split] = table
    with TemporaryDirectory(dir=output.parent) as folder:
        stage = Path(folder) / "plan"
        stage.mkdir()
        file = stage / plan.name
        save_file(tables, file)
        meta = dict(recipe=spec, windows=counts, bytes=file.stat().st_size, sha256=checksum(file))
        (stage / "manifest.json").write_text(json.dumps(meta, indent=2) + "\n")
        stage.rename(output)
    return meta


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("datasets/combined"))
    p.add_argument("--sources", nargs="+", required=True)
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--step-seed", type=int, default=73)
    p.add_argument("--steps", type=int, required=True)
    p.add_argument("--eval-windows", type=int, default=4)
    p.add_argument("--balanced", action="store_true", help="Distribute windows equally across streams")
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    torch.set_num_threads(1)
    info = pack(
        a.root,
        a.sources,
        Config.load(a.config),
        a.output,
        a.steps,
        a.step_seed,
        a.eval_windows,
        a.balanced,
    )
    print(f"Verified {info['bytes']:,} bytes in {a.output / 'windows.safetensors'}")
    print("Windows by source", json.dumps(info["windows"]))
