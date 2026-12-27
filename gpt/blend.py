"""Nested training pools with identical validation and test targets across mixtures."""
import argparse
import json
from pathlib import Path

import numpy as np

from .library import SOURCES, checksum

CORE = ("tinystories", "wiki", "books", "edu")
# Each successive intervention replaces one distinct slice of the original pool.
REPLACEMENTS = {
    "literature": {"openbooks": 200000, "pg19": 200000},
    "math": {"finemath": 400000, "openmath": 400000, "gsm8k": 200000},
    "logic": {"synlogic": 260000, "arc_easy": 100000, "arc_hard": 40000},
}
POOL = 4_000_000


def choose_windows(name, ids, used, pool, width=33):
    """Prefer answer tails for Q&A and interior windows for web/book text."""
    result = []
    ends = np.flatnonzero(ids == 40477)
    if len(ends) != 256:
        raise ValueError(f"Invalid held-out size: {name}")
    starts = np.r_[0, ends[:-1]+1]
    fallbacks = 0
    for start, end in zip(starts, ends):
        slack = int(end-start) - width
        if slack < 0:
            raise ValueError(f"Short document for {name}")
        preferred = slack//2 if name in ("pg19","openbooks","finemath") else slack
        for shift in range(slack + 1):
            left = int(start) + (preferred - shift) % (slack + 1)
            row = ids[left:left+width]
            key = row.tobytes()
            if key in used or key in pool:
                continue
            used.add(key)
            result.extend((row, np.array([40477], dtype="<u2")))
            fallbacks += int(shift != 0)
            break
        else:
            raise ValueError(f"No unique held-out window in {name}, document {len(result)//2}")
    return np.concatenate(result), fallbacks


def link_sources(base, library, output):
    """Preserve the previous four test sets. Filter exact overlaps in new windows."""
    links = {}
    training = []
    quotas = {k: POOL//4 for k in CORE}
    for replacements in REPLACEMENTS.values():
        quotas.update(replacements)
    used = set()
    for name in (*CORE, *SOURCES):
        path = (base if name in CORE else library) / "packed" / name
        manifest, = path.glob("*/manifest.json")
        source = manifest.parent
        links[name] = source.resolve()
        if name in CORE:
            held = np.fromfile(source / "validation.bin", dtype="<u2").reshape(256,65)
            used.update(row[:33].tobytes() for row in held)
        else:
            for split, expected in json.loads(manifest.read_text())["checksums"].items():
                if checksum(source / f"{split}.bin") != expected:
                    raise ValueError(f"Packed checksum mismatch for {name}/{split}")
        training.append(sample(np.memmap(source/"train.bin", dtype="<u2", mode="r"), quotas[name]).tobytes())
    pool = b"".join(training)
    directory = output / "packed"
    directory.mkdir(parents=True)
    for name, source in links.items():
        if name in CORE:
            (directory / name).symlink_to(source.parent, target_is_directory=True)
            continue
        target = directory / name / "study"
        target.mkdir(parents=True)
        (target / "train.bin").symlink_to(source / "train.bin")
        ids = np.fromfile(source / "validation.bin", dtype="<u2")
        windows, fallbacks = choose_windows(name, ids, used, pool)
        windows.tofile(target / "validation.bin")
        info = json.loads((source / "manifest.json").read_text())
        info["tokens"]["validation"] = len(windows)
        info["checksums"]["validation"] = checksum(target / "validation.bin")
        info["window_fallbacks"] = fallbacks
        (target / "manifest.json").write_text(json.dumps(info, indent=2) + "\n")
        print(name, "window substitutions", fallbacks, flush=True)


def sample(data, count):
    """Uniformly spaced contiguous excerpts without repeating IDs."""
    if len(data) < count:
        raise ValueError("Insufficient training IDs for blend")
    pieces = max(1, count // 5000)
    return np.concatenate([data[i * len(data) // pieces: i * len(data) // pieces +
                                (i+1)*count//pieces - i*count//pieces] for i in range(pieces)])


def validation(data, names, per_source, context):
    rows = []
    for name in names:
        path, = (data / name).glob("*/validation.bin")
        ids = np.fromfile(path, dtype="<u2")
        ends = np.flatnonzero(ids == 40477)
        starts = np.r_[0, ends[:-1] + 1]
        eligible = starts[ends-starts > context]
        if len(eligible) < per_source:
            raise ValueError(f"Too few validation rows in {name}")
        for i in range(per_source):
            start = eligible[i*len(eligible)//per_source]
            rows.append(ids[start:start+context+1])
    # Windows.batch(fixed=True) divides len(ids)-context into equal strides.
    return np.concatenate([*rows, np.zeros(context, dtype="<u2")])


def build_pools(out, settings, context):
    names = settings["sources"]
    if names != list((*CORE, *SOURCES)) or settings["eval_windows"] % len(names):
        raise ValueError("Use all 12 sources and equal validation counts")
    iterations = [i["name"] for i in settings["iterations"]]
    if iterations != ["base", *REPLACEMENTS]:
        raise ValueError("Expected nested base, literature, math and logic blends")
    data = out / "data/packed"
    valid = validation(data, names, settings["eval_windows"] // len(names), context)

    def take(name, count):
        path, = (data / name).glob("*/train.bin")
        return sample(np.memmap(path, dtype="<u2", mode="r"), count)

    # Interleave 5,000-token blocks so each replacement displaces equal core shares.
    core = np.stack([take(name, POOL//4).reshape(-1, 5000) for name in CORE], axis=1)
    pool = core.reshape(-1)
    counts = {name: POOL//4 for name in CORE}
    end = POOL
    result = {}
    for stage in iterations:
        replacement = REPLACEMENTS.get(stage, {})
        size = sum(replacement.values())
        if size:
            if size % 20000:
                raise ValueError("Replace whole rounds of core blocks")
            pool[end-size:end] = np.concatenate([take(k, v) for k, v in replacement.items()])
            end -= size
            for name in CORE:
                counts[name] -= size // 4
            counts.update(replacement)
        directory = out / "pools" / stage / "packed/blend/v1"
        directory.mkdir(parents=True)
        pool.tofile(directory / "train.bin")
        valid.tofile(directory / "validation.bin")
        result[stage] = dict(tokens=counts.copy(), train_sha256=checksum(directory / "train.bin"),
                             validation_sha256=checksum(directory / "validation.bin"))
        (directory / "manifest.json").write_text(json.dumps(result[stage], indent=2) + "\n")
    return result


def replay_exposure(folder, metadata, config):
    """Reconstruct target counts from the per-step CPU sampler, including boundary crossings."""
    import hashlib
    import torch
    settings = metadata["settings"]
    if not settings.get("ordering") or config["batch_size"] != settings["micro_batch"]:
        raise ValueError("Replay requires per-step seeding and one microbatch per update")
    if metadata["torch"] != torch.__version__:
        raise ValueError("Replay with the same Torch version as training")
    model_context = config["context"]
    rng = torch.Generator(device="cpu")
    starts = np.concatenate([torch.randint(POOL-model_context, (config["batch_size"],),
                            generator=rng.manual_seed(settings["seed"]+step)).numpy()
                            for step in range(1, settings["steps"]+1)])
    targets = starts[:, None] + np.arange(1, model_context+1)
    names = settings["sources"]
    by_token = np.tile(np.repeat(np.arange(len(CORE), dtype=np.uint8),5000), POOL//20000)
    end = POOL
    result = {}
    for stage, spec in metadata["pools"].items():
        file = folder / "pools" / stage / "packed/blend/v1/train.bin"
        if spec["train_sha256"] != checksum(file):
            raise ValueError("Training pool changed")
        additions = REPLACEMENTS.get(stage, {})
        end -= sum(additions.values())
        cursor = end
        for key, n in additions.items():
            by_token[cursor:cursor+n] = names.index(key)
            cursor += n
        if np.bincount(by_token, minlength=len(names)).tolist() != [spec["tokens"].get(k,0) for k in names]:
            raise ValueError("Cannot reconcile blend and replay")
        counts = np.bincount(by_token[targets].flatten(), minlength=len(names))
        result[stage] = dict(zip(names, counts.tolist()))
    return dict(targets=result, starts_sha256=hashlib.sha256(starts.astype("<i8").tobytes()).hexdigest(),
                windows=len(starts), unique_starts=len(np.unique(starts)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=Path("runs/mix-extended"))
    parser.add_argument("--library", type=Path, default=Path("datasets/extended"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    link_sources(args.base, args.library, args.output)
