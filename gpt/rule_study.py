"""Compare context lengths on matched RuleTaker questions, one positive and one negative per theory."""

import argparse
import platform
import random
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file, save_file

from .adapt import KEY, compress, restore
from .benchmark import digest, launch, write
from .choice_study import order
from .deduction import PACK, SOURCE, SPLITS
from .download import resolve_run
from .report import read
from .tokenizer import SHA256, load_tokenizer


def sample_pairs(data, tokenizer, count, limit, rng):
    """Use only complete source prompts. Keep the labels outside the model input."""
    claim = tokenizer.encode("Claim:").ids
    words = [tokenizer.encode(word).ids for word in ("yes", "no")]
    suffix = tokenizer.encode("Follows?").ids
    if (len(claim), len(suffix), len(words[0]), len(words[1])) != (2, 2, 1, 1):
        raise ValueError("Expected the Forge tokenizer")
    answers = [a[0] for a in words]
    end = np.flatnonzero(data == 40477)
    markers = np.flatnonzero(data == claim[0])
    if (
        len(end) != len(markers)
        or not len(end)
        or end[-1] != len(data) - 1
        or np.any(data[markers + 1] != claim[1])
        or not np.all(data[end[:, None] + np.array([-4, -3])] == suffix)
        or not np.isin(data[end - 2], answers).all()
    ):
        raise ValueError("Unexpected RuleTaker format")
    groups = defaultdict(lambda: [[], []])
    for start, marker, stop in zip(np.r_[0, end[:-1] + 1], markers, end, strict=True):
        if not start < marker < stop - 4:
            raise ValueError("Claim marker must fall within its theory")
        if stop - 2 - start <= limit:
            label = int(data[stop - 2] == answers[0])
            groups[data[start:marker].tobytes()][label].append((start, marker, stop - 2))
    eligible = [k for k, (negative, positive) in groups.items() if negative and positive]
    selection = rng.sample(eligible, count)
    rows, literal, lengths = [], [], []
    for key in selection:
        for label in rng.sample([0, 1], 2):
            start, marker, stop = rng.choice(groups[key][label])
            fact_tokens = data[start + 2 : marker].tolist()
            question = data[marker + 2 : stop - 2].tolist()
            # Literal baseline requires a complete sentence, including its final full stop.
            period = tokenizer.token_to_id(".</w>")
            match = any(
                (i == 0 or fact_tokens[i - 1] == period)
                and fact_tokens[i : i + len(question)] == question
                for i in range(len(fact_tokens))
            )
            literal.append(match)
            n = stop - start
            lengths.append(n)
            rows.append([40477] * (limit - n) + data[start:stop].tolist() + answers + [label])
    return torch.tensor(rows, dtype=torch.long), set(selection), np.array(literal), np.array(lengths)


def prepare(source, root, settings, tokenizer):
    packed = source / PACK
    manifest = read(packed / "manifest.json")
    if manifest["source"] != SOURCE or manifest["tokenizer_sha256"] != SHA256:
        raise ValueError("Source mismatch")
    limit = max(settings["contexts"])
    data, stats, groups = {}, {}, set()
    for i, split in enumerate(SPLITS):
        file = packed / f"{split}.bin"
        if digest(file) != manifest["checksums"][split]:
            raise ValueError("Packed RuleTaker data changed")
        rows, theories, match, lengths = sample_pairs(
            np.memmap(file, dtype="<u2", mode="r"),
            tokenizer,
            settings["theories"][split],
            limit,
            random.Random(settings["seed"] + i),
        )
        if groups & theories:
            raise ValueError("A theory is present in multiple splits")
        groups.update(theories)
        data[split] = rows
        yes = rows[:, -1].bool().numpy()
        stats[split] = dict(
            theories=len(theories),
            n=len(rows),
            literal_accuracy=100 * float((match == yes).mean()),
            explicit_positive=int((match & yes).sum()),
            implicit_positive=int((~match & yes).sum()),
            prompt_length=dict(
                min=int(lengths.min()), max=int(lengths.max()), mean=float(lengths.mean())
            ),
            fits={str(w): int((lengths <= w).sum()) for w in settings["contexts"]},
        )
        if split == "test":
            save_file(
                {"literal": torch.tensor(match), "lengths": torch.tensor(lengths)},
                root / "strata.safetensors",
            )
    # Use a fixed training/validation vocabulary even when a shorter prefix hides certain tokens.
    vocab, mapped = compress({s: data[s] for s in ("train", "validation")})
    for width in settings["contexts"]:
        folder = root / str(width)
        folder.mkdir()
        hashes = {}
        for split in SPLITS:
            tensor = (data if split == "test" else mapped)[split][:, -width - 3 :].contiguous()
            file = folder / f"ruletaker-{split}.safetensors"
            save_file({"ids": tensor}, file)
            hashes[split] = digest(file)
        write(folder / "inputs.json", hashes)
    save_file({"ids": vocab}, root / "vocabulary.safetensors")
    return vocab, stats, manifest


def initialize(root, source, settings, binary):
    parent = resolve_run(settings["initial"])
    parent_config = read(parent / "config.json")
    if not parent_config["rotary"]:
        raise ValueError("Only RoPE models can ignore the learned position table")
    root.mkdir(parents=True)
    vocab, stats, manifest = prepare(source, root, settings, load_tokenizer(source))
    original = load_file(parent / "weights.safetensors")
    models = {}
    for width in settings["contexts"]:
        p = root / str(width)
        config = {
            **parent_config,
            "context": width,
            "dropout": settings["dropout"],
            "peak_lr": settings["peak_lr"],
            "batch_size": settings["batch"],
            "warmup": settings["warmup"],
        }
        write(p / "config.json", config)
        state = original.copy()
        positions = state["positions.weight"]
        if width < positions.size(0):
            raise ValueError("Use at least the pretraining context")
        state["positions.weight"] = torch.nn.functional.pad(
            positions, (0, 0, 0, width - positions.size(0))
        )
        save_file(state, p / "parent.safetensors")
        state[KEY] = original[KEY].index_select(0, vocab)
        save_file(state, p / "compact.safetensors")
        models[str(width)] = dict(
            config=config,
            inputs=read(p / "inputs.json"),
            active_rows=len(vocab),
            initial=digest(p / "parent.safetensors"),
            compact=digest(p / "compact.safetensors"),
        )
    code = [
        "gpt/rule_study.py",
        "gpt/decide.py",
        "gpt/model.py",
        "gpt/train.py",
        "gpt/adapt.py",
        "gpt/deduction.py",
        "rust/src/decide.rs",
        "rust/src/main.rs",
        "rust/src/model.rs",
        "rust/Cargo.lock",
    ]
    meta = dict(
        settings=settings,
        corpus=manifest,
        models=models,
        stats=stats,
        device="cpu",
        dtype="float32",
        torch=torch.__version__,
        python=platform.python_version(),
        system=platform.system(),
        machine=platform.machine(),
        rust=subprocess.check_output(["rustc", "--version"], text=True).strip(),
        binary=digest(binary),
        initial=digest(parent / "weights.safetensors"),
        strata=digest(root / "strata.safetensors"),
        vocabulary=digest(root / "vocabulary.safetensors"),
        label="yes/no",
        prefix_pad_id=40477,
        warmup_batches=3,
        optimizer="Adam",
        betas=[0.9, 0.999],
        epsilon=1e-8,
        grad_clip=1.0,
        schedule="linear warmup, cosine decay",
        rss_interval_ms=10,
        sources={p: digest(Path(p)) for p in code},
    )
    write(root / "metadata.json", meta)
    return meta


def worker(root, width, kind, engine, meta, binary, checkpoint, extra):
    p = root / str(width)
    settings = meta["settings"]
    key = f"{width}-{engine}-{kind}"
    receipt = root / f"{key}.json"
    log = root / f"{key}.jsonl"
    if receipt.exists():
        info = read(receipt)
        if info["weights"] != digest(checkpoint) or info["log"] != digest(log):
            raise ValueError("Recorded artifact changed")
        return
    print(key, flush=True)
    cmd = [sys.executable, "-m", "gpt.decide"] if engine == "python" else [binary]
    cmd += [
        "--threads",
        str(settings["threads"]),
        "--config",
        p / "config.json",
        "--weights",
        checkpoint,
        "--seed",
        str(settings["seed"]),
    ]
    if engine == "rust":
        cmd.append("decide")
    cmd += ["--task", "ruletaker", "--shortlist", "--data", p, "--batch", str(settings["batch"]), *extra]
    info = launch(cmd, log)
    info.update(weights=digest(checkpoint), log=digest(log))
    write(receipt, info)


def experiment(args):
    cfg = read(args.config)
    if (
        cfg["contexts"] != [32, 128, 256]
        or min(cfg["steps"], cfg["eval_every"], cfg["threads"], cfg["batch"]) < 1
        or (2 * cfg["theories"]["test"]) % cfg["batch"]
    ):
        raise ValueError("Use the paired context recipe")
    torch.set_num_threads(cfg["threads"])
    root, binary = args.output, args.binary
    meta = initialize(root, args.data, cfg, binary)
    vocab = load_file(root / "vocabulary.safetensors")["ids"]
    for i, width in enumerate(cfg["contexts"]):
        p = root / str(width)
        for engine in order(i):
            local = p / f"{engine}-compact.safetensors"
            final = p / f"{engine}.safetensors"
            worker(root, width, "parent", engine, meta, binary, p / "parent.safetensors", [])
            flags = [
                "--output",
                local,
                "--steps",
                str(cfg["steps"]),
                "--eval-every",
                str(cfg["eval_every"]),
                "--active-rows",
                str(len(vocab)),
            ]
            worker(root, width, "train", engine, meta, binary, p / "compact.safetensors", flags)
            state = load_file(local)
            state[KEY] = restore(state[KEY], load_file(p / "parent.safetensors")[KEY], vocab)
            save_file(state, final)
            worker(root, width, "test", engine, meta, binary, final, [])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, default=Path("rust/target/debug/transformer-forge"))
    parser.add_argument("--data", type=Path, default=Path("datasets/extended/deduction"))
    parser.add_argument("--config", type=Path, default=Path("configs/ruletaker.json"))
    parser.add_argument("--output", type=Path, required=True)
    experiment(parser.parse_args())
