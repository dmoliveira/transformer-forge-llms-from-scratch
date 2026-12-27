"""Test recognition of two required properties from RuleTaker derivations.

The model judges synthetic, single-step evidence sets. It never sees a theorem
prover, the original claims or their labels. All conditions restart from the
same parent. Test goals are withheld as complete unordered pairs.
"""

import argparse
import platform
import random
import subprocess
from dataclasses import replace
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

from .adapt import KEY, compress, restore
from .benchmark import digest, write
from .choice_study import order
from .download import resolve_run
from .model import Config
from .proof import PROPERTIES
from .proof_data import PACK, SOURCE
from .report import read
from .rule_study import worker
from .tasks import encode
from .tokenizer import SHA256, load_tokenizer

METHODS = ("words", "rename", "distractors")
SPLITS = ("train", "validation", "test")
SLOTS = ("red", "green", "blue", "quiet")
BLOCK = 16


def split_goals(keys, cfg):
    """Reserve validation and test goals before constructing any counterexamples."""
    goals = [(a, b) for a, b, _ in keys]
    count = cfg["held_out"]
    if (
        count < 1
        or len(goals) <= 2 * count
        or len(set(goals)) != len(goals)
        or any(a >= b or a not in PROPERTIES or b not in PROPERTIES or n < 1 for a, b, n in keys)
    ):
        raise ValueError("Invalid pairs of required properties")
    random.Random(cfg["data_seed"]).shuffle(goals)
    return {"train": goals[2 * count :], "validation": goals[count : 2 * count], "test": goals[:count]}


def canonical(items):
    """Substitute property names in order of first use, keeping repetitions."""
    seen = {}
    result = []
    for key in items:
        if key == "empty":
            result.append(key)
            continue
        if key not in seen:
            seen[key] = SLOTS[len(seen)]
        result.append(seen[key])
    return result


def prompt(facts, needs, rename):
    if len(facts) != 3 or len(needs) != 2 or len(set(needs)) != 2:
        raise ValueError("Expected two required properties and three evidence slots")
    items = [*facts, *needs]
    a, b, c, d, e = canonical(items) if rename else items
    return f"given {a} and {b} and {c}. need {d} and {e}. follows?"


def cases(goals, rng, extra):
    """Cross the goal order, evidence order and position removed in the near miss."""
    for goal in goals:
        other = [word for word in PROPERTIES if word not in goal]
        for required in (goal, goal[::-1]):
            for visible in (goal, goal[::-1]):
                for missing in range(2):
                    replacement, distractor = rng.sample(other, 2)
                    absent = list(visible)
                    absent[missing] = replacement
                    slot = rng.randrange(3)
                    for pair in rng.sample((visible, absent), 2):
                        facts = list(pair)
                        if extra:
                            facts.insert(slot, distractor)
                        else:
                            facts.append("empty")
                        yield facts, required


def examples(goals, seed):
    result = {}
    for i, split in enumerate(SPLITS):
        simple = list(cases(goals[split], random.Random(seed + i), False))
        extra = list(cases(goals[split], random.Random(seed + i), True))
        for method in METHODS:
            entries = simple
            if split == "test" or (split == "train" and method == "distractors"):
                entries = simple + extra
            result[method, split] = [
                (prompt(facts, need, method != "words"), "yes" if set(need) <= set(facts) else "no")
                for facts, need in entries
            ]
    return result


def setup(folder, data, cfg, binary):
    info = read(data / PACK / "manifest.json")
    path = data / "requirements.json"
    if (
        info["source"] != SOURCE
        or info["tokenizer_sha256"] != SHA256
        or digest(path) != info["requirements_sha256"]
        or "test" in info["tokens"]
    ):
        raise ValueError("Unexpected proof corpus")
    goals = split_goals(read(path), cfg)
    questions = examples(goals, cfg["data_seed"])
    tok = load_tokenizer(data)
    rows = {k: encode(pairs, tok) for k, pairs in questions.items()}
    widths = {t.size(1) - 3 for t in rows.values()}
    if len(widths) != 1:
        raise ValueError("All methods must have equal prompt length")
    vocab, mapped = compress({k: r for k, r in rows.items() if k[1] != "test"})
    parent = resolve_run(cfg["initial"])
    config = replace(
        Config.load(parent / "config.json"),
        dropout=cfg["dropout"],
        batch_size=cfg["batch"],
        peak_lr=cfg["peak_lr"],
        warmup=cfg["warmup"],
    )
    folder.mkdir(parents=True)
    write(folder / "config.json", vars(config))
    state = load_file(parent / "weights.safetensors")
    state[KEY] = state[KEY].index_select(0, vocab)
    save_file(state, folder / "compact.safetensors")
    save_file({"ids": vocab}, folder / "vocabulary.safetensors")
    stats = {}
    for method in METHODS:
        root = folder / method
        root.mkdir()
        stats[method] = {}
        for split in SPLITS:
            key = (method, split)
            matrix = rows[key] if split == "test" else mapped[key]
            out = root / f"ruletaker-{split}.safetensors"
            save_file({"ids": matrix}, out)
            stats[method][split] = {
                "rows": len(matrix),
                "sha256": digest(out),
                "unique": len({q for q, _ in questions[key]}),
            }
    files = [
        "gpt/step_study.py",
        "gpt/proof.py",
        "gpt/proof_data.py",
        "gpt/tasks.py",
        "gpt/rule_study.py",
        "gpt/adapt.py",
        "gpt/model.py",
        "gpt/train.py",
        "gpt/decide.py",
        "rust/src/decide.rs",
        "rust/src/model.rs",
        "rust/src/main.rs",
        "rust/Cargo.lock",
    ]
    metadata = {
        "settings": cfg,
        "config": vars(config),
        "requirements_sha256": digest(path),
        "tokenizer_sha256": SHA256,
        "counts": {s: len(goals[s]) for s in SPLITS},
        "inputs": stats,
        "input_width": widths.pop(),
        "group_size": BLOCK,
        "active_rows": len(vocab),
        "initial": digest(parent / "weights.safetensors"),
        "compact": digest(folder / "compact.safetensors"),
        "vocabulary": digest(folder / "vocabulary.safetensors"),
        "sources": {k: digest(Path(k)) for k in files},
        "binary": digest(binary),
        "device": "cpu",
        "dtype": "float32",
        "system": platform.system(),
        "machine": platform.machine(),
        "torch": torch.__version__,
        "python": platform.python_version(),
        "rust": subprocess.check_output(["rustc", "--version"], text=True).strip(),
        "optimizer": "Adam",
        "betas": [0.9, 0.999],
        "epsilon": 1e-8,
        "grad_clip": 1.0,
        "schedule": "linear warmup, cosine decay",
        "label": "yes/no",
        "warmup_batches": 3,
        "rss_interval_ms": 10,
        "objective": "two required properties",
    }
    write(folder / "metadata.json", metadata)
    return metadata


def experiment(args):
    cfg = read(args.config)
    if (
        tuple(cfg["methods"]) != METHODS
        or cfg["held_out"] != 16
        or len(set(cfg["seeds"])) != len(cfg["seeds"])
        or cfg["batch"] != 16
        or min(cfg["steps"], cfg["threads"], cfg["eval_every"]) < 1
    ):
        raise ValueError("Use the paired verification recipe")
    torch.set_num_threads(cfg["threads"])
    root, binary = args.output, args.binary
    meta = setup(root, args.data, cfg, binary)
    original = resolve_run(cfg["initial"]) / "weights.safetensors"
    vocab = load_file(root / "vocabulary.safetensors")["ids"]
    for i, seed in enumerate(cfg["seeds"]):
        settings = {"settings": {**cfg, "seed": seed}}
        for j, method in enumerate(METHODS):
            key = f"{method}-{seed}"
            p = root / key
            p.mkdir()
            (p / "config.json").hardlink_to(root / "config.json")
            for split in SPLITS:
                name = f"ruletaker-{split}.safetensors"
                (p / name).hardlink_to(root / method / name)
            for engine in order(i + j):
                if (
                    digest(original) != meta["initial"]
                    or digest(root / "compact.safetensors") != meta["compact"]
                ):
                    raise ValueError("Starting checkpoint changed")
                small = p / f"{engine}-compact.safetensors"
                full = p / f"{engine}.safetensors"
                flags = [
                    "--steps",
                    str(cfg["steps"]),
                    "--eval-every",
                    str(cfg["eval_every"]),
                    "--active-rows",
                    str(len(vocab)),
                    "--output",
                    small,
                ]
                worker(root, key, "train", engine, settings, binary, root / "compact.safetensors", flags)
                state = load_file(small)
                state[KEY] = restore(state[KEY], load_file(original)[KEY], vocab)
                save_file(state, full)
                worker(root, key, "test", engine, settings, binary, full, [])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=Path("datasets/extended/proofs"))
    p.add_argument("--config", type=Path, default=Path("configs/proof-steps.json"))
    p.add_argument("--binary", type=Path, default=Path("rust/target/debug/transformer-forge"))
    p.add_argument("--output", type=Path, required=True)
    experiment(p.parse_args())
