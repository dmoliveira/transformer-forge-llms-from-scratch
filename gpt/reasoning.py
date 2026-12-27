"""Balanced two-hop ordering probe. Synthetic examples stay outside language tests."""
import itertools
import random
from pathlib import Path

import numpy as np
from safetensors.torch import save_file
import torch

from .tokenizer import load_tokenizer


def examples(alphabet, count, seed):
    rng = random.Random(seed)
    triples = list(itertools.permutations(alphabet, 3))
    rng.shuffle(triples)
    for i, (a, b, c) in enumerate(triples[:count]):
        facts = [f"{a} is taller than {b}.", f"{b} is taller than {c}."]
        if i % 2:
            facts.reverse()
        for left, right, answer in [(a, c, "yes"), (c, a, "no")]:
            yield f"{' '.join(facts)} is {left} taller than {right}?", answer


def prepare(out, seed):
    tok = load_tokenizer(Path("datasets"))
    rows = []
    for prompt, answer in examples("stuvwxyz", 128, seed):
        yes, no = (tok.encode(word).ids[0] for word in ("yes", "no"))
        rows.append(tok.encode(prompt).ids + [yes, no, int(answer == "yes")])
    save_file({"ids": torch.tensor(rows)}, out / "ordering.safetensors")
    training = list(examples("abcdefghijklmnopqr", 2048, seed))
    random.Random(seed).shuffle(training)
    text = [f"{q} {a}." for q, a in training]
    return np.array([i for row in tok.encode_batch(text) for i in row.ids], dtype="<u2")


def mix_training(out, sources, ids):
    """Replace the first quarter of each training shard. Preserve all window indices."""
    for name in sources:
        for shard in sorted((out / "data/packed" / name).iterdir()):
            dest = out / "curriculum/packed" / name / shard.name
            dest.mkdir(parents=True)
            for filename in ("manifest.json", "validation.bin"):
                (dest / filename).symlink_to((shard / filename).resolve())
            data = np.fromfile(shard / "train.bin", dtype="<u2")
            n = len(data) // 4
            data[:n] = np.resize(ids, n)
            data.tofile(dest / "train.bin")
