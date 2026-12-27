"""Short, paired decisions for decoders with 32-token contexts.

The last three columns are the yes ID, no ID and a binary target. They are
never part of the input. Splits are made on premises before making questions.
"""
import argparse
import hashlib
import itertools
import json
from pathlib import Path
import random
import re
from tempfile import TemporaryDirectory

import torch
from safetensors.torch import save_file

from .reasoning import examples
from .tokenizer import load_tokenizer, SHA256

TASKS = ("ordering", "boolean", "addition")
SEED = 73


def canonical(prompt):
    """Rename single-letter entities in order of first occurrence without using labels."""
    mapping = {}

    def replace(match):
        return mapping.setdefault(match[0], chr(97 + len(mapping)))

    return re.sub(r"\b[a-z]\b", replace, prompt)


def ordering(split):
    if split == "test":
        yield from examples("stuvwxyz", 128, SEED)
        return
    data = list(examples("abcdefghijklmnopqr", 2304, SEED))
    yield from (data[:4096] if split == "train" else data[4096:])


def boolean(split):
    # Six input bits, three inner gates and two outer gates, all fully bracketed.
    pool = list(itertools.product((0, 1), repeat=11))
    random.Random(SEED).shuffle(pool)
    selection = {"train": pool[:-256], "validation": pool[-256:-128], "test": pool[-128:]}
    for bits in selection[split]:
        nodes = [(str(b), b) for b in bits[:6]]
        for op in bits[6:]:
            (lhs, a), (rhs, b) = nodes.pop(0), nodes.pop(0)
            gate, value = ("and", a & b) if op else ("or", a | b)
            nodes.append((f"( {lhs} {gate} {rhs} )", value))
        expr, result = nodes[0]
        for choice in (0, 1):
            yield f"is {expr} equal to {choice}?", "yes" if result == choice else "no"


def addition(split):
    # Withhold unordered operand pairs, including their commuted forms.
    rng = random.Random(SEED)
    pairs = list(itertools.combinations_with_replacement(range(1, 24), 2))
    rng.shuffle(pairs)
    selection = {"train": pairs[:-64], "validation": pairs[-64:-32], "test": pairs[-32:]}
    for a, b in selection[split]:
        if rng.randrange(2):
            a, b = b, a
        for offset in (-2, -1, 1, 2):
            for word, positive in [("more", offset < 0), ("less", offset > 0)]:
                yield f"is {a} plus {b} {word} than {a+b+offset}?", "yes" if positive else "no"


def encode(rows, tok):
    prompts, labels = zip(*rows)
    answers = [tok.encode(w).ids for w in ("yes", "no")]
    if any(len(row) != 1 for row in answers):
        raise ValueError("Both answer choices must have one ID")
    choices = [row[0] for row in answers]
    ids = [row.ids + choices + [int(label == "yes")]
           for row, label in zip(tok.encode_batch(list(prompts)), labels)]
    if len({len(r) for r in ids}) != 1 or len(ids[0]) > 35:
        raise ValueError(f"Variable or long prompt: {sorted(set(len(r)-3 for r in ids))}")
    if any(a[-1] + b[-1] != 1 for a, b in zip(ids[::2], ids[1::2], strict=True)):
        raise ValueError("Expected balanced pairs")
    return torch.tensor(ids, dtype=torch.int64)


def build(output, tokenizer):
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        work = Path(tmp) / "pairs"
        work.mkdir()
        meta = dict(seed=SEED, tokenizer_sha256=SHA256, splits={})
        for split in ("train", "validation", "test"):
            info = {}
            for fn in (ordering, boolean, addition):
                name = fn.__name__
                rows = list(fn(split))
                variants = {name: rows}
                if name == "ordering":
                    variants["aliased"] = [(canonical(q), a) for q, a in rows]
                    if split == "test":
                        variants["reversed"] = [
                            (q.replace("taller", "shorter", 2), "no" if a == "yes" else "yes")
                            for q, a in rows]
                        variants["aliased_reversed"] = [(canonical(q), a) for q, a in variants["reversed"]]
                for tag, data in variants.items():
                    tensor = encode(data, tokenizer)
                    path = work / f"{tag}-{split}.safetensors"
                    save_file({"ids": tensor}, path)
                    info[tag] = dict(rows=len(tensor), prompt_tokens=tensor.shape[1]-3,
                                     sha256=hashlib.sha256(path.read_bytes()).hexdigest())
            meta["splits"][split] = info
        (work / "manifest.json").write_text(json.dumps(meta, indent=2) + "\n")
        work.rename(output)
    return meta


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--root", type=Path, default=Path("datasets"))
    args = parser.parse_args()
    print(build(args.output, load_tokenizer(args.root)))
