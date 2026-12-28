"""Build fresh pairs for frozen RuleTaker classifiers. No model output is read."""

import hashlib
import json
import random
from collections import defaultdict
from pathlib import Path

import numpy as np
from safetensors.numpy import load_file, save_file

from .tokenizer import SHA256, load_tokenizer

CONFIG = Path("configs/calibration-001.json")
PREVIOUS = Path("runs/rules-001")
REPORT = Path("docs/studies/rules-001/report.json")
PACK = Path("packed/ruletaker/v1")
PADDING = 40477


def read(path):
    return json.loads(path.read_text())


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def checked(path, expected):
    if sha(path) != expected:
        raise ValueError("Input changed: " + str(path))
    return path


def unique_theory(header, period):
    """Keep theories with reordered, duplicated or differently cased facts together.

    The pinned GPT tokenizer lowercases. Strip the preceding Facts marker before
    sorting sentences so the first fact is treated like the others.
    """
    if not len(header):
        raise ValueError("Missing facts")
    clauses = set()
    start = 0
    for index, token in enumerate(header):
        if token == period:
            if index > start:
                clauses.add(tuple(map(int, header[start:index])))
            start = index + 1
    if start < len(header):
        clauses.add(tuple(map(int, header[start:])))
    if not clauses:
        raise ValueError("Empty facts")
    return tuple(sorted(clauses))


def signs(tokenizer):
    def encode(text):
        return tokenizer.encode(text).ids

    yes, no = encode("yes"), encode("no")
    if len(yes) != 1 or len(no) != 1 or yes == no:
        raise ValueError("The two labels must be distinct single tokens")
    return {
        "prefix": encode("Facts:"),
        "marker": encode("Claim:"),
        "suffix": encode("Follows?"),
        "period": tokenizer.token_to_id(".</w>"),
        "answers": yes + no,
    }


def describe(prompt, vocab):
    n, m = len(vocab["prefix"]), len(vocab["marker"])
    values = list(map(int, prompt))
    if (
        values[:n] != vocab["prefix"]
        or values[-len(vocab["suffix"]) :] != vocab["suffix"]
    ):
        raise ValueError("Unexpected task prefix or suffix")
    stop = values.index(vocab["marker"][0], n)
    if values[stop : stop + m] != vocab["marker"]:
        raise ValueError("Unrecognized claim")
    return unique_theory(values[n:stop], vocab["period"])


def old_inputs(meta, vocab, cfg):
    """Restore the old active vocabulary and screen even the shortest visible prompt."""
    token_map = load_file(
        checked(PREVIOUS / "vocabulary.safetensors", meta["vocabulary"])
    )["ids"]
    old = set()
    seen = set()
    counts = {}
    for split in ("train", "validation", "test"):
        expected = meta["models"]["256"]["inputs"][split]
        rows = load_file(
            checked(PREVIOUS / "256" / f"ruletaker-{split}.safetensors", expected)
        )["ids"]
        values = rows[:, :-1]
        if split != "test":
            values = token_map[values]
        if not np.all(values[:, -2:] == vocab["answers"]):
            raise ValueError("Historical choices changed")
        if len(values) != meta["stats"][split]["n"] or values.shape[1] != 258:
            raise ValueError("RuleTaker history has an unexpected size")
        keys = set()
        for row in values[:, :-2]:
            key = describe(row[row != PADDING], vocab)
            keys.add(key)
            seen.add(tuple(map(int, row[-min(cfg["widths"]) :])))
        if old & keys:
            raise ValueError("Overlapping earlier theory groups")
        old.update(keys)
        counts[split] = {"rows": len(rows), "distinct_theories": len(keys)}
    return old, seen, counts


def available(path, vocab, cfg):
    values = np.memmap(path, dtype="<u2", mode="r")
    ends = np.flatnonzero(values == PADDING)
    if not len(ends) or ends[-1] != len(values) - 1:
        raise ValueError("Corrupt RuleTaker stream")
    groups = defaultdict(lambda: [[], []])
    cap = max(cfg["widths"])
    for start, end in zip(np.r_[0, ends[:-1] + 1], ends, strict=True):
        if end - 2 - start > cap:
            continue
        if end <= start + 2 or values[end - 1] != vocab["period"]:
            raise ValueError("Missing answer terminator")
        prompt = values[start : end - 2].astype(np.int64)
        yes = int(vocab["answers"].index(int(values[end - 2])) == 0)
        key = describe(prompt, vocab)
        groups[key][yes].append((int(start), prompt))
    return {key: group for key, group in groups.items() if all(group)}


def select(groups, forbidden, seen, cfg, split, vocab):
    """Reject a pair if either visible suffix collides. Never use its scores."""
    width = max(cfg["widths"])
    minimum = min(cfg["widths"])
    count = cfg[split + "_theories"]
    rng = random.Random(cfg["seed"] + int(split == "test"))
    candidates = [k for k in groups if k not in forbidden]
    rng.shuffle(candidates)
    retained, offsets, lengths = [], [], []
    rejects = 0
    for key in candidates:
        pair, positions, short, sizes = [], [], [], []
        for label in rng.sample([0, 1], 2):
            offset, prompt = rng.choice(groups[key][label])
            padded = [PADDING] * (width - len(prompt)) + prompt.tolist()
            short.append(tuple(padded[-minimum:]))
            pair.append(padded + vocab["answers"] + [label])
            sizes.append(len(prompt))
            positions.append(offset)
        if len(set(short)) != 2 or seen.intersection(short):
            rejects += 1
            continue
        forbidden.add(key)
        seen.update(short)
        retained.extend(pair)
        lengths.extend(sizes)
        offsets.extend(positions)
        if len(retained) == 2 * count:
            break
    if len(retained) != 2 * count:
        raise ValueError(
            f"{split} needs {count} theories but has {len(retained) // 2} after screening"
        )
    return (
        np.array(retained, dtype=np.int64),
        offsets,
        lengths,
        {
            "eligible": len(groups),
            "previous_or_reserved": len(groups) - len(candidates),
            "suffix_collisions": rejects,
            "remaining_unexamined": len(candidates) - rejects - count,
            "selected": count,
            "rows": len(retained),
            "complete_by_width": {
                str(w): sum(n <= w for n in lengths) for w in cfg["widths"]
            },
            "prompt_length": {
                "min": min(lengths),
                "max": max(lengths),
                "mean": sum(lengths) / len(lengths),
            },
        },
    )


def build(source, cfg, dest=None):
    meta = read(REPORT)["metadata"]
    manifest = read(source / PACK / "manifest.json")
    if manifest != meta["corpus"] or manifest["tokenizer_sha256"] != SHA256:
        raise ValueError("Corpus differs from frozen study")
    checked(source / "tokenizer.json", SHA256)
    vocab = signs(load_tokenizer(source))
    forbidden, seen, counts = old_inputs(meta, vocab, cfg)
    summary = {"history": counts, "historical_suffixes": len(seen), "splits": {}}
    for split, partition in (("calibration", "validation"), ("test", "test")):
        path = checked(
            source / PACK / (partition + ".bin"), manifest["checksums"][partition]
        )
        rows, positions, lengths, info = select(
            available(path, vocab, cfg), forbidden, seen, cfg, split, vocab
        )
        info["partition"] = partition
        info["packed_sha256"] = sha(path)
        info["positions_sha256"] = hashlib.sha256(
            np.asarray(positions, dtype="<u8").tobytes()
        ).hexdigest()
        if info["positions_sha256"] != cfg[split + "_positions_sha256"]:
            raise ValueError("Selection changed after the preflight")
        if dest is not None:
            folder = dest / split
            folder.mkdir()
            with (folder / "selection.json").open("x") as f:
                json.dump({"positions": positions, "lengths": lengths}, f)
            info["files"] = {}
            for w in cfg["widths"]:
                if len(rows) % cfg["batch"]:
                    raise ValueError("Partial input batch")
                for_engine = np.ascontiguousarray(rows[:, -w - 3 :])
                target = folder / str(w) / "ruletaker-test.safetensors"
                target.parent.mkdir()
                save_file({"ids": for_engine}, target)
                info["files"][str(w)] = sha(target)
        summary["splits"][split] = info
    if len(seen) - summary["historical_suffixes"] != sum(
        x["rows"] for x in summary["splits"].values()
    ):
        raise ValueError("Non-unique retained suffix")
    return summary
