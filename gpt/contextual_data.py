"""Build matched two-example prompts and exclude all earlier RuleTaker theories."""

import hashlib
import json
from pathlib import Path

import numpy as np
from safetensors.numpy import save_file

from .calibration_data import (
    CONFIG as PRIOR_CONFIG,
)
from .calibration_data import (
    PACK,
    PADDING,
    REPORT,
    available,
    checked,
    describe,
    old_inputs,
    read,
    select,
    sha,
    signs,
)
from .tokenizer import SHA256, load_tokenizer

CONFIG = Path("configs/contextual-001.json")
PRIOR = Path("docs/studies/calibration-001/report.json")
# Label values here express claim truth, independent of the displayed answer token.
PROMPTS = {
    "none": ((), False),
    "positive-first": ((1, 0), False),
    "negative-first": ((0, 1), False),
    "swap-positive-first": ((1, 0), True),
    "swap-negative-first": ((0, 1), True),
}


def digest(positions):
    return hashlib.sha256(np.asarray(positions, dtype="<u8").tobytes()).hexdigest()


def history(source, cfg, vocab):
    previous = read(PRIOR)
    original = read(REPORT)["metadata"]
    old_cfg = read(PRIOR_CONFIG)
    if previous["metadata"]["settings"] != old_cfg or previous["metadata"][
        "previous_sha256"
    ] != sha(REPORT):
        raise ValueError("Previous experiment changed")
    manifest = read(source / PACK / "manifest.json")
    if (
        manifest != original["corpus"]
        or manifest["tokenizer_sha256"] != SHA256
        or cfg["widths"] != [max(old_cfg["widths"])]
        or cfg["suffix"] != min(old_cfg["widths"])
    ):
        raise ValueError("Unexpected corpus or context")
    paths = {
        k: checked(source / PACK / (k + ".bin"), v)
        for k, v in manifest["checksums"].items()
    }
    blocked, seen, counts = old_inputs(original, vocab, old_cfg)
    for split, bank in (("calibration", "validation"), ("test", "test")):
        groups = available(paths[bank], vocab, old_cfg)
        _, positions, _, info = select(groups, blocked, seen, old_cfg, split, vocab)
        if (
            digest(positions) != old_cfg[split + "_positions_sha256"]
            or digest(positions)
            != previous["metadata"]["inputs"]["splits"][split]["positions_sha256"]
        ):
            raise ValueError("Cannot reconstruct calibration history")
        counts["calibration-001-" + split] = {
            "distinct_theories": info["selected"],
            "rows": len(positions),
        }
    return counts, groups, blocked, seen, paths


def suffix(prompt, n):
    return tuple(([PADDING] * n + list(map(int, prompt)))[-n:])


def demonstrations(path, vocab, cfg, blocked, seen):
    """Choose distinct compact examples by length then offset, without model scores."""
    data = np.memmap(path, dtype="<u2", mode="r")
    limit = cfg["training_prefix_records"]
    ends = np.flatnonzero(data == PADDING)[:limit]
    if len(ends) != limit:
        raise ValueError("Incomplete demonstration pool")
    candidates = {0: [], 1: []}
    for i, end in enumerate(ends):
        start = 0 if not i else int(ends[i - 1] + 1)
        if int(data[end - 1]) != vocab["period"]:
            raise ValueError("Missing demonstration stop")
        label = int(vocab["answers"].index(int(data[end - 2])) == 0)
        candidates[label].append((int(end - 2 - start), start))
    demos, positions = {}, []
    for label in (1, 0):
        for length, offset in sorted(candidates[label]):
            prompt = data[offset : offset + length].tolist()
            key = describe(prompt, vocab)
            short = suffix(prompt, cfg["suffix"])
            if key not in blocked and short not in seen:
                demos[label] = prompt
                positions.append(offset)
                seen.add(short)
                blocked.add(key)
                break
        else:
            raise ValueError("No unused training example")
    return demos, positions


def prefix_for(vocab, demos, name):
    order, swap = PROMPTS[name]
    prefix = []
    for truth in order:
        yes = truth ^ int(swap)
        prefix.extend(demos[truth] + [vocab["answers"][1 - yes], vocab["period"]])
    return prefix


def packed(prefix, rows, width, answers, swap):
    """Keep physical [yes, no] and the last non-padding position fixed."""
    values = []
    for prompt, truth in rows:
        size = len(prefix) + len(prompt)
        if size > width or not prompt or PADDING in prompt or PADDING in prefix:
            raise ValueError("Invalid or overlong input")
        values.append(
            [PADDING] * (width - size) + prefix + prompt + answers + [truth ^ int(swap)]
        )
    return np.asarray(values, dtype=np.int64)


def build(source, cfg, root=None):
    checked(source / "tokenizer.json", SHA256)
    tok = load_tokenizer(source)
    vocab = signs(tok)
    counts, groups, blocked, seen, paths = history(source, cfg, vocab)
    prior_count, prior_seen = len(blocked), len(seen)
    demos, offsets = demonstrations(paths["train"], vocab, cfg, blocked, seen)
    (width,) = cfg["widths"]
    header = len(prefix_for(vocab, demos, "positive-first"))
    unused = {k: g for k, g in groups.items() if k not in blocked}
    eligible = {}
    excluded = 0
    for key, both in unused.items():
        fits = [
            [(pos, q) for pos, q in group if len(q) + header <= width] for group in both
        ]
        excluded += sum(len(a) - len(b) for a, b in zip(both, fits, strict=True))
        if all(fits):
            eligible[key] = fits
    rows, positions, lengths, info = select(
        eligible,
        blocked,
        seen,
        {**cfg, "widths": [cfg["suffix"], width]},
        "test",
        vocab,
    )
    if len(seen) - prior_seen != len(rows) + 2:
        raise ValueError("Visible suffix collision")
    questions = [
        (r[width - n : width].tolist(), int(r[-1]))
        for r, n in zip(rows, lengths, strict=True)
    ]
    # The dummy loss target never enters a model. Neutral rows have no task label.
    neutral = [
        (
            vocab["prefix"]
            + tok.encode(s).ids
            + vocab["marker"]
            + tok.encode(s).ids
            + vocab["suffix"],
            0,
        )
        for s in cfg["placeholders"]
    ]
    if len({tuple(row) for row, _ in neutral}) != len(neutral):
        raise ValueError("Placeholders must tokenize differently")
    pins = {
        "demo_positions_sha256": digest(offsets),
        "test_positions_sha256": digest(positions),
    }
    summary = {
        "history": counts,
        "excluded_theories": prior_count,
        "excluded_suffixes": prior_seen,
        "demo_tokens": [len(demos[y]) + 2 for y in (1, 0)],
        "prefix_tokens": header,
        "eligible_before_history": len(groups),
        "available_before_length": len(unused),
        "overlong_claims": excluded,
        "excluded_for_length": len(unused) - len(eligible),
        "selection": info,
        **pins,
        "test_length_sha256": digest(lengths),
        "neutral_lengths": [len(p) for p, _ in neutral],
        "splits": {},
    }
    if root is None:
        return summary
    if any(cfg[k] != v for k, v in pins.items()):
        raise ValueError("Input draws changed after preflight")
    with (root / "positions.json").open("x") as handle:
        json.dump({"demo": offsets, "test": positions, "lengths": lengths}, handle)
    for name, (_, swap) in PROMPTS.items():
        prefix = prefix_for(vocab, demos, name)
        for split, bank in (("neutral", neutral), ("test", questions)):
            matrix = packed(prefix, bank, width, vocab["answers"], swap)
            key = split + "-" + name
            path = root / key / "ruletaker-test.safetensors"
            path.parent.mkdir()
            save_file({"ids": matrix}, path)
            summary["splits"][key] = {
                "sha256": sha(path),
                "rows": len(bank),
                "visible_tokens": int((matrix[:, :-3] != PADDING).sum()),
                "padded_tokens": width * len(bank),
                "prefix_tokens": len(prefix),
            }
    return summary
