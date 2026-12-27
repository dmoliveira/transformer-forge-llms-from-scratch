"""Check the deterministic data generator against the 512 frozen natural-language claims."""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
from safetensors.numpy import load_file

from .library import checksum
from .proof import Indeterminate, holds, literal, solve
from .tokenizer import SHA256, load_tokenizer


def predict(prompt, tokenizer):
    """The caller supplies only the text before the two choice IDs and the answer bit."""
    prefix, split, tail = (tokenizer.encode(s).ids for s in ("Facts:", "Claim:", "Follows?"))
    ids = prompt.tolist()
    cut = ids.index(split[0])
    while ids[0] == 40477:
        ids.pop(0)
        cut -= 1
    if ids[:2] != prefix or ids[cut : cut + 2] != split or ids[-2:] != tail:
        raise ValueError("Incorrect prompt structure")
    context = tokenizer.decode(ids[2:cut]).replace(" ,", ",").replace(" .", ".")
    query = literal(tokenizer.decode(ids[cut + 2 : -2]))
    try:
        known = solve(context)
    except Indeterminate:
        return None, "abstained"
    verdict = holds(query, known)
    if not verdict:
        kind = "rejected"
    elif query not in known:
        kind = "absent_positive"
    elif known[query].level == 0:
        kind = "fact"
    else:
        kind = "derived"
    return verdict, kind


def audit(root, tokenizer):
    metadata = json.loads((root / "metadata.json").read_text())
    path = root / "256/ruletaker-test.safetensors"
    signature = checksum(path)
    if metadata["models"]["256"]["inputs"]["test"] != signature:
        raise ValueError("The fixed test file has changed")
    rows = load_file(path)["ids"]
    if (
        rows.shape != (512, 259)
        or not np.isin(rows[:, -1], [0, 1]).all()
        or not np.all(rows[::2, -1] + rows[1::2, -1] == 1)
    ):
        raise ValueError("Expected 256 paired theories")
    responses = [predict(r[:-3], tokenizer) for r in rows]
    summary = Counter(kind for _, kind in responses)
    correct = np.array(
        [
            guess is not None and guess == bool(t)
            for (guess, _), t in zip(responses, rows[:, -1], strict=True)
        ]
    )
    return {
        "method": "Fixed English grammar and exhaustive forward inference",
        "data_sha256": signature,
        "tokenizer_sha256": SHA256,
        "questions": len(rows),
        "correct": int(correct.sum()),
        "both_correct": int(correct.reshape(-1, 2).all(axis=1).sum()),
        "theories": len(rows) // 2,
        "abstentions": summary["abstained"],
        "categories": summary,
        "code": {name: checksum(Path(name)) for name in ("gpt/proof.py", "gpt/proof_check.py")},
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, default=Path("runs/rules-001"))
    parser.add_argument("--data", type=Path, default=Path("datasets/extended/deduction"))
    parser.add_argument("--output", type=Path, default=Path("docs/proof-check.json"))
    args = parser.parse_args()
    result = audit(args.study, load_tokenizer(args.data))
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(result)
