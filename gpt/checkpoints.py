"""Generate the browser catalogue from the same checkpoint pins as both native clients."""

import argparse
import json
import re
from pathlib import Path

from .download import CHECKPOINTS, GPT2_HUB, HASHES, HUB, config_name
from .tokenizer import SHA256, URL

SITE = Path("docs/checkpoints.json")
# Prefix, menu label, training description, language benchmark.
SERIES = (
    ("stories-10k", "TinyStories · Python · 10k", "10,000 updates on TinyStories", 2),
    ("blend12", "GPT-1 · 12 sources", "12,000 earlier updates + 1,600 on the 12-source mix", 5),
    ("practice-arithmetic", "GPT-1 · arithmetic practice", "Experimental: 800 answer-token updates · language loss increased", "practice-001"),
    ("rehearsal-mixed", "GPT-1 · 50/50 rehearsal", "Experimental: mixed arithmetic and language · language loss increased versus parent", "rehearsal-001"),
    ("gpt2-rotary-rehearsal-mixed", "GPT-2 · 50/50 rehearsal", "Experimental: mixed arithmetic and language · language loss increased versus parent", "rehearsal-001"),
    ("gpt2-rotary-practice-arithmetic", "GPT-2 · arithmetic practice", "Experimental: 800 answer-token updates · language loss increased", "practice-001"),
    ("gpt2-rotary-blend12", "GPT-2 · 12 sources", "400 rotary updates + 1,600 on the 12-source mix", 6),
    ("gpt2-rotary", "GPT-2 RoPE", "400 updates from scratch · four sources · rotary positions", 4),
    ("gpt2", "GPT-2 Mini", "400 updates from scratch · four sources · pre-norm and scaled residuals", 4),
    (
        "mixed",
        "Four sources",
        "10k story updates + 2k on stories, Wikipedia, books and educational web text",
        2,
    ),
    ("baseline", "Baseline", "300 updates on TinyStories and Wikipedia", 1),
    ("lower-lr", "Lower LR", "300 updates on TinyStories and Wikipedia · lower rate", 1),
)


def catalog():
    entries = []
    for prefix, label, description, suite in SERIES:
        for name in sorted(CHECKPOINTS):
            if name != prefix and name not in {prefix + "-python", prefix + "-rust"}:
                continue
            second = name.startswith("gpt2-")
            filename = name + ".safetensors"
            config = config_name(name)
            engine = "" if name == prefix else " · " + name.split("-")[-1].title()
            entry = {
                "name": name,
                "title": label + engine,
                "description": description,
                "architecture": "gpt2" if second else "gpt1",
                "rotary": name.startswith("gpt2-rotary-"),
                "context": 32,
                "size": 10773320 if second else 10772648,
                "parameters": 2692736 if second else 2692608,
                "hub": GPT2_HUB if second else HUB,
                "sha256": HASHES[filename],
                "config": config,
                "config_sha256": HASHES[config],
                "experiment": f"paired-{suite:03d}" if isinstance(suite, int) else suite,
            }
            if not re.fullmatch(
                r"https://huggingface[.]co/[-\w.]+/[-\w.]+/resolve/[0-9a-f]{40}/", entry["hub"]
            ):
                raise ValueError("Pin an immutable model revision")
            if any(not re.fullmatch("[a-f0-9]{64}", entry[k]) for k in ("sha256", "config_sha256")):
                raise ValueError("Invalid public digest")
            entries.append(entry)
    if sorted(e["name"] for e in entries) != sorted(CHECKPOINTS):
        raise ValueError("Define exactly one browser recipe for each Mini release")
    return {"models": entries, "tokenizer": {"url": URL, "sha256": SHA256}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="Update the checked-in registry")
    args = parser.parse_args()
    text = json.dumps(catalog(), indent=2, ensure_ascii=False) + "\n"
    if args.write:
        SITE.write_text(text)
    if not SITE.is_file() or SITE.read_text() != text:
        raise SystemExit("Browser catalogue is stale. Run python -m gpt.checkpoints --write")
    print(f"Verified {len(CHECKPOINTS)} published checkpoint entries")
