"""Fetch a named Transformer Forge checkpoint and verify it before use."""
import argparse
import hashlib
import sys
from pathlib import Path

import requests

HUB = "https://huggingface.co/dmztheone/transformer-forge-gpt1-2.7m/resolve/54bf341badb80c470078872c483cd9229c392080/"
GPT2_HUB = "https://huggingface.co/dmztheone/transformer-forge-gpt2-mini/resolve/5f0d9f66e2d64eddc2a9bea660f9893fc3466f6e/"
HASHES = {name: digest for digest, name in
          (line.split() for line in Path(__file__).with_name("SHA256SUMS").read_text().splitlines())}


CHECKPOINTS = tuple(Path(n).stem for n in HASHES if n.endswith(".safetensors"))


def config_name(name):
    if name + ".json" in HASHES:
        return name + ".json"
    return "lower-lr.json" if name.startswith("lower-lr") else "config.json"


def download(name, cache=Path("runs/hub")):
    """Return the verified local run directory. Never overwrite modified files."""
    if name not in CHECKPOINTS:
        raise ValueError(f"Unknown checkpoint {name!r}. Choose from {', '.join(CHECKPOINTS)}")
    root = cache / name
    config = config_name(name)
    base = GPT2_HUB if name.startswith("gpt2-") else HUB
    for remote, local in [(config, "config.json"), (name + ".safetensors", "weights.safetensors")]:
        path = root / local
        if path.exists():
            if hashlib.sha256(path.read_bytes()).hexdigest() != HASHES[remote]:
                raise ValueError(f"Checksum mismatch at {path}. Move the file before retrying.")
            continue
        print(f"Downloading {remote} from Hugging Face", file=sys.stderr)
        response = requests.get(base + remote, timeout=90)
        response.raise_for_status()
        if hashlib.sha256(response.content).hexdigest() != HASHES[remote]:
            raise ValueError(f"Checksum mismatch for {remote}")
        root.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as output:
            output.write(response.content)
    return root


def resolve_run(value):
    if value.startswith("hf:"):
        return download(value.removeprefix("hf:"))
    return Path(value)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name", choices=CHECKPOINTS)
    print(f"Verified {download(parser.parse_args().name)}")
