"""Fetch a named Transformer Forge checkpoint and verify it before use."""
import argparse
import hashlib
from pathlib import Path

import requests

HUB = "https://huggingface.co/dmztheone/transformer-forge-gpt1-2.7m/resolve/eb1c0deaa3b1e9ea6e73b8a7fedf20bbcd82ba76/"
HASHES = {name: digest for digest, name in
          (line.split() for line in Path(__file__).with_name("SHA256SUMS").read_text().splitlines())}


def download(name):
    root = Path("runs/hub") / name
    config = "lower-lr.json" if name.startswith("lower-lr") else "config.json"
    for remote, local in [(config, "config.json"), (name + ".safetensors", "weights.safetensors")]:
        response = requests.get(HUB + remote, timeout=90)
        response.raise_for_status()
        if hashlib.sha256(response.content).hexdigest() != HASHES[remote]:
            raise ValueError(f"Checksum mismatch for {remote}")
        root.mkdir(parents=True, exist_ok=True)
        path = root / local
        if path.exists() and path.read_bytes() != response.content:
            raise FileExistsError(path)
        path.write_bytes(response.content)
    print(f"Verified {root}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name", choices=[Path(n).stem for n in HASHES if n.endswith(".safetensors")])
    download(parser.parse_args().name)
