"""Use the published GPT-1 BPE vocabulary and merges, with fast normalization."""

import hashlib
from pathlib import Path

import requests
from tokenizers import Tokenizer

REVISION = "1e0d4f3028acbffb47fe933cea64619c5ec1a002"
URL = f"https://huggingface.co/openai-community/openai-gpt/resolve/{REVISION}/tokenizer.json"
SHA256 = "ad8b2a00566d1cce8f64b3bb73243c716ddb130ef09ae073cecf217c84cc42d3"


def load_tokenizer(root: Path):
    path = root / "tokenizer.json"
    if not path.exists():
        response = requests.get(URL, timeout=60)
        response.raise_for_status()
        if hashlib.sha256(response.content).hexdigest() != SHA256:
            raise ValueError("Unexpected tokenizer content")
        root.mkdir(parents=True, exist_ok=True)
        path.write_bytes(response.content)
    if hashlib.sha256(path.read_bytes()).hexdigest() != SHA256:
        raise ValueError(f"Invalid tokenizer checksum: {path}")
    return Tokenizer.from_file(str(path))
