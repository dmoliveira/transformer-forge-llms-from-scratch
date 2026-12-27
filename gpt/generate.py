"""Generate a continuation from either backend's GPT-1 checkpoint."""

import argparse
import json
import os
import subprocess
from pathlib import Path

import torch
from safetensors.torch import load_file

from .download import resolve_run
from .model import Config, build_model
from .tokenizer import load_tokenizer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", help="Local run folder or hf:stories-10k")
    parser.add_argument("prompt")
    parser.add_argument("--root", type=Path, default=Path(os.getenv("FORGE_DATA", "datasets")))
    parser.add_argument("--length", type=int, default=48)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=40)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--rust", type=Path, help="use this Rust executable for sampling")
    parser.add_argument("--kv-cache", action="store_true", help="Reuse attention until the context window slides")
    args = parser.parse_args()
    try:
        args.run = resolve_run(args.run)
    except (ValueError, OSError) as error:
        parser.error(str(error))
    torch.set_num_threads(4)
    config = Config.load(args.run / "config.json")
    tokenizer = load_tokenizer(args.root)
    ids = tokenizer.encode(args.prompt).ids
    if not ids or args.length < 1 or args.temperature <= 0 or not 1 <= args.top_k <= config.vocab_size:
        parser.error("Expected a tokenizable prompt, positive length and temperature, and valid top-k")
    weights = args.run / "weights.safetensors"
    if args.rust:
        result = subprocess.check_output([
            args.rust, "--config", args.run / "config.json", "--weights", weights,
            "--seed", str(args.seed), "sample", "--ids", ",".join(map(str, ids)),
            "--length", str(args.length), "--temperature", str(args.temperature),
            "--top-k", str(args.top_k), *(["--kv-cache"] if args.kv_cache else []),
        ])
        tokens = json.loads(result)
    else:
        model = build_model(config)
        model.load_state_dict(load_file(weights))
        torch.manual_seed(args.seed)
        tokens = model.sample(torch.tensor([ids]), args.length, args.temperature, args.top_k, cache=[] if args.kv_cache else None)[0].tolist()
    print(tokenizer.decode(tokens))


if __name__ == "__main__":
    main()
