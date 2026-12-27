"""Verify Python and Rust inference on the same tensors and token IDs."""

import argparse
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import torch
from safetensors.torch import load_file

from .model import Config, build_model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--binary", default="rust/target/debug/transformer-forge")
    args = parser.parse_args()
    torch.set_num_threads(4)
    config = args.run / "config.json"
    weights = args.run / "weights.safetensors"
    model = build_model(Config.load(config))
    model.load_state_dict(load_file(weights))
    model.eval()
    ids = [42, 125, 901, 40477, 271, 70, 1, 2]
    with torch.inference_mode():
        expected = model(torch.tensor([ids]))
    with TemporaryDirectory() as directory:
        output = Path(directory) / "logits.safetensors"
        subprocess.run([
            args.binary, "--config", config, "--weights", weights, "logits",
            "--ids", ",".join(map(str, ids)), "--output", output,
        ], check=True)
        actual = load_file(output)["logits"]
    torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)
    print(f"Compared {actual.numel():,} logits. Maximum absolute error: {(expected - actual).abs().max().item():.3g}")


if __name__ == "__main__":
    main()
