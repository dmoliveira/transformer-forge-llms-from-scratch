"""Make one seeded CPU initialization for matched Python and Rust training."""

import argparse
import hashlib
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from safetensors.torch import save_file

from .model import Config, build_model


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def initialize(config, seed, output):
    """Generate the requested state and allow only an identical existing file."""
    if output.suffix != ".safetensors" or output.is_symlink():
        raise ValueError("Use a regular .safetensors output file")
    output.parent.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=output.parent) as temp:
        candidate = Path(temp) / "initial.safetensors"
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed)
            with torch.device("cpu"):
                save_file(build_model(config).state_dict(), candidate)
        expected = digest(candidate)
        try:
            # Create the destination only once. Readers never see a partial file.
            os.link(candidate, output)
        except FileExistsError:
            if output.is_symlink() or not output.is_file() or digest(output) != expected:
                raise FileExistsError(
                    "A different start already exists. Choose a new output file."
                ) from None
    return expected


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=73)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    print(initialize(Config.load(args.config), args.seed, args.output), args.output)
