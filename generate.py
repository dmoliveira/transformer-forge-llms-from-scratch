"""Sample from the weights saved by train.py."""

import argparse

import torch

from model import TinyGPT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prompt")
    parser.add_argument("--bytes", type=int, default=120)
    parser.add_argument("--temperature", type=float, default=0.8)
    args = parser.parse_args()
    if not args.prompt or args.bytes < 1 or args.temperature <= 0:
        parser.error("Use a nonempty prompt, a positive byte count and a positive temperature")

    torch.set_num_threads(2)
    model = TinyGPT()
    model.load_state_dict(torch.load("tiny-gpt.pt", map_location="cpu", weights_only=True))
    model.eval()
    print(model.generate(args.prompt, args.bytes, args.temperature))


if __name__ == "__main__":
    main()
