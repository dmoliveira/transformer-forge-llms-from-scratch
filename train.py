"""Train on short, generated sentences and evaluate on held-out combinations."""

import argparse
from itertools import product

import torch
from torch.nn import functional as F

from model import TinyGPT


def corpus():
    names = ["Ada", "Mira", "Leo", "Noah", "Iris", "Sam", "Tess", "Omar"]
    objects = ["map", "key", "book", "shell", "stone", "coin", "letter", "ring"]
    places = ["garden", "tower", "forest", "library", "cave", "harbor", "attic", "market"]
    lines = [
        f"{name} found a {item} in the {place}.\n"
        for name, item, place in product(names, objects, places)
    ]
    order = torch.randperm(len(lines), generator=torch.Generator().manual_seed(42))
    data = torch.tensor(list("".join(lines[i] for i in order.tolist()).encode("utf-8")))
    # Split at a sentence boundary, before drawing overlapping windows.
    boundary = (data[: int(0.9 * len(data))] == 10).nonzero()[-1].item() + 1
    return data[:boundary], data[boundary:]


def batch(data, context, size=16):
    starts = torch.randint(len(data) - context, (size, 1))
    windows = data[starts + torch.arange(context + 1)]
    return windows[:, :-1], windows[:, 1:]


def loss(model, inputs, targets):
    logits = model(inputs)
    return F.cross_entropy(logits.flatten(0, 1), targets.flatten())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=800)
    parser.add_argument("--prompt", default="Ada found a")
    parser.add_argument("--temperature", type=float, default=0.8)
    args = parser.parse_args()
    if args.steps < 1 or not args.prompt or args.temperature <= 0:
        parser.error("Use positive steps and temperature and a nonempty prompt")

    torch.set_num_threads(2)
    torch.manual_seed(42)
    train, validation = corpus()
    model = TinyGPT()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.003)
    held_out = batch(validation, model.context, size=64)
    print(f"Parameters: {sum(p.numel() for p in model.parameters()):,}", flush=True)
    for step in range(args.steps + 1):
        if step:
            optimizer.zero_grad()
            objective = loss(model, *batch(train, model.context))
            objective.backward()
            optimizer.step()
        if step % 100 == 0 or step == args.steps:
            with torch.no_grad():
                value = loss(model, *held_out).item()
            print(f"Step {step:4d} | validation loss {value:.3f}", flush=True)

    torch.save(model.state_dict(), "tiny-gpt.pt")
    print(model.generate(args.prompt, count=120, temperature=args.temperature))


if __name__ == "__main__":
    main()
