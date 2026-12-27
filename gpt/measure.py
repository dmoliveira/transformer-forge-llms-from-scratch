"""Measure CPU evaluation or warmed generation using the same inputs as Rust."""

import argparse
import json
import time

import torch
from torch.nn import functional as F
from safetensors.torch import load_file

from .model import Config, build_model


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--weights", required=True)
    parser.add_argument("--input", required=True)
    parser.add_argument("--ordering", action="store_true")
    parser.add_argument("--generate", type=int)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    model = build_model(Config.load(args.config))
    model.load_state_dict(load_file(args.weights))
    model.eval()
    ids = load_file(args.input)["ids"]
    torch.manual_seed(args.seed)
    if args.ordering:
        for batch in ids.split(args.batch):
            scores = model(batch[:, :-3], last_only=True)[:, 0]
            choices = scores.gather(1, batch[:, -3:-1])
            for margin, answer in zip((choices[:, 0]-choices[:, 1]).tolist(), batch[:, -1].tolist()):
                print(json.dumps(dict(margin=margin, answer=answer)))
    elif args.generate:
        for i in range(-3, len(ids)):
            prompt = ids[max(0, i)].unsqueeze(0)
            start = time.perf_counter()
            tokens = model.sample(prompt, args.generate, 0.8, 40)
            ms = (time.perf_counter() - start) * 1000
            if i >= 0:
                print(json.dumps(dict(ms=ms, tokens=tokens[0, -args.generate:].tolist())))
    else:
        for window in ids.split(args.batch):
            target = window[:, 1:].reshape(-1)
            start = time.perf_counter()
            logits = model(window[:, :-1]).flatten(0, 1)
            loss = F.cross_entropy(logits, target).item()
            ms = (time.perf_counter() - start) * 1000
            hits = logits.topk(5).indices == target[:, None]
            print(json.dumps(dict(ms=ms, loss=loss, top1=hits[:, 0].sum().item(),
                                  top5=hits.sum().item(), tokens=target.numel())))


if __name__ == "__main__":
    main()
