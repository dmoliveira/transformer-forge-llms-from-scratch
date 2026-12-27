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
    parser.add_argument("--greedy", action="store_true", help="Measure greedy generation in batches")
    parser.add_argument("--kv-cache", action="store_true")
    parser.add_argument("--cpu-clock", action="store_true", help="Measure CPU time per greedy batch")
    args = parser.parse_args()
    if args.cpu_clock and not args.greedy:
        parser.error("--cpu-clock requires --greedy")
    if args.kv_cache and not args.greedy:
        parser.error("--kv-cache requires --greedy")
    if args.greedy and (args.ordering or not args.generate or args.generate < 1 or args.batch < 1):
        parser.error("Choose greedy decoding with positive batch and generation sizes")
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
            for margin, answer in zip((choices[:, 0] - choices[:, 1]).tolist(), batch[:, -1].tolist()):
                print(json.dumps(dict(margin=margin, answer=answer)))
    elif args.greedy:
        if len(ids) % args.batch or ids.ndim != 2 or not 0 < ids.size(1) <= model.config.context:
            parser.error("Use complete equal-sized prompt batches")
        for i in range(-3, len(ids) // args.batch):
            start_idx = max(i, 0) * args.batch
            state = ids[start_idx : start_idx + args.batch]
            cpu_start = time.process_time_ns() if args.cpu_clock else None
            start = time.perf_counter()
            cache = [] if args.kv_cache else None
            for j in range(args.generate):
                token = model.next_logits(state, cache).argmax(1, keepdim=True)
                state = torch.cat([state, token], 1)
                if not j:
                    first = (time.perf_counter() - start) * 1000
            ms = (time.perf_counter() - start) * 1000
            cpu_ms = (time.process_time_ns() - cpu_start) / 1e6 if args.cpu_clock else None
            if i >= 0:
                row = dict(
                    ms=ms, first_ms=first, index=start_idx, tokens=state[:, -args.generate :].tolist()
                )
                if args.cpu_clock:
                    row["cpu_ms"] = cpu_ms
                print(json.dumps(row))
    elif args.generate:
        for i in range(-3, len(ids)):
            prompt = ids[max(0, i)].unsqueeze(0)
            start = time.perf_counter()
            tokens = model.sample(prompt, args.generate, 0.8, 40)
            ms = (time.perf_counter() - start) * 1000
            if i >= 0:
                print(json.dumps(dict(ms=ms, tokens=tokens[0, -args.generate :].tolist())))
    else:
        if (ids.ndim != 2 or not len(ids) or args.batch < 1 or
                not 1 <= ids.size(1) - 1 <= model.config.context):
            parser.error("Expected one or more next-token targets within the model context")
        for window in ids.split(args.batch):
            target = window[:, 1:].reshape(-1)
            start = time.perf_counter()
            logits = model(window[:, :-1]).flatten(0, 1)
            loss = F.cross_entropy(logits, target).item()
            ms = (time.perf_counter() - start) * 1000
            hits = logits.topk(5).indices == target[:, None]
            print(
                json.dumps(
                    dict(
                        ms=ms,
                        loss=loss,
                        top1=hits[:, 0].sum().item(),
                        top5=hits.sum().item(),
                        tokens=target.numel(),
                    )
                )
            )


if __name__ == "__main__":
    main()
