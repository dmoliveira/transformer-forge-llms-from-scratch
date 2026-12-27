"""Regenerate static, shareable benchmark reports from completed experiment logs."""

import argparse
import hashlib
import json
import math
from pathlib import Path
from statistics import mean
import shutil

from .benchmark import digest, write


def read(path):
    return json.loads(path.read_text())


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def timing(values):
    """Nearest-rank percentiles, in milliseconds, from unrounded observations."""
    ordered = sorted(values)
    if not ordered or any(not math.isfinite(x) or x <= 0 for x in ordered):
        raise ValueError("Missing or invalid latency observations")
    return dict(n=len(ordered), mean_ms=mean(ordered), total_ms=sum(ordered),
                **{f"p{p}": ordered[math.ceil(len(ordered) * p / 100) - 1] for p in (50, 95, 99)})


def quality(data):
    count = sum(x["tokens"] for x in data)
    loss = sum(x["tokens"] * x["loss"] for x in data) / count
    return dict(tokens=count, loss=loss, perplexity=math.exp(loss), bits_per_token=loss / math.log(2),
                top1=100 * sum(x["top1"] for x in data) / count,
                top5=100 * sum(x["top5"] for x in data) / count,
                latency=timing([x["ms"] for x in data]))


def inference_log(path):
    return path / ("inference-seeded.jsonl" if (path / "inference-seeded.json").exists() else "inference.jsonl")


def export_log(source, destination, *, hash_outputs):
    """Keep local generations private while allowing across-run equality checks."""
    if not hash_outputs or source.name not in {"inference.jsonl", "inference-seeded.jsonl"}:
        shutil.copyfile(source, destination)
        return
    lines = []
    for observation in rows(source):
        tokens = observation["tokens"]
        if (set(observation) != {"ms", "tokens"} or not isinstance(tokens, list)
                or not tokens or any(type(n) is not int or n < 0 for n in tokens)):
            raise ValueError("Unexpected local inference record")
        timing([observation["ms"]])
        encoded = json.dumps(tokens, separators=(",", ":")).encode("ascii")
        lines.append(json.dumps(dict(ms=observation["ms"], output_tokens=len(tokens),
                                     output_sha256=hashlib.sha256(encoded).hexdigest())))
    if not lines:
        raise ValueError("Empty inference log")
    destination.write_text("\n".join(lines) + "\n")


def summarize(path, config, settings):
    trace = rows(path / "metrics.jsonl")
    train = [x for x in trace if "train_loss" in x]
    validation = [x for x in trace if "val_loss" in x]
    if [x["step"] for x in train] != list(range(1, settings["steps"] + 1)):
        raise ValueError(f"Missing training steps in {path}")
    if validation[0]["step"] != 0 or validation[-1]["step"] != settings["steps"]:
        raise ValueError(f"Missing validation endpoints in {path}")
    phases = read(path / "phases.json")
    size = settings["micro_batch"] * config["context"]
    tests = {name: rows(path / f"{name}.jsonl") for name in settings["sources"]}
    if any(x["tokens"] != size for batches in tests.values() for x in batches):
        raise ValueError("Unexpected test batch size")
    expected = settings["test_windows_per_source"] * config["context"]
    if any(sum(x["tokens"] for x in batches) != expected for batches in tests.values()):
        raise ValueError("Incomplete test data")
    result = {key: quality(data) for key, data in tests.items()}
    combined = quality([x for batches in tests.values() for x in batches])
    inference = rows(inference_log(path))
    if (path / "inference-seeded.json").exists():
        phases["inference"] = read(path / "inference-seeded.json")
    if len(inference) != settings["requests"] or any(
        len(x["tokens"]) != settings["generated_tokens"] for x in inference
    ):
        raise ValueError("Incomplete inference data")
    generation = timing([x["ms"] for x in inference])
    training = timing([x["train_ms"] for x in train])
    tokens = len(train) * config["context"] * config["batch_size"]
    generated = [i for x in inference for i in x["tokens"]]
    groups = [train[i:i+25] for i in range(0, len(train), 25)]
    return dict(config=config, phases=phases, weights_sha256=digest(path / "weights.safetensors"),
                train_tokens=tokens, train_loss=mean(x["train_loss"] for x in train),
                final_train_loss=mean(x["train_loss"] for x in train[-25:]),
                initial_val=validation[0]["val_loss"], final_val=validation[-1]["val_loss"],
                train_series=[dict(step=group[-1]["step"], loss=mean(x["train_loss"] for x in group))
                              for group in groups],
                validation_series=[dict(step=x["step"], loss=x["val_loss"]) for x in validation],
                training=training, validation=timing([x["validation_ms"] for x in validation]),
                train_tps=tokens*1000/training["total_ms"], test=combined, datasets=result,
                test_tps=combined["tokens"]*1000/combined["latency"]["total_ms"],
                inference=generation, generated_tps=len(generated)*1000/generation["total_ms"],
                generated_vocabulary=len(set(generated)), generated_tokens=len(generated))


def compare(a, b):
    """Compare a later run against a reference. Positive deltas mean an increase."""
    return dict(loss_delta=b["test"]["loss"]-a["test"]["loss"],
                top1_delta_pp=b["test"]["top1"]-a["test"]["top1"],
                train_tps_pct=100*(b["train_tps"]/a["train_tps"]-1),
                p95_pct=100*(b["inference"]["p95"]/a["inference"]["p95"]-1),
                rss_mib=b["phases"]["train"]["peak_rss_mib"]-a["phases"]["train"]["peak_rss_mib"])


def report(folder, dest):
    metadata = read(folder / "metadata.json")
    metadata["tokenizer_sha256"] = "sha256:" + metadata["tokenizer_sha256"]
    settings = metadata["settings"]
    dest.mkdir(parents=True, exist_ok=True)
    if settings.get("blend"):
        from .blend import replay_exposure
        metadata["draws"] = replay_exposure(folder, metadata, read(folder / "base.json"))
        metadata["output_format"] = "SHA-256 of compact JSON arrays of output token IDs"
        metadata["timing_context"] = ("One trial per language and stage under concurrent CPU load. "
                                      "Use these timings to budget an experiment. Avoid ranking backends.")
    if (folder / "parent.json").exists():
        metadata["parent"] = read(folder / "parent.json")
        for backend in ("python", "rust"):
            parent = "parent-" + backend
            (dest / parent).mkdir(exist_ok=True)
            for filename in ["phases.json", *[f"{s}.jsonl" for s in settings["sources"]]]:
                shutil.copyfile(folder / parent / filename, dest / parent / filename)
    if (folder / "diagnostics.json").exists():
        metadata["diagnostics"] = read(folder / "diagnostics.json")
        (dest / "diagnostics").mkdir(exist_ok=True)
        for key, value in metadata["diagnostics"]["runs"].items():
            log = folder / "diagnostics" / f"{key}.jsonl"
            if digest(log) != value["phase"]["sha256"]:
                raise ValueError("Changed diagnostic log")
            shutil.copyfile(log, dest / "diagnostics" / log.name)
    results = {}
    comparisons = []
    previous = None
    for iteration in settings["iterations"]:
        name = iteration["name"]
        paired = {}
        for backend in ("python", "rust"):
            key = f"{name}-{backend}"
            path = folder / key
            config = read(path / "config.json")
            if config != read(folder / f"{name}.json"):
                raise ValueError("Configuration mismatch")
            paired[backend] = summarize(path, config, settings)
            results[key] = paired[backend]
            public = dest / key
            public.mkdir(exist_ok=True)
            for file in ["config.json", "metrics.jsonl", "phases.json", "inference.jsonl",
                         *[f"{s}.jsonl" for s in settings["sources"]]]:
                export_log(path / file, public / file, hash_outputs=settings.get("blend", False))
            if settings.get("ordering"):
                observations = rows(path / "ordering.jsonl")
                if len(observations) != 256:
                    raise ValueError("Expected 256 ordering decisions")
                decisions = [(x["margin"] > 0) == bool(x["answer"]) for x in observations]
                paired[backend]["ordering"] = dict(n=len(decisions), accuracy=100*mean(decisions),
                    both=100*mean(a and b for a,b in zip(decisions[::2],decisions[1::2])))
                shutil.copyfile(path / "ordering.jsonl", public / "ordering.jsonl")
            if (path / "inference-seeded.json").exists():
                for file in ("inference-seeded.json", "inference-seeded.jsonl"):
                    export_log(path / file, public / file, hash_outputs=settings.get("blend", False))
                paired[backend]["inference_log"] = "inference-seeded.jsonl"
            if previous:
                base = f"{previous}-{backend}"
                comparisons.append(dict(base=base, candidate=key, **compare(results[base], results[key])))
        a, b = paired["python"], paired["rust"]
        python = folder / f"{name}-python"
        rust = folder / f"{name}-rust"
        a_steps = [x["train_loss"] for x in rows(python / "metrics.jsonl") if "train_loss" in x]
        b_steps = [x["train_loss"] for x in rows(rust / "metrics.jsonl") if "train_loss" in x]
        a_ids = [x["tokens"] for x in rows(inference_log(python))]
        b_ids = [x["tokens"] for x in rows(inference_log(rust))]
        comparisons.append(dict(base=f"{name}-python", candidate=f"{name}-rust",
                                max_train_loss_gap=max(abs(x-y) for x,y in zip(a_steps,b_steps)),
                                identical_generations=sum(x == y for x,y in zip(a_ids,b_ids)),
                                **compare(a, b)))
        previous = name
    if settings.get("blend"):
        from .loss_intervals import summarize_changes
        metadata["paired_loss"] = summarize_changes(folder, metadata, results)
    write(dest / "report.json", dict(id=folder.name, metadata=metadata, runs=results, comparisons=comparisons))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--site", type=Path, default=Path("docs/experiments"))
    args = parser.parse_args()
    report(args.folder, args.site / args.folder.name)
    index = sorted(p.parent.name for p in args.site.glob("*/report.json"))
    write(args.site / "index.json", index)
    print(f"Published {len(index)} report(s) under {args.site}")


if __name__ == "__main__":
    main()
