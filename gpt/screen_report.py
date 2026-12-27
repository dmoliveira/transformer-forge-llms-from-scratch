"""Verify the filtered scoring runs and publish numeric observations and output hashes."""

import argparse
import math
import shutil
from functools import partial
from pathlib import Path
from statistics import mean

import numpy as np
import torch
from safetensors.numpy import load_file as load_np
from safetensors.torch import load_file

from .benchmark import digest, write
from .choice_report import weight_difference
from .device_report import observations, validate_sources
from .model import Config, build_model
from .plan import load_plan
from .report import export_log, quality, read, rows, timing
from .rescore import ENGINES, FAMILIES, STAGES
from .sampling_study import POLICIES, schedule

MEASURES = ("loss", "top1", "top5")


def verified(log, expected, fields):
    if digest(log) != expected:
        raise ValueError("A recorded log changed")
    data = rows(log)
    if not data or any(set(r) != set(fields) for r in data):
        raise ValueError("Unexpected log schema")
    return data


def assessment(by_source):
    """Give each source equal weight. Also preserve the pooled token-weighted result."""
    datasets = {name: quality(items) for name, items in by_source.items()}
    pooled = quality([x for group in by_source.values() for x in group])
    macro = {k: mean(s[k] for s in datasets.values()) for k in MEASURES}
    macro["perplexity"] = math.exp(macro["loss"])
    macro["bits_per_token"] = macro["loss"] / math.log(2)
    return {
        "datasets": datasets,
        "macro": macro,
        "pooled": pooled,
        "tokens_per_s": 1000 * pooled["tokens"] / pooled["latency"]["total_ms"],
    }


def screen_scores(data, screen, original):
    """Group single-record observations. Older models also re-score the excluded rows."""
    n = screen["width"] - 1
    if any(
        r["tokens"] != n
        or not 0 <= r["top1"] <= r["top5"] <= n
        or not math.isfinite(r["loss"])
        or r["loss"] < 0
        for r in data
    ):
        raise ValueError("Invalid loss or top-k score")
    kept = {}
    unfiltered = {}
    off = 0
    for name, spec in screen["sources"].items():
        indices = spec["keep"]
        if (
            not indices
            or sorted(set(indices)) != indices
            or min(indices) < 0
            or max(indices) >= screen["source_size"]
        ):
            raise ValueError("Bad row selection")
        size = screen["source_size"] if original else len(indices)
        batch = data[off : off + size]
        if len(batch) != size:
            raise ValueError("Incomplete test data")
        off += size
        if original:
            unfiltered[name] = batch
            batch = [batch[i] for i in indices]
        kept[name] = batch
    if off != len(data) or sum(map(len, kept.values())) != screen["eligible"]:
        raise ValueError("Unexpected test size")
    result = assessment(kept)
    if original:
        result["all_rows"] = assessment(unfiltered)
    return result, {k: np.asarray([r["loss"] for r in items]) for k, items in kept.items()}


def difference(before, after):
    delta = {k: after["macro"][k] - before["macro"][k] for k in MEASURES}
    delta["by_source"] = {
        k: v["loss"] - before["datasets"][k]["loss"] for k, v in after["datasets"].items()
    }
    return delta


def interval(baseline, candidate, repeats=4000):
    """Resample corresponding rows within streams, then take the equal-source mean."""
    rng = np.random.default_rng(73)
    overall = np.zeros(repeats, dtype=np.float64)
    for name, values in baseline.items():
        if values.shape != candidate[name].shape:
            raise ValueError("Cannot pair unequal windows")
        shift = candidate[name] - values
        draw = rng.integers(0, len(shift), size=(repeats, len(shift)))
        overall += shift[draw].mean(axis=1) / len(baseline)
    return np.quantile(overall, [0.025, 0.975]).tolist()


def validate_phases(phases, expected):
    keys = {"wall_s", "rss_samples", "peak_rss_mib"}
    if set(phases) != set(expected) or any(
        set(p) != keys or not all(math.isfinite(v) and v > 0 for v in p.values())
        for p in phases.values()
    ):
        raise ValueError("Missing time or memory measurements")


def read_screen(meta):
    path = Path("docs/studies") / meta["screen"] / "report.json"
    if digest(path) != meta["screen_sha256"]:
        raise ValueError("Evaluation screen changed")
    return read(path)


def historical(root, output, meta):
    screen = read_screen(meta)
    if digest(root / "all.safetensors") != meta["test_sha256"]:
        raise ValueError("Historical test inputs changed")
    results = {}
    losses = {}
    changes = {}
    parity = {}
    for arch, suite in FAMILIES.items():
        prior = Path("docs/experiments") / suite / "report.json"
        if digest(prior) != meta["reports"][suite]:
            raise ValueError("Original report changed")
        prior = read(prior)
        for i, stage in enumerate(STAGES):
            for engine in ENGINES:
                short = f"{stage}-{engine}"
                key = f"{arch}-{short}"
                details = read(root / f"{key}.json")
                if set(details) != {"phase", "weights_sha256", "config", "log"}:
                    raise ValueError("Unexpected measurement fields")
                validate_phases({"test": details["phase"]}, ["test"])
                raw = root / f"{key}.jsonl"
                data = verified(raw, details["log"], ("tokens", "loss", "top1", "top5", "ms"))
                scores, losses[key] = screen_scores(data, screen, True)
                if stage == "parent":
                    previous = prior["metadata"]["parent"]["runs"][engine]
                    weights = prior["metadata"]["init_sha256"]
                else:
                    previous = prior["runs"][short]
                    weights = previous["weights_sha256"]
                old = previous["test"]
                new = scores["all_rows"]["macro"]
                gap = max(
                    abs(previous["datasets"][s]["loss"] - v["loss"])
                    for s, v in scores["all_rows"]["datasets"].items()
                )
                if gap > 1e-4 or details["weights_sha256"] != weights:
                    raise ValueError(f"Could not reproduce {key}, largest source gap {gap}")
                item = {
                    **details,
                    **scores,
                    "max_source_loss_gap": gap,
                    "old": {k: old[k] for k in MEASURES},
                    "loss_adjustment": scores["macro"]["loss"] - old["loss"],
                    "replay_delta": {k: new[k] - old[k] for k in MEASURES},
                }
                results[key] = item
                for prev in dict.fromkeys([STAGES[i - 1], "base"] if i > 1 else ["parent"] if i else []):
                    before = f"{arch}-{prev}-{engine}"
                    change = difference(results[before], item)
                    if stage == "logic" and prev == "base":
                        change["interval"] = interval(losses[before], losses[key])
                    changes[before + ".." + key] = change
                shutil.copyfile(raw, output / raw.name)
            left, right = [results[f"{arch}-{stage}-{eng}"] for eng in ENGINES]
            parity[f"{arch}-{stage}"] = difference(left, right)
    if sorted(meta["order"]) != sorted(results):
        raise ValueError("Unexpected run order")
    return {
        "metadata": meta,
        "runs": results,
        "changes": changes,
        "parity": parity,
        "bootstrap": {"seed": 73, "draws": 4000, "level": 0.95},
        "total_s": sum(r["phase"]["wall_s"] for r in results.values()),
    }


def test_ordering(data, answers):
    if len(data) != 256 or [r["answer"] for r in data] != answers:
        raise ValueError("Ordering probe targets changed")
    margins = [r["margin"] for r in data]
    if any(not math.isfinite(m) for m in margins):
        raise ValueError("Invalid margin")
    decisions = [int(m > 0) for m in margins]
    correct = [a == b for a, b in zip(decisions, answers, strict=True)]
    return {
        "correct": sum(correct),
        "both": sum(a and b for a, b in zip(correct[::2], correct[1::2], strict=True)),
        "n": len(correct),
        "accuracy": 100 * mean(correct),
    }, decisions


def sampling(root, output, meta, *, site=Path("docs/studies")):
    settings = meta["settings"]
    screen = read_screen(settings)
    extended = "control" in meta
    policies = POLICIES
    order = list(schedule(settings))
    if extended:
        from .whole_study import extra_order

        order = extra_order(settings)
        policies = ("balanced", "whole")
    if [list(t) for t in order] != meta["order"]:
        raise ValueError("Unexpected run order")
    for name, value in meta["inputs"].items():
        if digest(root / f"{name}.safetensors") != value:
            raise ValueError("Changed scoring inputs")
    answers = load_np(root / "ordering.safetensors")["ids"][:, -1].tolist()
    results, changes, parity, choices, outputs = {}, {}, {}, {}, {}
    reference_valid = None
    for arch, seed, policy, engine in order:
        key = f"{arch}-{seed}-{policy}-{engine}"
        directory = root / key
        details = read(directory / "measured.json")
        record = meta["models"][arch]
        config = Config(**record["config"])
        batch = meta["plans"][f"{policy}-{seed}"]
        plan = root / f"{policy}-{seed}.safetensors"
        if (
            set(details) != {"initial", "plan", "files", "phases"}
            or set(details["files"]) != {"metrics", "weights", "ordering", "test", "inference"}
            or details["initial"] != record["initial"][str(seed)]
            or details["plan"] != batch["sha256"]
            or details["initial"] != digest(root / f"{arch}-{seed}.safetensors")
            or digest(directory / "config.json") != record["sha256"]
            or digest(plan) != details["plan"]
            or digest(directory / "weights.safetensors") != details["files"]["weights"]
        ):
            raise ValueError(f"Changed input or checkpoint for {key}")
        validate_phases(details["phases"], ["train", "test", "ordering", "inference"])
        trace = directory / "metrics.jsonl"
        if digest(trace) != details["files"]["metrics"]:
            raise ValueError("Training trace changed")
        entries = rows(trace)
        train = observations(entries, settings, config)
        train["step_losses"] = [r["train_loss"] for r in entries if "train_loss" in r]
        _, validation = load_plan(plan, config, settings["steps"], settings["eval_windows"])
        if reference_valid is None:
            reference_valid = validation
        if not torch.equal(reference_valid, validation):
            raise ValueError("Validation differs by policy")
        model = build_model(config)
        model.load_state_dict(load_file(directory / "weights.safetensors"))
        final = train["validation"][-1]["val_loss"]
        train["by_source"] = validate_sources(model, validation, meta["streams"], final)
        train["targets"] = settings["steps"] * config.batch_size * config.context
        train["all_tokens_per_s"] = 1000 * train["targets"] / train["all_steps"]["total_ms"]

        def data(file, fields, directory=directory, details=details):
            return verified(directory / (file + ".jsonl"), details["files"][file], fields)

        scores, _ = screen_scores(data("test", ("tokens", "loss", "top1", "top5", "ms")), screen, False)
        probe, choices[key] = test_ordering(data("ordering", ("answer", "margin")), answers)
        generated = data("inference", ("tokens", "ms"))
        if len(generated) != settings["requests"] or any(
            len(r["tokens"]) != settings["generated_tokens"]
            or any(type(i) is not int or i < 0 or i >= config.vocab_size for i in r["tokens"])
            for r in generated
        ):
            raise ValueError("Invalid inference observations")
        outputs[key] = [g["tokens"] for g in generated]
        clock = timing([r["ms"] for r in generated])
        tokens = [token for request in outputs[key] for token in request]
        inference = {
            "latency": clock,
            "tokens": len(tokens),
            "unique": len(set(tokens)),
            "tokens_per_s": 1000 * len(tokens) / clock["total_ms"],
        }
        results[key] = {
            "train": train,
            "test": scores,
            "ordering": probe,
            "inference": inference,
            "phases": details["phases"],
            "weights_sha256": details["files"]["weights"],
            "worker_s": sum(r["wall_s"] for r in details["phases"].values()),
        }
        dest = output / key
        dest.mkdir()
        for name in ("metrics", "test", "ordering", "inference"):
            export_log(directory / (name + ".jsonl"), dest / (name + ".jsonl"), hash_outputs=True)
        print(key, round(scores["macro"]["loss"], 5), probe["correct"], flush=True)

    measured = list(results)
    if extended:
        # The recorded controls already ran on the same host and inputs. Reuse
        # their scores and public output hashes without billing their time twice.
        location = site / "sampling-001"
        control_path = location / "report.json"
        if meta["control"] != {"study": "sampling-001", "sha256": digest(control_path)}:
            raise ValueError("Balanced reference report changed")
        previous = read(control_path)
        for key in ("models", "settings", "inputs", "hashes", "training_device", "rust_binary"):
            if previous["metadata"][key] != meta[key]:
                raise ValueError("Run differs from the control")
        for arch, seed, _, engine in order:
            key = f"{arch}-{seed}-balanced-{engine}"
            new_key = f"{arch}-{seed}-whole-{engine}"
            result = previous["runs"][key]
            probe, choices[key] = test_ordering(rows(location / key / "ordering.jsonl"), answers)
            if probe != result["ordering"]:
                raise ValueError("Saved decisions disagree with the control")
            results[key] = result
            for run, folder in ((key, location), (new_key, output)):
                outputs[run] = [x["output_sha256"] for x in rows(folder / run / "inference.jsonl")]
                if len(outputs[run]) != settings["requests"]:
                    raise ValueError("Missing generation hashes")

    def compare(a, b):
        x, y = results[a], results[b]
        return {
            **difference(x["test"], y["test"]),
            "max_train_gap": max(
                abs(left - right)
                for left, right in zip(x["train"]["step_losses"], y["train"]["step_losses"], strict=True)
            ),
            "validation": y["train"]["validation"][-1]["val_loss"]
            - x["train"]["validation"][-1]["val_loss"],
            "ordering_pp": y["ordering"]["accuracy"] - x["ordering"]["accuracy"],
            "changed_decisions": sum(i != j for i, j in zip(choices[a], choices[b], strict=True)),
            "changed_completions": sum(i != j for i, j in zip(outputs[a], outputs[b], strict=True)),
            "train_rate": y["train"]["tokens_per_s"] / x["train"]["tokens_per_s"],
            "inference_rate": y["inference"]["tokens_per_s"] / x["inference"]["tokens_per_s"],
        }

    for arch in settings["models"]:
        for seed in settings["seeds"]:
            for engine in ENGINES:
                a, b = [f"{arch}-{seed}-{p}-{engine}" for p in policies]
                changes[f"{arch}-{seed}-{engine}"] = compare(a, b)
            for policy in ("whole",) if extended else policies:
                a, b = [f"{arch}-{seed}-{policy}-{e}" for e in ENGINES]
                weights = weight_difference(
                    root / a / "weights.safetensors", root / b / "weights.safetensors"
                )
                parity[f"{arch}-{seed}-{policy}"] = {**compare(a, b), "weights": weights}
    return {
        "metadata": meta,
        "runs": {k: results[k] for k in measured},
        "changes": changes,
        "parity": parity,
        "total_s": sum(results[k]["worker_s"] for k in measured),
    }


def render(root, site):
    meta = read(root / "metadata.json")
    torch.set_num_threads(1)
    if "families" in meta:
        build = historical
    elif "plans" in meta:
        build = partial(sampling, site=site)
    else:
        raise ValueError("Unsupported report type")
    dest = site / root.name
    if dest.exists():
        raise FileExistsError("Preserve the existing study and choose a new output location")
    from tempfile import TemporaryDirectory

    site.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=site) as temp:
        stage = Path(temp) / "reviewed"
        stage.mkdir()
        result = build(root, stage, meta)
        write(stage / "report.json", result)
        stage.rename(dest)
    print(len(result["runs"]), "verified runs in", dest, round(result["total_s"], 1), "worker seconds")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--site", type=Path, default=Path("docs/studies"))
    args = p.parse_args()
    render(args.root, args.site)
