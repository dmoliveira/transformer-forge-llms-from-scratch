"""Audit matched decision logs and export scores, timings and logs without prompts."""
import argparse
from collections import defaultdict
from pathlib import Path
import shutil
from statistics import mean, median

import numpy as np
from safetensors.numpy import load_file

from .benchmark import digest, write
from .report import timing, rows, read
from .tasks import TASKS

PROBES = (*TASKS, "reversed")
BACKENDS = ("python", "rust")


def score(margin, yes):
    """Two independent predictions, then a separate paired, consistency-constrained decision."""
    margin = np.array(margin)
    yes = np.array(yes, dtype=bool)
    if (len(margin) != len(yes) or len(yes) % 2 or not len(yes)
            or not np.isfinite(margin).all() or (yes[::2] == yes[1::2]).any()):
        raise ValueError("Invalid paired test")
    correct = (margin >= 0) == yes  # argmax chooses index zero (yes) on ties
    difference = margin[::2] - margin[1::2]
    forced = ((difference > 0) == yes[::2]) & (difference != 0)
    loss = np.logaddexp(0, np.where(yes, -margin, margin))
    return dict(n=len(yes), correct=int(correct.sum()), accuracy=100*float(correct.mean()),
                loss=float(loss.mean()), both=100*float((correct[::2] & correct[1::2]).mean()),
                joint=100*float(forced.mean()), ties=int((difference == 0).sum()))


def tested(records, truth, batch):
    timings, margins = [], defaultdict(list)
    for row in records:
        name = row["task"]
        if (name not in PROBES or len(margins[name]) != row["index"] or len(row["margins"]) != batch):
            raise ValueError("Incorrect task, missing or repeated result")
        margins[name].extend(row["margins"])
        timings.append(row["ms"])
    tasks = {name:score(margins[name],truth[name]) for name in PROBES}
    latency = timing(timings)
    count = sum(t["n"] for t in tasks.values())
    if abs(mean(t["loss"] for t in tasks.values())-mean(r["loss"] for r in records)) > 1e-5:
        raise ValueError("Choice loss disagrees with logged logits")
    return (dict(batch=batch, latency=latency, decisions_per_s=count*1000/latency["total_ms"],
                 tasks=tasks), np.concatenate([margins[k] for k in PROBES]))


def training(records, settings, inputs):
    trace = [row for row in records if "train_loss" in row]
    expected = list(range(1, settings["steps"]+1))
    if ([row["step"] for row in trace] != expected or
            any(row["task"] != TASKS[i%3] for i,row in enumerate(trace))):
        raise ValueError("Training steps changed")
    valid = [r for r in records if "val_loss" in r]
    points = sorted(set(range(0,settings["steps"]+1,settings["eval_every"])) | {settings["steps"]})
    if [(r["step"],r["task"]) for r in valid] != [(s,k) for s in points for k in TASKS]:
        raise ValueError("Missing validation")
    if any(r["n"] != inputs["validation"][r["task"]]["rows"] for r in valid):
        raise ValueError("Validation sizes differ")
    tick = timing([r["train_ms"] for r in trace])
    extra = {}
    if settings.get("cpu_clock"):
        timed = trace[settings["exclude_first"]:]
        cpu = timing([r["cpu_ms"] for r in timed])
        wall = timing([r["train_ms"] for r in timed])
        count = len(timed) * settings["batch"]
        extra = dict(cpu=cpu, timed=wall, cpu_us_per_question=1000*cpu["total_ms"]/count,
                     timed_per_s=1000*count/wall["total_ms"], timed_inputs=count)
    return dict(**extra, train_loss=mean(r["train_loss"] for r in trace),
                final_loss=mean(r["train_loss"] for r in trace[-60:]), latency=tick,
                examples_per_s=len(trace)*settings["batch"]*1000/tick["total_ms"],
                validation=valid, validation_latency=timing([r["validation_ms"] for r in valid]))


def compare(a, b):
    if a.shape != b.shape:
        raise ValueError("Unequal prediction counts")
    return dict(n=len(a), changed=int(((a >= 0) != (b >= 0)).sum()),
                max_margin_gap=float(np.abs(a-b).max()))


def weight_difference(full_path, restored_path):
    """Compare parameters after scattering active rows into the full vocabulary."""
    full = load_file(full_path)
    restored = load_file(restored_path)
    if full.keys() != restored.keys():
        raise ValueError("Checkpoint tensor names differ")
    peak, changed, count = 0.0, 0, 0
    for name, a in full.items():
        b = restored[name]
        if a.shape != b.shape or a.dtype != b.dtype:
            raise ValueError("Checkpoint tensor formats differ")
        difference = np.abs(a - b)
        if not np.isfinite(difference).all():
            raise ValueError("Nonfinite weights")
        peak = max(peak, float(difference.max()))
        changed += int(np.count_nonzero(difference))
        count += int(a.size)
    return dict(parameters=count, changed=changed, max_abs=peak)


def report(root, data, site):
    meta = read(root / "metadata.json")
    settings = meta["settings"]
    splits = meta["inputs"]["splits"]
    truth = {}
    for name, item in splits["test"].items():
        path = data / f"{name}-test.safetensors"
        if digest(path) != item["sha256"]:
            raise ValueError("Test data changed")
        truth[name] = load_file(path)["ids"][:, -1]
    for name in ("ordering","reversed"):
        key = "aliased" if name=="ordering" else "aliased_reversed"
        if not np.array_equal(truth[name],truth[key]):
            raise ValueError("Renaming changed the labels")
    phases, speed, runs, checks, logits = {}, {}, {}, {}, {}
    def observations(key):
        phases[key] = read(root / (key+".json"))
        return rows(root / (key+".jsonl"))

    for i in range(settings["trials"]):
        for method in ("dense","pair","batch"):
            batch = settings["speed_batch"] if method == "batch" else 1
            for backend in BACKENDS:
                key = f"speed-{i}-{method}-{backend}"
                speed[key], logits[key] = tested(observations(key),truth,batch)
                checks[key] = compare(logits["speed-0-dense-python"],logits[key])
    methods = settings.get("methods", ["dense","pair","alias"])
    for seed in settings["seeds"]:
        for method in methods:
            for backend in BACKENDS:
                key = f"{method}-{seed}-{backend}"
                train = training(observations("train-"+key), settings, splits)
                test, logits[key] = tested(observations("test-"+key),truth,settings["batch"])
                runs[key] = dict(train=train,test=test,weights_sha256=digest(root / f"{key}.safetensors"))
            checks[f"{method}-{seed}"] = compare(*(logits[f"{method}-{seed}-{b}"] for b in BACKENDS))

    # Within each seed, compare each successive intervention against its predecessor.
    changes = {}
    for seed in settings["seeds"]:
        for backend in BACKENDS:
            for before, after in zip(methods, methods[1:]):
                base, candidate = (f"{tag}-{seed}-{backend}" for tag in (before, after))
                p, q = runs[base], runs[candidate]
                changes[candidate] = dict(base=base, **compare(logits[base],logits[candidate]),
                    train_factor=q["train"]["examples_per_s"]/p["train"]["examples_per_s"],
                    accuracy_pp={task:q["test"]["tasks"][task]["accuracy"] -
                                      p["test"]["tasks"][task]["accuracy"] for task in PROBES})
                if before == "full" and after == "compact":
                    if settings.get("cpu_clock"):
                        changes[candidate].update(
                            cpu_factor=p["train"]["cpu_us_per_question"] / q["train"]["cpu_us_per_question"],
                            wall_factor=q["train"]["timed_per_s"] / p["train"]["timed_per_s"])
                    changes[candidate]["weights"] = weight_difference(
                        root / f"{base}.safetensors", root / f"{candidate}.safetensors"
                    )
    rates = {}
    for backend in BACKENDS if settings["trials"] else () :
        rates[backend] = {}
        for method in ("dense","pair","batch"):
            trials = [speed[f"speed-{i}-{method}-{backend}"] for i in range(settings["trials"])]
            throughput = median(r["decisions_per_s"] for r in trials)
            base = rates[backend].get("dense",{}).get("throughput",throughput)
            rates[backend][method] = dict(throughput=throughput, relative=throughput/base,
                p50_ms=median(r["latency"]["p50"] for r in trials),
                p95_ms=median(r["latency"]["p95"] for r in trials),
                p99_ms=median(r["latency"]["p99"] for r in trials))
    total = sum(phase["wall_s"] for phase in phases.values())
    # Keep the public schema explicit. Reject accidentally logged prompts or fine-tuning inputs.
    for key in phases:
        if key.startswith("train-"):
            allowed = {"step","task","train_ms","train_loss","lr","validation_ms","val_loss","correct","n"}
            if settings.get("cpu_clock"):
                allowed.add("cpu_ms")
        else:
            allowed = {"task","index","ms","margins","loss"}
        if any(set(row)-allowed for row in rows(root / (key+".jsonl"))):
            raise ValueError("Unexpected public field")
    target = site / root.name
    target.mkdir(parents=True, exist_ok=True)
    for key in phases:
        shutil.copyfile(root / (key+".jsonl"),target / (key+".jsonl"))
    write(target / "report.json", dict(metadata=meta, total_s=total, phases=phases,
                                      rates=rates,speed=speed,runs=runs,checks=checks,changes=changes,methods=methods))
    write(site / "index.json", sorted(p.parent.name for p in site.glob("decisions-*/report.json")))
    print(f"{len(runs)} runs, {len(speed)} speed trials, {total:.1f}s worker time")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run",type=Path)
    parser.add_argument("--data",type=Path,default=Path("datasets/extended/tasks"))
    parser.add_argument("--site",type=Path,default=Path("docs/studies"))
    args = parser.parse_args()
    report(args.run,args.data,args.site)
