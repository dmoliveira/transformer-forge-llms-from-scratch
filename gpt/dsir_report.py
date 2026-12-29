"""Export the DSIR report, keeping sequences, ranks, raw documents and paths private."""

import argparse
import csv
import gzip
import json
import math
from itertools import product
from pathlib import Path
from statistics import mean

import numpy as np
from safetensors.numpy import load_file

from .benchmark import digest, write
from .dsir import digest_array
from .dsir_data import check, read
from .dsir_study import ENGINES, candidates, checkpoint, labels, validation_summary
from .report import timing


def lines(path):
    return [json.loads(x) for x in path.read_text().splitlines()]


def emit(stream, record):
    stream.write(
        (json.dumps(record, separators=(",", ":"), allow_nan=False) + "\n").encode()
    )


def checked_log(root, key):
    info = read(root / (key + ".json"))
    records = lines(check(root / (key + ".jsonl"), info["log_sha256"]))
    return info, records


def training_phase(root, meta, output):
    cfg = meta["settings"]
    results, trajectories = {}, {}
    for name in candidates(cfg):
        family, seed, arm, _trainer = name.split("-")
        plan = meta["plans"][seed + "-" + arm]
        phase = read(root / (name + "-train.json"))
        check(root / (name + "-train.log"), phase["log_sha256"])
        check(root / name / "weights.safetensors", phase["weights_sha256"])
        check(root / name / "config.json", phase["config_sha256"])
        check(root / f"plan-{seed}-{arm}.safetensors", phase["plan_sha256"])
        if (
            phase["plan_sha256"] != plan["sha256"]
            or phase["config_sha256"] != meta["models"][family]["config_sha256"]
        ):
            raise ValueError("Plan or model differs")
        trace = lines(check(root / name / "metrics.jsonl", phase["metrics_sha256"]))
        updates, valid = [], []
        for row in trace:
            if set(row) == {"train_loss", "step", "lr", "train_ms"}:
                updates.append(row)
            elif set(row) == {"step", "validation_ms", "val_loss"}:
                valid.append(row)
            else:
                raise ValueError("Unexpected log fields")
            emit(output, dict(run=name, **row))
        if [r["step"] for r in updates] != list(range(1, cfg["steps"] + 1)):
            raise ValueError("Missing update")
        if [r["step"] for r in valid] != list(
            range(0, cfg["steps"] + 1, cfg["eval_every"])
        ):
            raise ValueError("Missing validation pass")
        losses = [r["train_loss"] for r in updates]
        clock = timing([r["train_ms"] for r in updates])
        trajectories[name] = np.asarray(losses)
        results[name] = dict(
            **phase,
            steps=len(updates),
            supervised_targets=plan["supervised_targets"],
            mean_loss=mean(losses),
            last_25=mean(losses[-25:]),
            first_loss=losses[0],
            final_loss=losses[-1],
            training_curve=[
                {
                    "step": min(i + 25, len(updates)),
                    "loss": mean(losses[i : i + 25]),
                    "count": len(losses[i : i + 25]),
                }
                for i in range(0, len(updates), 25)
            ],
            validation=valid,
            latency=clock,
            validation_latency=timing([r["validation_ms"] for r in valid]),
            targets_per_s=1000 * plan["supervised_targets"] / clock["total_ms"],
        )
    pairs = {}
    for name in results:
        if not name.endswith("-python"):
            continue
        other = name.removesuffix("python") + "rust"
        a, b = (load_file(root / n / "weights.safetensors") for n in (name, other))
        if set(a) != set(b) or any(a[k].shape != b[k].shape for k in a):
            raise ValueError("Model shapes differ")
        delta = {k: float(np.abs(a[k] - b[k]).max()) for k in a}
        pairs[name.removesuffix("-python")] = {
            "max_weight_abs": max(delta.values()),
            "tensors_changed": sum(x > 0 for x in delta.values()),
            "tensors": len(delta),
            "largest_tensor_delta": max(delta, key=delta.get),
            "max_update_loss_abs": float(
                np.abs(trajectories[name] - trajectories[other]).max()
            ),
            "final_validation_abs": abs(
                results[name]["validation"][-1]["val_loss"]
                - results[other]["validation"][-1]["val_loss"]
            ),
        }
    return results, pairs


def metrics(losses, hits, fifth):
    loss = float(np.mean(losses))
    return {
        "windows": len(losses),
        "tokens": losses.size,
        "loss": loss,
        "perplexity": math.exp(loss),
        "bits_per_token": loss / math.log(2),
        "top1": 100 * float(np.mean(hits)),
        "top5": 100 * float(np.mean(fifth)),
        "hits1": int(hits.sum()),
        "hits5": int(fifth.sum()),
    }


def clock_summary(batches, tokens):
    clock = timing([r["ms"] for r in batches])
    return {
        "latency": clock,
        "timed_cpu_ms": sum(r["cpu_ms"] for r in batches),
        "tokens_per_s": 1000 * tokens / clock["total_ms"],
    }


def slices(cfg, rows):
    if rows % len(cfg["sources"]):
        raise ValueError("Unequal source allocation")
    n = rows // len(cfg["sources"])
    for j, source in enumerate(cfg["sources"]):
        yield source, slice(j * n, (j + 1) * n)


def observe(output, key, batches, sources, generation=False):
    for i, row in enumerate(batches):
        obs = {
            "run": key,
            "batch": i,
            "source": sources[i],
            "ms": row["ms"],
            "cpu_ms": row["cpu_ms"],
        }
        if generation:
            obs["first_ms"] = row["first_ms"]
        emit(output, obs)


def score(root, meta, key, rows, observations, file=None):
    cfg = meta["settings"]
    phase, trace = checked_log(root, key)
    batches = trace[1:]
    split = "validation" if "-validation-" in key else "test"
    if phase["input_sha256"] != meta["evaluation"][split]["sha256"]:
        raise ValueError("Mismatched split")
    if [r["warmup"] for r in trace] != [True] + [False] * (
        len(rows) // cfg["batch"]
    ) or any(
        r["rows"] != cfg["batch"]
        or len(r["losses"]) != cfg["batch"] * cfg["context"]
        or len(r["ranks"]) != 5 * len(r["losses"])
        for r in trace
    ):
        raise ValueError("Incomplete scoring trace")
    losses = np.array([r["losses"] for r in batches], dtype=np.float64).reshape(
        len(rows), -1
    )
    ranks = np.array([r["ranks"] for r in batches], dtype=np.uint16).reshape(
        len(rows), -1, 5
    )
    if not np.isfinite(losses).all() or np.any(losses < 0) or np.any(ranks >= 40478):
        raise ValueError("Invalid loss or rank")
    top1 = ranks[:, :, 0]
    truth = rows[:, 1:]
    hits = top1 == truth
    fifth = (ranks == truth[:, :, None]).any(axis=-1)
    per_source = {}
    batch_sources = []
    for source, span in slices(cfg, len(rows)):
        value = metrics(losses[span], hits[span], fifth[span])
        group = batches[span.start // cfg["batch"] : span.stop // cfg["batch"]]
        value.update(clock_summary(group, value["tokens"]))
        batch_sources.extend([source] * len(group))
        per_source[source] = value
        if file is not None:
            for i in range(span.start, span.stop):
                emit(
                    file,
                    {
                        "run": key,
                        "index": i,
                        "source": source,
                        "losses": losses[i].tolist(),
                        "hits1": int(hits[i].sum()),
                        "hits5": int(fifth[i].sum()),
                        "last_top1": bool(hits[i, -1]),
                        "top1_sha256": digest_array(top1[i]),
                        "top5_sha256": digest_array(ranks[i]),
                    },
                )
    observe(observations, key, batches, batch_sources)
    aggregate = metrics(losses, hits, fifth)
    worst = max(per_source, key=lambda k: per_source[k]["loss"])
    original = mean(per_source[s]["loss"] for s in cfg["sources"][:4])
    result = dict(
        **phase,
        **clock_summary(batches, losses.size),
        warmup_batches=1,
        warmup_ms=trace[0]["ms"],
        aggregate=aggregate,
        sources=per_source,
        original_four_loss=original,
        worst_source=worst,
        worst_loss=per_source[worst]["loss"],
        ranks_sha256=digest_array(ranks),
        losses_sha256=digest_array(losses, "<f8"),
    )
    return result, (losses, hits, ranks)


def generate(root, meta, key, rows, observations, file):
    cfg = meta["settings"]
    phase, batches = checked_log(root, key)
    p, g = cfg["prompt_tokens"], cfg["generated_tokens"]
    if (
        phase["input_sha256"] != meta["prompts_sha256"]
        or [r["index"] for r in batches] != list(range(0, len(rows), cfg["batch"]))
        or any(
            len(r["tokens"]) != cfg["batch"] or any(len(x) != g for x in r["tokens"])
            for r in batches
        )
    ):
        raise ValueError("Invalid greedy generation trace")
    ids = np.array([r["tokens"] for r in batches], dtype=np.uint16).reshape(
        len(rows), g
    )
    hits = ids == rows[:, p : p + g]
    if np.any(ids >= 40478):
        raise ValueError("Out-of-range greedy prediction")

    def summary(data, correct):
        count = len(correct)
        return dict(
            **clock_summary(data, count * g),
            first_token=timing([r["first_ms"] for r in data]),
            calls=count,
            input_tokens=count * p,
            output_tokens=count * g,
            matched_positions=int(correct.sum()),
            exact_sequences=int(correct.all(axis=1).sum()),
        )

    sources = {}
    batch_sources = []
    for source, span in slices(cfg, len(rows)):
        group = batches[span.start // cfg["batch"] : span.stop // cfg["batch"]]
        sources[source] = summary(group, hits[span])
        batch_sources.extend([source] * len(group))
        for i in range(span.start, span.stop):
            emit(
                file,
                {
                    "run": key,
                    "index": i,
                    "source": source,
                    "matched_positions": int(hits[i].sum()),
                    "sha256": digest_array(ids[i]),
                },
            )
    observe(observations, key, batches, batch_sources, True)
    return dict(
        **phase,
        **summary(batches, hits),
        sources=sources,
        output_sha256=digest_array(ids),
        warmup_batches=3,
    ), ids


def contrasts(cfg):
    """Keyed pairs of scored model names. Never use a different test split as a baseline."""
    for label in labels(cfg):
        yield label + "-runtimes", label + "-python", label + "-rust"
        if label.endswith("-python"):
            other = label.removesuffix("-python") + "-rust"
            for engine in ENGINES:
                yield (
                    label + "-" + engine + "-trainers",
                    label + "-" + engine,
                    other + "-" + engine,
                )
    for family, seed, trainer, engine in product(
        cfg["families"], cfg["selection_seeds"], ENGINES, ENGINES
    ):
        arm_labels = {a: f"{family}-{seed}-{a}-{trainer}-{engine}" for a in cfg["arms"]}
        for arm, key in arm_labels.items():
            bases = {
                "previous": f"{family}-previous-{trainer}-{engine}",
                "parent": f"{family}-parent-{engine}",
            }
            if arm != "uniform":
                bases["uniform"] = arm_labels["uniform"]
            if arm == "softened":
                bases["dsir"] = arm_labels["dsir"]
            for basis, before in bases.items():
                yield key + "-vs-" + basis, before, key


def compare(left, right, output_a, output_b):
    a, ha, ra = left
    b, hb, rb = right
    if (
        a.shape != b.shape
        or ha.shape != hb.shape
        or ra.shape != rb.shape
        or output_a.shape != output_b.shape
    ):
        raise ValueError("Unmatched score or generation counts")
    return {
        "loss_delta": float(b.mean() - a.mean()),
        "max_loss_abs": float(np.abs(a - b).max()),
        "targets": int(a.size),
        "lost": int((ha & ~hb).sum()),
        "gained": int((~ha & hb).sum()),
        "top1_changed": int((ra[:, :, 0] != rb[:, :, 0]).sum()),
        "top5_order_changed": int(np.any(ra != rb, axis=-1).sum()),
        "generated_changed_rows": int(np.any(output_a != output_b, axis=1).sum()),
        "generated_changed_positions": int((output_a != output_b).sum()),
    }


def summarize(cfg, scoring):
    """Report seed-level results. Trainers and runtimes are paired technical checks."""
    results = {}
    for family in cfg["families"]:
        means = {}
        for arm in [*cfg["arms"], "previous", "parent"]:
            seed_scores = {}
            for seed in cfg["selection_seeds"] if arm in cfg["arms"] else ["fixed"]:
                if arm == "parent":
                    group = [scoring[f"{family}-parent-{e}"] for e in ENGINES]
                else:
                    label = (
                        family + "-previous"
                        if arm == "previous"
                        else f"{family}-{seed}-{arm}"
                    )
                    group = [
                        scoring[f"{label}-{t}-{e}"]
                        for t, e in product(ENGINES, repeat=2)
                    ]
                entry = {
                    k: mean(r["aggregate"][k] for r in group)
                    for k in ("loss", "top1", "top5")
                }
                source_losses = {
                    s: mean(r["sources"][s]["loss"] for r in group)
                    for s in cfg["sources"]
                }
                seed_scores[str(seed)] = {
                    **entry,
                    "original_four_loss": mean(r["original_four_loss"] for r in group),
                    "worst_loss": mean(r["worst_loss"] for r in group),
                    "sources": source_losses,
                }
            averages = {
                k: mean(r[k] for r in seed_scores.values())
                for k in ("loss", "top1", "top5", "worst_loss", "original_four_loss")
            }
            sources = {
                s: mean(r["sources"][s] for r in seed_scores.values())
                for s in cfg["sources"]
            }
            means[arm] = dict(
                **averages,
                sources=sources,
                seeds=seed_scores,
                worst_mean_source=max(sources, key=sources.get),
            )
        contrasts = {}
        for a, b in [
            ("uniform", "dsir"),
            ("dsir", "softened"),
            ("uniform", "softened"),
            ("previous", "dsir"),
            ("parent", "dsir"),
        ]:
            after = means[b]
            before = means[a]
            deltas = {
                k: after[k] - before[k]
                for k in ("loss", "top1", "top5", "worst_loss", "original_four_loss")
            }
            by_source = {
                s: after["sources"][s] - before["sources"][s] for s in cfg["sources"]
            }
            by_seed = {
                k: r["loss"]
                - before["seeds"][k if a in cfg["arms"] else "fixed"]["loss"]
                for k, r in after["seeds"].items()
            }
            contrasts[b + "_vs_" + a] = dict(
                **deltas,
                sources=by_source,
                seeds=by_seed,
                seeds_improved=sum(x < 0 for x in by_seed.values()),
                sources_improved=sum(x < 0 for x in by_source.values()),
            )
        results[family] = {"policies": means, "contrasts": contrasts}
    return results


def write_csv(file, records):
    with file.open("w", newline="") as stream:
        writer = csv.DictWriter(
            stream, fieldnames=list(records[0]), lineterminator="\n"
        )
        writer.writeheader()
        writer.writerows(records)


def clocks_csv(name, result):
    keys = ("p50", "p95", "p99")
    return {
        **{name + "_" + p + "_ms": result["latency"][p] for p in keys},
        name + "_tokens_per_s": result["tokens_per_s"],
        name + "_batches": result["latency"]["n"],
    }


def csv_tables(data):
    records, source_rows, training_rows = [], [], []
    for k, r in data["training"].items():
        training_rows.append(
            {
                "run": k,
                "steps": r["steps"],
                "targets": r["supervised_targets"],
                "mean_loss": r["mean_loss"],
                "last_25_loss": r["last_25"],
                "final_validation_loss": r["validation"][-1]["val_loss"],
                "wall_s": r["wall_s"],
                "cpu_s": r["cpu_s"],
                "peak_rss_mib": r["peak_rss_mib"],
                "update_p50_ms": r["latency"]["p50"],
                "update_p95_ms": r["latency"]["p95"],
                "update_p99_ms": r["latency"]["p99"],
                "targets_per_s": r["targets_per_s"],
                "plan_sha256": r["plan_sha256"],
                "weights_sha256": r["weights_sha256"],
            }
        )
    for k, r in data["scoring"].items():
        g = data["generation"][k]
        row = dict(
            run=k,
            **r["aggregate"],
            original_four_loss=r["original_four_loss"],
            worst_source=r["worst_source"],
            worst_loss=r["worst_loss"],
            match_positions=g["matched_positions"],
            exact_sequences=g["exact_sequences"],
            input_tokens=g["input_tokens"],
            output_tokens=g["output_tokens"],
        )
        for phase, item in [("test", r), ("generation", g)]:
            row.update(clocks_csv(phase, item))
            for field in ("wall_s", "cpu_s", "peak_rss_mib"):
                row[phase + "_" + field] = item[field]
        for p in ("p50", "p95", "p99"):
            row["first_" + p + "_ms"] = g["first_token"][p]
        records.append(row)
        for s, stat in r["sources"].items():
            gen = g["sources"][s]
            source_rows.append(
                dict(
                    run=k,
                    source=s,
                    **{f: stat[f] for f in r["aggregate"]},
                    **clocks_csv("test", stat),
                    **clocks_csv("generation", gen),
                    position_matches=gen["matched_positions"],
                    exact_sequences=gen["exact_sequences"],
                )
            )
    return {
        "runs.csv": records,
        "datasets.csv": source_rows,
        "training.csv": training_rows,
    }


def export(root, dest, logits):
    meta = read(
        check(root / "metadata.json", (root / "metadata.sha256").read_text().strip())
    )
    cfg = meta["settings"]
    from .dsir_logits import replay

    diagnostic = read(logits / "logits.json")
    replay(root, logits, diagnostic)
    check(root / "provenance.json", meta["provenance_sha256"])
    selection = read(
        check(
            root / "validation-summary.json",
            (root / "selection.sha256").read_text().strip(),
        )
    )
    if selection != validation_summary(root, meta):
        raise ValueError("Invalid validation selection")
    rows = {
        k: load_file(check(root / f"{k}.safetensors", info["sha256"]))["ids"]
        for k, info in meta["evaluation"].items()
    }
    prompts = load_file(check(root / "prompts.safetensors", meta["prompts_sha256"]))[
        "ids"
    ]
    if not np.array_equal(prompts, rows["test"][:, : cfg["prompt_tokens"]]):
        raise ValueError("Unexpected prompt inputs")
    dest.mkdir(parents=True, exist_ok=False)
    with (dest / "training.jsonl").open("wb") as out:
        training, train_pairs = training_phase(root, meta, out)
    scoring, validation, generation, details, outputs = {}, {}, {}, {}, {}
    with (
        (dest / "observations.jsonl").open("wb") as obs,
        gzip.GzipFile(
            filename=str(dest / "scores.jsonl.gz"), mode="wb", compresslevel=6, mtime=0
        ) as scores,
        (dest / "outcomes.jsonl").open("wb") as outcome,
    ):
        for label in labels(cfg):
            weights = digest(checkpoint(root, label, meta))
            for engine in ENGINES:
                key = f"{label}-{engine}"
                if label in training:
                    name = f"{label}-validation-{engine}"
                    validation[key], _ = score(
                        root, meta, name, rows["validation"], obs
                    )
                    if validation[key]["weights_sha256"] != weights or not math.isclose(
                        validation[key]["aggregate"]["loss"],
                        selection["results"][name]["loss"],
                        abs_tol=1e-10,
                    ):
                        raise ValueError("Validation outcome changed")
                scoring[key], details[key] = score(
                    root, meta, f"{label}-score-{engine}", rows["test"], obs, scores
                )
                generation[key], outputs[key] = generate(
                    root, meta, f"{label}-generate-{engine}", rows["test"], obs, outcome
                )
                if any(
                    r[key]["weights_sha256"] != weights for r in [scoring, generation]
                ):
                    raise ValueError("Worker checkpoint differs")
    comparisons = {
        key: dict(
            before=a, after=b, **compare(details[a], details[b], outputs[a], outputs[b])
        )
        for key, a, b in contrasts(cfg)
    }
    phases = {
        "training": training,
        "validation": validation,
        "scoring": scoring,
        "generation": generation,
    }
    totals = {
        phase: {
            "workers": len(values),
            "wall_s": sum(v["wall_s"] for v in values.values()),
            "cpu_s": sum(v["cpu_s"] for v in values.values()),
            "peak_rss_mib": max(v["peak_rss_mib"] for v in values.values()),
        }
        for phase, values in phases.items()
    }
    result = dict(
        metadata=meta,
        **phases,
        training_pairs=train_pairs,
        logits=diagnostic,
        comparisons=comparisons,
        summary=summarize(cfg, scoring),
        selection={
            "selected": selection["selected"],
            "criterion": selection["criterion"],
            "sha256": digest(root / "validation-summary.json"),
        },
        totals=totals,
        total_worker_s=sum(v["wall_s"] for v in totals.values()),
        total_updates=sum(r["steps"] for r in training.values()),
    )
    write(dest / "logits.json", diagnostic)
    for filename, records in csv_tables(result).items():
        write_csv(dest / filename, records)
    result["files"] = {f.name: digest(f) for f in sorted(dest.iterdir())}
    write(dest / "report.json", result)
    print(
        "Exported",
        {k: len(v) for k, v in phases.items()},
        "and",
        len(comparisons),
        "contrasts",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, default=Path("runs/dsir-001"))
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--logits", type=Path, default=Path("runs/dsir-001-logits"))
    args = p.parse_args()
    export(args.input, args.output, args.logits)
