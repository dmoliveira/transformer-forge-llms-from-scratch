"""Export matched rehearsal metrics without training examples or generated text."""

import argparse
import csv
import hashlib
import json
import subprocess
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

from .benchmark import digest, write
from .prompt_study import judge
from .report import timing
from .tokenizer import load_tokenizer


def lines(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def compare(before, after):
    if [r["id"] for r in before] != [r["id"] for r in after]:
        raise ValueError("Matched question ordering changed")
    return dict(
        lost=sum(a["correct"] and not b["correct"] for a, b in zip(before, after, strict=True)),
        gained=sum(not a["correct"] and b["correct"] for a, b in zip(before, after, strict=True)),
        changed_outputs=sum(a["sha256"] != b["sha256"] for a, b in zip(before, after, strict=True)),
        extra_calls=0,
        extra_input_tokens=0,
        extra_output_tokens=0,
    )


def quality(rows):
    result = {}
    for split in ("repeated", "fresh"):
        subset = [r for r in rows if r["split"] == split]
        if len(subset) != 64:
            raise ValueError("Expected 64 questions in each bank")
        groups = {}
        for group in ("carry", "no_carry"):
            selected = [r for r in subset if r["group"] == group]
            if len(selected) != 32:
                raise ValueError("The question groups are not balanced")
            groups[group] = {key: sum(r[key] for r in selected)
                             for key in ("parsed", "correct", "valid_steps", "complete_proof")}
        result[split] = dict(n=64, **{key: sum(r[key] for r in subset)
                            for key in ("parsed", "correct", "valid_steps", "complete_proof")}, groups=groups)
    return result


def export(root, destination):
    if destination.exists() or destination.is_symlink():
        raise FileExistsError("Choose a fresh report directory")
    meta = json.loads((root / "metadata.json").read_text())
    cfg = meta["settings"]
    questions_path = root / "questions.json"
    if digest(questions_path) != meta["question_sha256"]:
        raise ValueError("Question bank changed")
    questions = json.loads(questions_path.read_text())
    if len(questions) != 128 or [q["id"] for q in questions] != list(range(128)):
        raise ValueError("Question bank changed shape")
    selection = json.loads((root / "validation-summary.json").read_text())
    selected_input = root / "validation-language.safetensors"
    if digest(selected_input) != selection["validation"]["sha256"]:
        raise ValueError("Validation set changed")
    language_parent = json.loads(Path("docs/studies/scoring-001/report.json").read_text())
    source_names = meta["source_names"]
    if any(len(v) != 8 for v in language_parent["metadata"]["selected"].values()):
        raise ValueError("Expected eight test windows per source")
    tokenizer = load_tokenizer(Path("datasets"))
    previous = defaultdict(list)
    original = defaultdict(list)
    for row in lines(Path("docs/studies/practice-001/outcomes.jsonl")):
        previous[row["run"]].append(row)
    for row in lines(Path("docs/studies/prompt-002/outcomes.jsonl")):
        original[row["run"]].append(row)

    training, training_rows = {}, []
    generation, language, outcomes, observations = {}, {}, {}, []
    expected_training = []
    expected_generation = []
    for family in cfg["families"]:
        expected_generation.extend(f"{family}-parent-direct-{engine}" for engine in ("python", "rust"))
        for seed in cfg["plan_seeds"]:
            for arm in cfg["arms"]:
                for trainer in ("python", "rust"):
                    key = f"{family}-{seed}-{arm}-{trainer}"
                    expected_training.append(key)
                    for engine in ("python", "rust"):
                        expected_generation.append(f"{key}-direct-{engine}")
                    phase = json.loads((root / (key + "-train.json")).read_text())
                    metrics = root / key / "metrics.jsonl"
                    if digest(metrics) != phase["metrics_sha256"] or digest(root / key / "weights.safetensors") != phase["weights_sha256"]:
                        raise ValueError("Training artifact changed: " + key)
                    records = lines(metrics)
                    steps = [r for r in records if "train_loss" in r]
                    valid = [r for r in records if "val_loss" in r]
                    if [r["step"] for r in steps] != list(range(1, cfg["steps"] + 1)):
                        raise ValueError("Incomplete training trace: " + key)
                    if [r["step"] for r in valid] != list(range(0, cfg["steps"] + 1, cfg["eval_every"])):
                        raise ValueError("Incomplete validation trace: " + key)
                    for row in records:
                        allowed = {"step", "lr", "train_loss", "train_ms"} if "train_loss" in row else {"step", "val_loss", "validation_ms"}
                        if set(row) != allowed:
                            raise ValueError("Unexpected training observation")
                        training_rows.append(dict(run=key, **row))
                    clocks = timing([r["train_ms"] for r in steps])
                    plan = meta["plans"][str(seed)]["arms"][arm]
                    training[key] = dict(
                        steps=len(steps), arithmetic_targets=plan["arithmetic_targets"],
                        language_targets=plan["language_targets"], context_positions=cfg["steps"] * cfg["batch"] * cfg["target_position"],
                        first_train_loss=steps[0]["train_loss"], final_train_loss=steps[-1]["train_loss"],
                        validation=valid, update_latency=clocks, supervised_targets_per_s=1000 * cfg["steps"] * cfg["batch"] / clocks["total_ms"],
                        **phase,
                    )
                    for engine in ("python", "rust"):
                        lkey = f"{key}-language-{engine}"
                        log = root / (lkey + ".jsonl")
                        detail = json.loads((root / (lkey + ".json")).read_text())
                        if digest(log) != detail["sha256"]:
                            raise ValueError("Language evaluation changed: " + lkey)
                        values = lines(log)
                        if len(values) != 12 or any(row["tokens"] != 256 for row in values):
                            raise ValueError("Incomplete source evaluation")
                        profile = language_parent["summary"][family + "-batch-python"]["profile"]
                        base = language_parent["profiles"][profile]["sources"]
                        scores = []
                        for source, row in zip(source_names, values, strict=True):
                            if set(row) != {"loss", "tokens", "top1", "top5", "ms"}:
                                raise ValueError("Unexpected language observation")
                            scores.append(dict(source=source, **row, baseline_loss=base[source]["loss"],
                                               delta=row["loss"] - base[source]["loss"]))
                            observations.append(dict(run=lkey, source=source, ms=row["ms"]))
                        language[lkey] = dict(
                            sources=scores, loss=mean(x["loss"] for x in scores),
                            baseline_loss=mean(x["baseline_loss"] for x in scores),
                            delta=mean(x["delta"] for x in scores), tokens=sum(x["tokens"] for x in scores),
                            latency=timing([x["ms"] for x in scores]), **detail,
                        )
    for key in expected_generation:
        log = root / (key + ".jsonl")
        phase = json.loads((root / (key + ".json")).read_text())
        if digest(log) != phase["sha256"]:
            raise ValueError("Generation output changed: " + key)
        records = lines(log)
        if len(records) != 16:
            raise ValueError("Expected sixteen generation batches")
        values = []
        for i, row in enumerate(records):
            if set(row) != {"index", "tokens", "ms", "first_ms", "cpu_ms"} or row["index"] != i * 8 or len(row["tokens"]) != 8:
                raise ValueError("Unexpected generation batch")
            observations.append(dict(run=key, index=row["index"], ms=row["ms"], first_ms=row["first_ms"], cpu_ms=row["cpu_ms"]))
            for ids in row["tokens"]:
                if len(ids) != cfg["generated_tokens"] or any(type(x) is not int or not 0 <= x < 40478 for x in ids):
                    raise ValueError("Invalid generated output")
                q = questions[len(values)]
                score = judge(tokenizer.decode(ids), q)
                score.update(id=q["id"], split=q["split"], group=q["group"],
                             sha256=hashlib.sha256(json.dumps(ids, separators=(",", ":")).encode()).hexdigest())
                values.append(score)
        outcomes[key] = values
        generation[key] = dict(
            splits=quality(values), latency=timing([r["ms"] for r in records]),
            first_token=timing([r["first_ms"] for r in records]), cpu_ms=sum(r["cpu_ms"] for r in records),
            calls=128, input_tokens=128 * cfg["prompt_tokens"], output_tokens=128 * cfg["generated_tokens"],
            output_tokens_per_s=1000 * 128 * cfg["generated_tokens"] / sum(r["ms"] for r in records), **phase,
        )

    comparisons = {}
    for family in cfg["families"]:
        for engine in ("python", "rust"):
            parent = outcomes[f"{family}-parent-direct-{engine}"]
            old = original[f"{family}-73-direct-{engine}"]
            comparisons[f"{family}-parent-to-original-{engine}"] = compare(old, parent[:64])
            for seed in cfg["plan_seeds"]:
                for trainer in ("python", "rust"):
                    control = outcomes[f"{family}-{seed}-arithmetic-{trainer}-direct-{engine}"]
                    for arm in cfg["arms"]:
                        key = f"{family}-{seed}-{arm}-{trainer}-direct-{engine}"
                        for split, (lo, hi) in {"repeated": (0, 64), "fresh": (64, 128)}.items():
                            comparisons[f"{key}-{split}-vs-parent"] = compare(parent[lo:hi], outcomes[key][lo:hi])
                            comparisons[f"{key}-{split}-vs-arithmetic"] = compare(control[lo:hi], outcomes[key][lo:hi])
                            if arm == "arithmetic" and seed == 73 and split == "repeated":
                                prior = previous[f"{family}-{trainer}-direct-{engine}"]
                                comparisons[f"{key}-vs-practice-001"] = compare(prior, outcomes[key][:64])
                for arm in cfg["arms"]:
                    for trainer in ("python", "rust"):
                        left = f"{family}-{seed}-{arm}-{trainer}-direct-python"
                        right = f"{family}-{seed}-{arm}-{trainer}-direct-rust"
                        for split, (lo, hi) in {"repeated": (0, 64), "fresh": (64, 128)}.items():
                            comparisons[f"{left}-to-rust-{split}"] = compare(outcomes[left][lo:hi], outcomes[right][lo:hi])
                    left = f"{family}-{seed}-{arm}-python-direct-{engine}"
                    right = f"{family}-{seed}-{arm}-rust-direct-{engine}"
                    for split, (lo, hi) in {"repeated": (0, 64), "fresh": (64, 128)}.items():
                        comparisons[f"{left}-to-rust-trainer-{split}"] = compare(outcomes[left][lo:hi], outcomes[right][lo:hi])

    for key, item in language.items():
        family, seed, arm, trainer, _, engine = key.split("-")
        control = language[f"{family}-{seed}-arithmetic-{trainer}-language-{engine}"]
        item["vs_arithmetic_loss"] = item["loss"] - control["loss"]
        for row, prior in zip(item["sources"], control["sources"], strict=True):
            if row["source"] != prior["source"]:
                raise ValueError("Source order changed")
            row["vs_arithmetic_loss"] = row["loss"] - prior["loss"]

    validation = {}
    for key, row in selection["results"].items():
        log = root / (key + ".jsonl")
        values = lines(log)
        phase = json.loads((root / (key + ".json")).read_text())
        if digest(log) != phase["sha256"]:
            raise ValueError("Validation trace changed")
        validation[key] = {**row, "latency": timing([r["ms"] for r in values]),
                           "cpu_ms": None, "observations": len(values)}
    previous_meta = json.loads(Path("runs/practice-001/metadata.json").read_text())
    split_path = Path("runs/practice-001/splits.json")
    if digest(split_path) != previous_meta["splits_sha256"]:
        raise ValueError("The arithmetic training split changed")
    training_pairs = json.loads(split_path.read_text())["train"]
    counts = Counter(a + b for a, b, _ in training_pairs)
    constant = min(value for value, count in counts.items() if count == max(counts.values()))
    diagnostic = dict(
        added="Post-hoc diagnostic; the rule chooses a constant from the unique training pairs only",
        constant_answer=constant, training_pairs=len(training_pairs), model_calls=0, input_tokens=0, output_tokens=0,
        splits={name: dict(n=sum(q["split"] == name for q in questions),
                           correct=sum(q["expected"] == constant for q in questions if q["split"] == name))
                for name in ("repeated", "fresh")},
    )
    meta["prior_practice_report_sha256"] = digest(Path("docs/studies/practice-001/report.json"))
    meta["prompt_parent_report_sha256"] = digest(Path("docs/studies/prompt-002/report.json"))
    meta["language_parent_report_sha256"] = digest(Path("docs/studies/scoring-001/report.json"))
    meta["selection_source_sha256"] = digest(Path("gpt/rehearsal_validation.py"))
    meta["selection_revision"] = subprocess.check_output(["git", "rev-parse", "eeb9fd2"], text=True).strip()
    meta["optimizer"] = dict(name="Adam", betas=[0.9, 0.999], epsilon=1e-8, gradient_clip_norm=1.0,
                             schedule="Linear warmup then cosine decay", selection="Final update; validation chooses publication seed",
                             training_process_cpu_s=None)
    total_training = sum(v["wall_s"] for v in training.values())
    total_evaluation = sum(v["wall_s"] for v in generation.values()) + sum(v["wall_s"] for v in language.values())
    total_validation = sum(v["wall_s"] for v in validation.values())
    record = dict(metadata=meta, training=training, generation=generation, language=language, validation=validation,
                  selection={**selection["validation"], "selected": selection["selected"], "criterion": selection["criterion"]},
                  constant_baseline=diagnostic, comparisons=comparisons, total_training_worker_s=total_training,
                  total_evaluation_worker_s=total_evaluation, total_validation_worker_s=total_validation)

    destination.mkdir(parents=True)
    write(destination / "report.json", record)
    for filename, rows in (
        ("training.jsonl", training_rows),
        ("outcomes.jsonl", [dict(run=key, **row) for key, values in outcomes.items() for row in values]),
        ("observations.jsonl", observations),
    ):
        (destination / filename).write_text("".join(json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n" for row in rows))
    with (destination / "runs.csv").open("w", newline="") as stream:
        fields = ["family", "seed", "arm", "trainer", "runtime", "split", "n", "parsed", "correct",
                  "lost_vs_parent", "gained_vs_parent", "lost_vs_arithmetic", "gained_vs_arithmetic",
                  "batch_p50_ms", "batch_p95_ms", "batch_p99_ms", "output_tokens_per_s", "cpu_s", "worker_s", "peak_rss_mib"]
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        for key, item in generation.items():
            parts = key.split("-")
            family, engine = parts[0], parts[-1]
            if parts[1] == "parent":
                seed, arm, trainer = "", "parent", ""
            else:
                _, seed, arm, trainer, _, _ = parts
            for split, score in item["splits"].items():
                parent = comparisons.get(f"{key}-{split}-vs-parent", {})
                control = comparisons.get(f"{key}-{split}-vs-arithmetic", {})
                writer.writerow(dict(family=family, seed=seed, arm=arm, trainer=trainer, runtime=engine, split=split,
                    n=score["n"], parsed=score["parsed"], correct=score["correct"],
                    lost_vs_parent=parent.get("lost", 0), gained_vs_parent=parent.get("gained", 0),
                    lost_vs_arithmetic=control.get("lost", ""), gained_vs_arithmetic=control.get("gained", ""),
                    batch_p50_ms=item["latency"]["p50"], batch_p95_ms=item["latency"]["p95"],
                    batch_p99_ms=item["latency"]["p99"], output_tokens_per_s=item["output_tokens_per_s"],
                    cpu_s=item["cpu_ms"] / 1000, worker_s=item["wall_s"], peak_rss_mib=item["peak_rss_mib"]))
    with (destination / "datasets.csv").open("w", newline="") as stream:
        fields = ["family", "seed", "arm", "trainer", "runtime", "source", "loss", "baseline_loss", "delta",
                  "vs_arithmetic_loss", "tokens", "top1", "top5", "ms"]
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        for key, item in language.items():
            family, seed, arm, trainer, _, engine = key.split("-")
            for row in item["sources"]:
                writer.writerow(dict(family=family, seed=seed, arm=arm, trainer=trainer, runtime=engine, **row))
    print("Exported", len(training), "training workers,", len(generation), "generation workers,",
          len(language), "language workers and", len(validation), "validation workers", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("runs/rehearsal-001"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    export(args.input, args.output)
