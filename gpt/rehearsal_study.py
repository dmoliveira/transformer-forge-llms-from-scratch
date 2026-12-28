"""Prepare and run matched arithmetic and language-rehearsal experiments."""

import argparse
import json
import os
import platform
import random
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file, save_file

from .benchmark import digest, launch, write
from .blend import CORE, POOL, REPLACEMENTS, SOURCES
from .practice_study import PARENTS, splits, window
from .prompt_study import render
from .tokenizer import SHA256, load_tokenizer

CONFIG = Path("configs/rehearsal-001.json")
POOL_DIR = Path("runs/paired-006/pools/logic/packed/blend/v1")
PRIOR = Path("runs/practice-001")
PROMPTS = Path("runs/prompt-002")
SCORING = Path("runs/scoring-001/selected.safetensors")
SOURCE_FILES = (
    "gpt/rehearsal_study.py", "gpt/practice_study.py", "gpt/prompt_study.py",
    "gpt/train.py", "gpt/plan.py", "gpt/model.py", "gpt/benchmark.py", "gpt/measure.py",
    "gpt/tokenizer.py", "gpt/blend.py", "rust/src/main.rs", "rust/src/model.rs",
    "rust/src/plan.rs", "rust/src/bench.rs", "rust/Cargo.lock",
)


def source_map(manifest):
    """Reconstruct the existing 5,000-token source blocks, including replacements."""
    names = (*CORE, *SOURCES)
    ids = np.tile(np.repeat(np.arange(len(CORE), dtype=np.uint8), 5000), POOL // 20000)
    end = POOL
    for replacement in REPLACEMENTS.values():
        end -= sum(replacement.values())
        cursor = end
        for name, count in replacement.items():
            ids[cursor:cursor + count] = names.index(name)
            cursor += count
    counts = np.bincount(ids, minlength=len(names))
    if counts.tolist() != [manifest["tokens"][name] for name in names]:
        raise ValueError("Cannot reconcile the twelve-source mixture")
    return names, ids


def fingerprints(rows, width=29):
    """All contiguous width-token spans, including starts within a longer test row."""
    result = set()
    for row in rows:
        values = np.asarray(row, dtype="<u2")
        for start in range(len(values) - width + 1):
            result.add(values[start:start + width].tobytes())
    return result


def fresh_questions(seed, tokenizer, prompt_tokens):
    pools = {"no_carry": [], "carry": []}
    for a in range(10, 30):
        for b in range(50, 70):
            group = "carry" if a % 10 + b % 10 >= 10 else "no_carry"
            if len(tokenizer.encode(str(a + b)).ids) == 1 and all(
                len(tokenizer.encode(render("direct", x, y)).ids) <= prompt_tokens
                for x, y in ((a, b), (b, a))
            ):
                pools[group].append((a, b))
    rng = random.Random(seed)
    rows = []
    for group, pool in pools.items():
        for a, b in rng.sample(pool, 32):
            if rng.randrange(2):
                a, b = b, a
            rows.append(dict(id=0, group=group, a=a, b=b, expected=a + b, split="fresh"))
    rng.shuffle(rows)
    for i, row in enumerate(rows, 64):
        row["id"] = i
    return rows


def sampled_language(pool, by_source, banned, count, seed):
    rng = random.Random(seed)
    chosen, starts = [], []
    rejects = {"boundary": 0, "heldout": 0}
    while len(chosen) < count:
        start = rng.randrange(len(pool) - 32)
        if by_source[start] != by_source[start + 32]:
            rejects["boundary"] += 1
            continue
        row = np.asarray(pool[start:start + 33], dtype="<u2")
        if fingerprints([row]) & banned:
            rejects["heldout"] += 1
            continue
        chosen.append(row.astype(np.int64))
        starts.append(start)
    return np.stack(chosen), np.asarray(starts, dtype=np.int64), rejects


def language_screen():
    report = json.loads(Path("docs/experiments/paired-006/report.json").read_text())
    all_rows = []
    for name, info in report["metadata"]["datasets"].items():
        file = Path("runs/paired-006") / (name + ".safetensors")
        if digest(file) != info["test_sha256"]:
            raise ValueError("Historical test input changed: " + name)
        rows = load_file(file)["ids"].numpy()
        if rows.shape != (128, 33):
            raise ValueError("Unexpected historical test shape")
        all_rows.extend(rows)
    validation = np.fromfile(POOL_DIR / "validation.bin", dtype="<u2")
    test = fingerprints(all_rows)
    valid = fingerprints([validation])
    return test | valid, dict(test_rows=len(all_rows), validation_tokens=len(validation),
                              test_spans=len(test), validation_spans=len(valid))


def prepare(root, cfg):
    if root.exists() or root.is_symlink() or not root.resolve().is_relative_to(Path("runs").resolve()):
        raise ValueError("Choose a fresh local run folder")
    previous = json.loads((PRIOR / "metadata.json").read_text())
    prompt_meta = json.loads((PROMPTS / "metadata.json").read_text())
    score_meta = json.loads(Path("docs/studies/scoring-001/report.json").read_text())["metadata"]
    if digest(PROMPTS / "questions.json") != previous["test_questions_sha256"]:
        raise ValueError("The repeated questions changed")
    if digest(PROMPTS / "direct.safetensors") != prompt_meta["inputs"]["direct"]["sha256"]:
        raise ValueError("The repeated inputs changed")
    if digest(SCORING) != score_meta["selected_sha256"]:
        raise ValueError("The screened language test changed")
    manifest = json.loads((POOL_DIR / "manifest.json").read_text())
    for split in ("train", "validation"):
        if digest(POOL_DIR / (split + ".bin")) != manifest[split + "_sha256"]:
            raise ValueError("The parent mixture changed")
    names, by_source = source_map(manifest)
    pool = np.memmap(POOL_DIR / "train.bin", dtype="<u2", mode="r")
    banned, screen = language_screen()
    prior_cfg = json.loads(Path("configs/practice-001.json").read_text())
    questions = json.loads((PROMPTS / "questions.json").read_text())
    train_pairs, validation_pairs = splits(prior_cfg, questions)
    tokenizer = load_tokenizer(Path("datasets"))
    fresh = fresh_questions(cfg["fresh_question_seed"], tokenizer, cfg["prompt_tokens"])
    validation = torch.tensor([window(tokenizer, a, b, prior_cfg) for a, b, _ in validation_pairs],
                              dtype=torch.int64)
    old_plan = load_file(PRIOR / "plan.safetensors")
    if digest(PRIOR / "plan.safetensors") != previous["plan_sha256"] or not torch.equal(
        old_plan["validation"], validation
    ):
        raise ValueError("The original practice plan changed")
    old_ids = load_file(PROMPTS / "direct.safetensors")["ids"]
    pad = tokenizer.encode(".").ids
    fresh_ids = []
    for row in fresh:
        ids = tokenizer.encode(render("direct", row["a"], row["b"])).ids
        fresh_ids.append([pad[0]] * (cfg["prompt_tokens"] - len(ids)) + ids)
    ids = torch.cat((old_ids, torch.tensor(fresh_ids, dtype=torch.int64)), dim=0)
    if ids.shape != (128, 28) or cfg["prompt_tokens"] + cfg["generated_tokens"] > cfg["context"]:
        raise ValueError("Question budget changed")
    root.mkdir(mode=0o700, parents=True)
    question_file = root / "questions.json"
    write(question_file, [{**q, "split": "repeated"} for q in questions] + fresh)
    os.chmod(question_file, 0o600)
    input_file = root / "direct.safetensors"
    save_file({"ids": ids}, input_file)
    os.chmod(input_file, 0o600)
    plans = {}
    for seed in cfg["plan_seeds"]:
        rng = random.Random(cfg["arithmetic_seeds"][str(seed)])
        arithmetic = []
        for _ in range(cfg["steps"] * cfg["batch"]):
            a, b, _ = rng.choice(train_pairs)
            if rng.randrange(2):
                a, b = b, a
            arithmetic.append(window(tokenizer, a, b, prior_cfg))
        arithmetic = torch.tensor(arithmetic, dtype=torch.int64).reshape(cfg["steps"], cfg["batch"], 33)
        if seed == 73 and not torch.equal(arithmetic, old_plan["train"]):
            raise ValueError("The seed-73 arithmetic plan differs from practice-001")
        language, starts, rejects = sampled_language(
            pool, by_source, banned, cfg["steps"] * cfg["batch"], cfg["language_seeds"][str(seed)]
        )
        language = torch.from_numpy(language.reshape(cfg["steps"], cfg["batch"], 33))
        mixed = torch.stack([arithmetic[:, :4], language[:, :4]], dim=2).reshape(cfg["steps"], 8, 33)
        values = {"arithmetic": arithmetic, "mixed": mixed, "language": language}
        startfile = root / f"starts-{seed}.npy"
        np.save(startfile, starts)
        os.chmod(startfile, 0o600)
        counts = {}
        for arm in cfg["arms"]:
            file = root / f"plan-{seed}-{arm}.safetensors"
            save_file({"train": values[arm], "validation": validation}, file)
            os.chmod(file, 0o600)
            used = starts.reshape(cfg["steps"], cfg["batch"])
            used = used[:, :4].reshape(-1) if arm == "mixed" else used.reshape(-1)
            source_counts = np.bincount(by_source[used], minlength=len(names))
            counts[arm] = {
                "sha256": digest(file),
                "arithmetic_targets": cfg["steps"] * (8 if arm == "arithmetic" else 4 if arm == "mixed" else 0),
                "language_targets": cfg["steps"] * (0 if arm == "arithmetic" else 4 if arm == "mixed" else 8),
                "language_by_source": dict(zip(names, (source_counts if arm != "arithmetic" else source_counts * 0).tolist(), strict=True)),
            }
        plans[str(seed)] = dict(arms=counts, starts_sha256=digest(startfile),
                                 unique_language_starts=len(set(starts.tolist())), rejections=rejects)
    models = {}
    for family in cfg["families"]:
        parent = Path("runs") / PARENTS[family] / "logic-python"
        old = previous["models"][family]
        if digest(parent / "weights.safetensors") != old["parent_sha256"]:
            raise ValueError("Parent weights changed")
        config = root / (family + "-config.json")
        config.write_bytes((PRIOR / (family + "-config.json")).read_bytes())
        if digest(config) != old["config_sha256"]:
            raise ValueError("Parent configuration changed")
        models[family] = old
    binary = Path("rust/target/debug/transformer-forge")
    processor = subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip() if platform.system() == "Darwin" else platform.processor()
    metadata = dict(settings=cfg, models=models, plans=plans, screen=screen, processor=processor,
                    input_sha256=digest(input_file), question_sha256=digest(question_file),
                    old_question_sha256=previous["test_questions_sha256"], language_test_sha256=digest(SCORING),
                    pool_sha256=manifest["train_sha256"], validation_pool_sha256=manifest["validation_sha256"],
                    tokenizer_sha256=SHA256, train_pairs=len(train_pairs), validation_pairs=len(validation_pairs),
                    questions={"repeated": 64, "fresh": 64}, source_names=list(names),
                    system=platform.system(), machine=platform.machine(), python=platform.python_version(),
                    torch=str(torch.__version__), rust=subprocess.check_output(["rustc", "--version"], text=True).strip(),
                    rust_binary=digest(binary), sources={p: digest(Path(p)) for p in SOURCE_FILES},
                    git_revision=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip())
    write(root / "metadata.json", metadata)
    print("Prepared 6 shared plans and two 64-question banks; exact 29-token screen applied", flush=True)


def train(root):
    meta = json.loads((root / "metadata.json").read_text())
    cfg = meta["settings"]
    binary = Path("rust/target/debug/transformer-forge")
    if digest(binary) != meta["rust_binary"] or any(digest(Path(p)) != h for p, h in meta["sources"].items()):
        raise ValueError("Binary or source changed after preparation")
    order = [(seed, family, arm, trainer) for seed in cfg["plan_seeds"] for family in cfg["families"]
             for arm in cfg["arms"] for trainer in ("python", "rust")]
    for index, (seed, family, arm, trainer) in enumerate(order):
        if index % 2:
            continue
        pair = order[index:index + 2]
        if (index // 2) % 2:
            pair.reverse()
        for s, f, a, engine in pair:
            key = f"{f}-{s}-{a}-{engine}"
            output, phase = root / key, root / (key + "-train.json")
            if phase.is_file():
                done = json.loads(phase.read_text())
                if digest(output / "weights.safetensors") != done["weights_sha256"] or digest(output / "metrics.jsonl") != done["metrics_sha256"]:
                    raise ValueError("Completed worker changed: " + key)
                continue
            if output.exists() or phase.exists() or (root / (key + "-train.log")).exists():
                raise FileExistsError("Preserve the partial worker: " + key)
            plan = root / f"plan-{s}-{a}.safetensors"
            if digest(plan) != meta["plans"][str(s)]["arms"][a]["sha256"]:
                raise ValueError("Training plan changed")
            parent = Path("runs") / meta["models"][f]["parent"] / "weights.safetensors"
            if digest(parent) != meta["models"][f]["parent_sha256"] or digest(root / (f + "-config.json")) != meta["models"][f]["config_sha256"]:
                raise ValueError("Parent checkpoint or effective configuration changed")
            command = [sys.executable, "-m", "gpt.train"] if engine == "python" else [str(binary)]
            command += ["--config", str(root / (f + "-config.json")), "--weights", str(parent),
                        "--device", cfg["device"], "--threads", str(cfg["threads"]), "--seed", str(s)]
            if engine == "rust":
                command.append("train")
            command += ["--batch-plan", str(plan), "--step-seed", str(s), "--steps", str(cfg["steps"]),
                        "--micro-batch", str(cfg["batch"]), "--metrics", "--eval-every", str(cfg["eval_every"]),
                        "--eval-windows", "64", "--target-position", str(cfg["target_position"]), "--output", str(output)]
            print("Training", key, flush=True)
            result = launch(command, root / (key + "-train.log"))
            result.update(weights_sha256=digest(output / "weights.safetensors"), metrics_sha256=digest(output / "metrics.jsonl"))
            write(phase, result)
            print("Finished", key, round(result["wall_s"], 2), "seconds", flush=True)


def evaluate(root):
    meta = json.loads((root / "metadata.json").read_text())
    cfg = meta["settings"]
    binary = Path("rust/target/debug/transformer-forge")
    if digest(binary) != meta["rust_binary"] or digest(root / "direct.safetensors") != meta["input_sha256"] or digest(SCORING) != meta["language_test_sha256"]:
        raise ValueError("Evaluation inputs or binary changed")
    workers = []
    for family in cfg["families"]:
        parent = Path("runs") / meta["models"][family]["parent"] / "weights.safetensors"
        if digest(parent) != meta["models"][family]["parent_sha256"] or digest(root / (family + "-config.json")) != meta["models"][family]["config_sha256"]:
            raise ValueError("Parent checkpoint or effective configuration changed")
        workers.extend((f"{family}-parent-direct-{engine}", family, parent, "direct", engine) for engine in ("python", "rust"))
        for seed in cfg["plan_seeds"]:
            for arm in cfg["arms"]:
                for trainer in ("python", "rust"):
                    key = f"{family}-{seed}-{arm}-{trainer}"
                    phase = json.loads((root / (key + "-train.json")).read_text())
                    weight = root / key / "weights.safetensors"
                    if digest(weight) != phase["weights_sha256"]:
                        raise ValueError("Trained checkpoint changed")
                    for condition in ("direct", "language"):
                        workers.extend((f"{key}-{condition}-{engine}", family, weight, condition, engine)
                                       for engine in ("python", "rust"))
    for key, family, weight, condition, engine in workers:
        phase, log = root / (key + ".json"), root / (key + ".jsonl")
        if phase.is_file():
            if digest(log) != json.loads(phase.read_text())["sha256"]:
                raise ValueError("Completed evaluation changed: " + key)
            continue
        if log.exists() or phase.exists():
            raise FileExistsError("Preserve the partial evaluation: " + key)
        command = [sys.executable, "-m", "gpt.measure"] if engine == "python" else [str(binary)]
        command += ["--config", str(root / (family + "-config.json")), "--weights", str(weight), "--threads", "1"]
        if engine == "rust":
            command.append("bench")
        command += ["--input", str(root / "direct.safetensors" if condition == "direct" else SCORING), "--batch", "8"]
        if condition == "direct":
            command += ["--greedy", "--kv-cache", "--cpu-clock", "--generate", str(cfg["generated_tokens"])]
        print("Evaluating", key, flush=True)
        result = launch(command, log)
        write(phase, {**result, "sha256": digest(log)})
    print("All", len(workers), "evaluation workers completed", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("runs/rehearsal-001"))
    parser.add_argument("--mode", choices=("prepare", "train", "evaluate"), required=True)
    args = parser.parse_args()
    if args.mode == "prepare":
        prepare(args.output, json.loads(CONFIG.read_text()))
    elif args.mode == "train":
        train(args.output)
    else:
        evaluate(args.output)


if __name__ == "__main__":
    main()
