"""Compare one worked example with direct and unrelated examples on fixed arithmetic questions."""

import argparse
import hashlib
import json
import os
import platform
import random
import re
import subprocess
import sys
from pathlib import Path
from statistics import mean

import torch
from safetensors.torch import save_file

from .benchmark import digest, launch, write
from .model import Config
from .report import timing
from .tokenizer import SHA256, load_tokenizer

CONFIG = Path("configs/prompt-001.json")
ENGINES = ("python", "rust")
SOURCES = (
    "gpt/prompt_study.py", "gpt/measure.py", "gpt/model.py", "gpt/benchmark.py",
    "gpt/tokenizer.py", "rust/src/bench.rs", "rust/src/model.rs", "rust/src/main.rs", "rust/Cargo.lock",
)
EQUATION = re.compile(r"(?<!\d)(\d+)\s*\+\s*(\d+)\s*=\s*(\d+)(?!\d)")
MARKER = re.compile(r"(?i)\b(?:final\s+answer|answer)\s*[:=]\s*(\d+)(?!\d|[.,]\d)")
START = re.compile(r"^\s*(\d+)(?!\d|[.,]\d)(?=\s|[.!?,;]|$)")


def questions(cfg):
    rng = random.Random(cfg["question_seed"])
    pools = {"no_carry": [], "carry": []}
    for a in range(cfg["minimum_operand"], cfg["maximum_operand"] + 1):
        for b in range(a, cfg["maximum_operand"] + 1):
            group = "carry" if a % 10 + b % 10 >= 10 else "no_carry"
            pools[group].append((a, b))
    rows = []
    for group, pool in pools.items():
        for a, b in rng.sample(pool, cfg["questions_per_group"]):
            if rng.randrange(2):
                a, b = b, a
            rows.append(dict(id=len(rows), group=group, a=a, b=b, expected=a + b))
    rng.shuffle(rows)
    for i, row in enumerate(rows):
        row["id"] = i
    return rows


def render(condition, a, b):
    example = {
        "direct": "Q: 8+7? A: 15.",
        "worked": "Q: 8+7? A: 8+2=10, 10+5=15.",
        "irrelevant": "Q: 8+7? A: blue sky and white clouds.",
    }[condition]
    return f"{example} Q: {a}+{b}? A:"


def judge(text, row):
    """Count a numeric answer and verify arithmetic without executing generated content."""
    equations = [tuple(map(int, m.groups())) for m in EQUATION.finditer(text)]
    valid_steps = bool(equations) and all(a + b == c for a, b, c in equations)
    a, b, answer = row["a"], row["b"], row["expected"]
    complete = False
    if valid_steps and len(equations) == 1:
        x, y, z = equations[0]
        complete = (x, y) in ((a, b), (b, a)) and z == answer
    elif valid_steps and len(equations) == 2:
        (x, y, z), (u, v, w) = equations
        complete = x in (a, b) and y + v == (b if x == a else a) and u == z and w == answer
    marked = MARKER.search(text)
    if marked:
        guess = int(marked.group(1))
    elif complete:
        guess = equations[-1][2]
    elif not equations and (first := START.match(text)):
        rest = text[first.end():].lstrip()
        guess = None if rest.startswith(("+", "-", "=", "*", "/")) else int(first.group(1))
    else:
        guess = None
    return dict(parsed=guess is not None, correct=guess == answer, equations=len(equations),
                valid_steps=valid_steps, complete_proof=complete)


def prepare(root, cfg, tokenizer):
    rows = questions(cfg)
    raw = {condition: [tokenizer.encode(render(condition, r["a"], r["b"])).ids for r in rows]
           for condition in cfg["conditions"]}
    width = max(len(ids) for v in raw.values() for ids in v)
    pad = tokenizer.encode(".").ids
    if len(pad) != 1 or width + cfg["generated_tokens"] > 256:
        raise ValueError("Padding or context assumptions failed")
    counts = {}
    for condition, inputs in raw.items():
        padded = [[pad[0]] * (width - len(ids)) + ids for ids in inputs]
        path = root / (condition + ".safetensors")
        save_file({"ids": torch.tensor(padded, dtype=torch.int64)}, path)
        os.chmod(path, 0o600)
        counts[condition] = dict(sha256=digest(path), min_tokens=min(map(len, inputs)),
                                 max_tokens=max(map(len, inputs)),
                                 padding_tokens=sum(width - len(v) for v in inputs),
                                 fit_32_unpadded=sum(len(v) + cfg["generated_tokens"] <= 32 for v in inputs))
    private = root / "questions.json"
    write(private, rows)
    os.chmod(private, 0o600)
    return rows, width, counts


def collect(output, binary, config_path=CONFIG):
    cfg = json.loads(config_path.read_text())
    if output.exists() or output.is_symlink():
        raise FileExistsError("Choose a fresh output folder")
    if not output.resolve().is_relative_to(Path("runs").resolve()):
        raise ValueError("Keep raw model outputs under runs/")
    if cfg["example"] != [8, 7] or cfg["conditions"] != ["direct", "worked", "irrelevant"]:
        raise ValueError("Unexpected prompt configuration")
    source_name = cfg["checkpoint_source"]
    if source_name == "whole-001":
        sources = {family: Path("docs/studies/whole-001/report.json") for family in cfg["models"]}
    elif source_name == "paired-mixtures" and cfg["training_seeds"] == [73]:
        sources = {"gpt1": Path("docs/experiments/paired-005/report.json"),
                   "gpt2": Path("docs/experiments/paired-006/report.json")}
    else:
        raise ValueError("Unexpected checkpoint selection")
    reports = {family: json.loads(path.read_text()) for family, path in sources.items()}
    weights = {}
    for family in cfg["models"]:
        for seed in cfg["training_seeds"]:
            if source_name == "whole-001":
                key, rel, context = f"{family}-{seed}-whole-python", f"whole-001/{family}-{seed}-whole-python", 256
            else:
                key, rel, context = "logic-python", f"paired-{'005' if family == 'gpt1' else '006'}/logic-python", 32
            folder = Path("runs") / rel
            config, weight = folder / "config.json", folder / "weights.safetensors"
            spec = Config.load(config)
            if spec.context != context or spec.architecture != family or digest(weight) != reports[family]["runs"][key]["weights_sha256"]:
                raise ValueError("Checkpoint differs from the recorded training study")
            weights[family + "-" + str(seed)] = dict(sha256=digest(weight), config_sha256=digest(config),
                                                     config=vars(spec), parent=rel)
    output.mkdir(parents=True, mode=0o700)
    tok = load_tokenizer(Path("datasets"))
    rows, width, inputs = prepare(output, cfg, tok)
    if any(width + cfg["generated_tokens"] > item["config"]["context"] for item in weights.values()):
        raise ValueError("The common prompt and output budget exceed the model context")
    if len(rows) % cfg["batch"]:
        raise ValueError("Use complete batches")
    worker_order = []
    for seed_index, seed in enumerate(cfg["training_seeds"]):
        for model in cfg["models"] if seed_index % 2 == 0 else cfg["models"][::-1]:
            conditions = cfg["conditions"][seed_index:] + cfg["conditions"][:seed_index]
            for pos, condition in enumerate(conditions):
                for engine in ENGINES if (seed_index + pos) % 2 == 0 else ENGINES[::-1]:
                    worker_order.append(f"{model}-{seed}-{condition}-{engine}")
    metadata = dict(settings=cfg, model_source_sha256={k: digest(v) for k, v in sources.items()},
                    models=weights, tokenizer_sha256=SHA256, question_sha256=digest(output / "questions.json"),
                    inputs=inputs, input_tokens=width, output_tokens=cfg["generated_tokens"],
                    fit_32_matched=len(rows) if width + cfg["generated_tokens"] <= 32 else 0,
                    fit_256_matched=len(rows), order=worker_order, system=platform.system(),
                    machine=platform.machine(), python=platform.python_version(), torch=str(torch.__version__),
                    rust=subprocess.check_output(["rustc", "--version"], text=True).strip(),
                    rust_binary=digest(binary), git_revision=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
                    sources={p: digest(Path(p)) for p in SOURCES}, reference="arXiv:2201.11903")
    write(output / "metadata.json", metadata)
    for i, key in enumerate(worker_order, 1):
        family, seed, condition, engine = key.split("-")
        parent = Path("runs") / weights[family + "-" + seed]["parent"]
        config, weight = parent / "config.json", parent / "weights.safetensors"
        if digest(weight) != weights[family + "-" + seed]["sha256"] or digest(binary) != metadata["rust_binary"]:
            raise ValueError("Worker or checkpoint changed")
        command = [sys.executable, "-m", "gpt.measure"] if engine == "python" else [str(binary)]
        command += ["--config", str(config), "--weights", str(weight), "--threads", str(cfg["threads"])]
        if engine == "rust":
            command.append("bench")
        command += ["--greedy", "--kv-cache", "--cpu-clock", "--input", str(output / (condition + ".safetensors")),
                    "--batch", str(cfg["batch"]), "--generate", str(cfg["generated_tokens"])]
        log = output / (key + ".jsonl")
        phase = launch(command, log)
        records = [json.loads(line) for line in log.read_text().splitlines()]
        if len(records) != len(rows) // cfg["batch"]:
            raise ValueError("A worker returned an incomplete run")
        write(output / (key + ".json"), {**phase, "sha256": digest(log)})
        print(i, "/", len(worker_order), key, round(phase["wall_s"], 2), "seconds", flush=True)
    if any(digest(Path(p)) != h for p, h in metadata["sources"].items()):
        raise ValueError("Source changed while workers were running")
    print("All prompt workers complete", flush=True)


def analyze(root, output, config_path=CONFIG):
    meta = json.loads((root / "metadata.json").read_text())
    cfg = meta["settings"]
    if cfg != json.loads(config_path.read_text()) or digest(root / "questions.json") != meta["question_sha256"]:
        raise ValueError("Study settings or questions changed")
    q = json.loads((root / "questions.json").read_text())
    if q != questions(cfg):
        raise ValueError("Different questions")
    if output.exists() or output.is_symlink():
        raise FileExistsError("Choose a fresh report directory")
    output.mkdir(parents=True)
    tok = load_tokenizer(Path("datasets"))
    scores, results, observations = {}, {}, []
    for key in meta["order"]:
        family, seed, condition, engine = key.split("-")
        log = root / (key + ".jsonl")
        phase = json.loads((root / (key + ".json")).read_text())
        if digest(log) != phase["sha256"] or digest(root / (condition + ".safetensors")) != meta["inputs"][condition]["sha256"]:
            raise ValueError("Worker or prompt digest changed")
        batches = [json.loads(line) for line in log.read_text().splitlines()]
        values = []
        for n, batch in enumerate(batches):
            if set(batch) != {"index", "tokens", "ms", "first_ms", "cpu_ms"} or batch["index"] != n * cfg["batch"]:
                raise ValueError("Unexpected batch structure")
            if len(batch["tokens"]) != cfg["batch"] or min(batch["ms"], batch["first_ms"], batch["cpu_ms"]) <= 0:
                raise ValueError("Bad batch timing or size")
            observations.append(dict(run=key, index=batch["index"], ms=batch["ms"], first_ms=batch["first_ms"], cpu_ms=batch["cpu_ms"]))
            for j, tokens in enumerate(batch["tokens"]):
                if len(tokens) != cfg["generated_tokens"] or any(type(v) is not int or not 0 <= v < 40478 for v in tokens):
                    raise ValueError("Bad generated sequence")
                row = q[batch["index"] + j]
                outcome = judge(tok.decode(tokens), row)
                outcome.update(id=row["id"], group=row["group"], sha256=hashlib.sha256(json.dumps(tokens,separators=(",", ":")).encode()).hexdigest())
                values.append(outcome)
        scores[key] = values
        summary = dict(n=len(values), parsed=sum(r["parsed"] for r in values), correct=sum(r["correct"] for r in values),
                       steps_present=sum(r["equations"] > 0 for r in values), valid_steps=sum(r["valid_steps"] for r in values),
                       complete_proof=sum(r["complete_proof"] for r in values))
        summary["groups"] = {g: {k: sum(r[k] for r in values if r["group"] == g) for k in ("parsed", "correct", "valid_steps", "complete_proof")}
                             for g in ("no_carry", "carry")}
        summary.update(batch_latency=timing([b["ms"] for b in batches]), first_token=timing([b["first_ms"] for b in batches]),
                       cpu_ms=sum(b["cpu_ms"] for b in batches), wall_s=phase["wall_s"], peak_rss_mib=phase["peak_rss_mib"],
                       rss_samples=phase["rss_samples"], output_tokens=len(values) * cfg["generated_tokens"],
                       input_tokens=len(values) * meta["input_tokens"], calls=len(values))
        results[key] = summary
    compare = {}
    for family in cfg["models"]:
        for seed in cfg["training_seeds"]:
            for engine in ENGINES:
                for old in ("direct", "irrelevant"):
                    before = scores[f"{family}-{seed}-{old}-{engine}"]
                    after = scores[f"{family}-{seed}-worked-{engine}"]
                    compare[f"{family}-{seed}-{old}-to-worked-{engine}"] = dict(
                        lost=sum(x["correct"] and not y["correct"] for x,y in zip(before,after,strict=True)),
                        gained=sum(not x["correct"] and y["correct"] for x,y in zip(before,after,strict=True)),
                        changed_outputs=sum(x["sha256"] != y["sha256"] for x,y in zip(before,after,strict=True)),
                        extra_calls=0, extra_input_tokens=0, extra_output_tokens=0)
    parity = {}
    for family in cfg["models"]:
        for seed in cfg["training_seeds"]:
            for condition in cfg["conditions"]:
                before = scores[f"{family}-{seed}-{condition}-python"]
                after = scores[f"{family}-{seed}-{condition}-rust"]
                parity[f"{family}-{seed}-{condition}"] = dict(
                    changed_outputs=sum(x["sha256"] != y["sha256"] for x,y in zip(before,after,strict=True)),
                    lost=sum(x["correct"] and not y["correct"] for x,y in zip(before,after,strict=True)),
                    gained=sum(not x["correct"] and y["correct"] for x,y in zip(before,after,strict=True)))
    public = []
    for key in meta["order"]:
        public.extend(dict(run=key, **row) for row in scores[key])
    (output / "outcomes.jsonl").write_text("".join(json.dumps(r,separators=(",", ":"),allow_nan=False)+"\n" for r in public))
    (output / "observations.jsonl").write_text("".join(json.dumps(r,separators=(",", ":"),allow_nan=False)+"\n" for r in observations))
    report = dict(metadata=meta, runs=results, comparisons=compare, parity=parity,
                  total_worker_s=sum(r["wall_s"] for r in results.values()))
    write(output / "report.json", report)
    for family in cfg["models"]:
        for condition in cfg["conditions"]:
            keys = [f"{family}-{s}-{condition}-python" for s in cfg["training_seeds"]]
            print(family, condition, "accuracy", round(mean(results[k]["correct"] / results[k]["n"] for k in keys), 4),
                  "parsed", sum(results[k]["parsed"] for k in keys), "of", sum(results[k]["n"] for k in keys), flush=True)
    print(len(results), "workers", len(public), "questions scored", sum(p["changed_outputs"] for p in parity.values()), "changed Python/Rust sequences", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, default=Path("runs/prompt-001"))
    p.add_argument("--binary", type=Path, default=Path("rust/target/debug/transformer-forge"))
    p.add_argument("--config", type=Path, default=CONFIG)
    p.add_argument("--report", type=Path, help="Export safe measurements into a fresh staging folder")
    args = p.parse_args()
    if args.report:
        analyze(args.output, args.report, args.config)
    else:
        collect(args.output, args.binary, args.config)


if __name__ == "__main__":
    main()
