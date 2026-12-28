"""Train matched language models on disjoint synthetic arithmetic questions."""

import argparse
import json
import os
import platform
import random
import subprocess
import sys
from pathlib import Path

import torch
from safetensors.torch import save_file

from .benchmark import digest, launch, write
from .model import Config
from .prompt_study import render
from .tokenizer import SHA256, load_tokenizer

CONFIG = Path("configs/practice-001.json")
SOURCES = ("gpt/practice_study.py", "gpt/prompt_study.py", "gpt/train.py", "gpt/plan.py", "gpt/model.py",
           "gpt/benchmark.py", "gpt/measure.py", "gpt/tokenizer.py", "rust/src/main.rs", "rust/src/model.rs",
           "rust/src/plan.rs", "rust/src/bench.rs", "rust/Cargo.lock")
PARENTS = {"gpt1": "paired-005", "gpt2": "paired-006"}


def splits(cfg, heldout):
    exclude = {tuple(sorted((r["a"], r["b"]))) for r in heldout}
    pools = {"carry": [], "no_carry": []}
    for a in range(10, 50):
        for b in range(a, 50):
            if (a, b) not in exclude:
                pools["carry" if a % 10 + b % 10 >= 10 else "no_carry"].append((a, b))
    rng = random.Random(cfg["split_seed"])
    validation = []
    train = []
    for name, values in pools.items():
        chosen = set(rng.sample(values, cfg["validation_per_group"]))
        validation.extend((a, b, name) for a, b in sorted(chosen))
        train.extend((a, b, name) for a, b in values if (a, b) not in chosen)
    valid = {(a, b) for a, b, _ in validation}
    training = {(a, b) for a, b, _ in train}
    if len(exclude) != 64 or len(valid) != 64 or len(training | valid | exclude) != 820:
        raise ValueError("Expected a complete set of distinct unordered operand pairs")
    if training & valid or training & exclude or valid & exclude:
        raise ValueError("Operand splits overlap")
    return train, validation


def window(tok, a, b, cfg):
    prompt = tok.encode(render("direct", a, b)).ids
    pad = tok.encode(".").ids
    answer = tok.encode(str(a + b)).ids
    if len(pad) != 1 or len(answer) != 1 or len(prompt) > cfg["prompt_tokens"]:
        raise ValueError("Expected one-token integer answers and a fitting prompt")
    row = [pad[0]] * (cfg["prompt_tokens"] - len(prompt)) + prompt + answer
    row += [pad[0]] * (cfg["context"] + 1 - len(row))
    if len(row) != cfg["context"] + 1 or row[cfg["target_position"]] != answer[0]:
        raise ValueError("Bad supervised training window")
    return row


def prepare(root, cfg):
    if root.exists() or root.is_symlink() or not root.resolve().is_relative_to(Path("runs").resolve()):
        raise ValueError("Choose a fresh local run folder")
    root.mkdir(mode=0o700, parents=True)
    prior = Path("runs/prompt-002")
    prior_meta = json.loads((prior / "metadata.json").read_text())
    heldout = json.loads((prior / "questions.json").read_text())
    if digest(prior / "questions.json") != prior_meta["question_sha256"]:
        raise ValueError("Held-out questions changed")
    if prior_meta["input_tokens"] != cfg["prompt_tokens"] or prior_meta["output_tokens"] != 4:
        raise ValueError("Different prompt or output budget")
    train, validation = splits(cfg, heldout)
    tok = load_tokenizer(Path("datasets"))
    rng = random.Random(cfg["sample_seed"])
    samples = []
    for _ in range(cfg["steps"]):
        batch = []
        for _ in range(cfg["batch"]):
            a,b,_ = rng.choice(train)
            if rng.randrange(2):
                a,b = b,a
            batch.append(window(tok,a,b,cfg))
        samples.append(batch)
    val = [window(tok,a,b,cfg) for a,b,_ in validation]
    plan = root / "plan.safetensors"
    save_file({"train": torch.tensor(samples,dtype=torch.int64),"validation": torch.tensor(val,dtype=torch.int64)},plan)
    os.chmod(plan,0o600)
    split = root / "splits.json"
    write(split, {"train":train,"validation":validation,"test":[[r["a"],r["b"]] for r in heldout]})
    os.chmod(split,0o600)
    models={}
    for family in cfg["families"]:
        parent=Path("runs")/PARENTS[family]/"logic-python"
        ref=Path("docs/experiments")/PARENTS[family]/"report.json"
        record=json.loads(ref.read_text())["runs"]["logic-python"]
        if digest(parent/"weights.safetensors")!=record["weights_sha256"]:
            raise ValueError("Parent checkpoint changed")
        model=vars(Config.load(parent/"config.json")).copy()
        model.update(batch_size=cfg["batch"],peak_lr=cfg["peak_lr"],warmup=cfg["warmup"],dropout=cfg["dropout"])
        write(root/(family+"-config.json"),model)
        models[family]=dict(parent=PARENTS[family]+"/logic-python",parent_sha256=record["weights_sha256"],
                            parent_report_sha256=digest(ref),config=model,config_sha256=digest(root/(family+"-config.json")))
    sources={p:digest(Path(p)) for p in SOURCES}
    meta=dict(settings=cfg,models=models,plan_sha256=digest(plan),splits_sha256=digest(split),
              test_questions_sha256=prior_meta["question_sha256"],tokenizer_sha256=SHA256,
              prompt_sha256={c:prior_meta["inputs"][c]["sha256"] for c in ("direct","worked","irrelevant")},
              train_pairs=len(train),validation_pairs=len(validation),test_pairs=len(heldout),
              train_examples=cfg["steps"]*cfg["batch"],supervised_targets=cfg["steps"]*cfg["batch"],
              context_positions=cfg["steps"]*cfg["batch"]*cfg["prompt_tokens"],
              validation_split="Unordered operand pairs, disjoint from both practice and test",
              torch=str(torch.__version__),python=platform.python_version(),machine=platform.machine(),system=platform.system(),
              rust=subprocess.check_output(["rustc","--version"],text=True).strip(),
              rust_binary=digest(Path("rust/target/debug/transformer-forge")),
              git_revision=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),sources=sources)
    write(root/"metadata.json",meta)
    print("Prepared",len(train),"training pairs,",len(validation),"validation pairs and",len(heldout),"test pairs",flush=True)
    print(meta["train_examples"],"supervised targets;",meta["context_positions"],"input positions per training worker",flush=True)


def train(root):
    meta=json.loads((root/"metadata.json").read_text())
    cfg=meta["settings"]
    binary=Path("rust/target/debug/transformer-forge")
    if digest(binary)!=meta["rust_binary"] or digest(root/"plan.safetensors")!=meta["plan_sha256"]:
        raise ValueError("Binary or training plan changed")
    if any(digest(Path(p))!=h for p,h in meta["sources"].items()):
        raise ValueError("Source changed after preparation")
    schedule=[("gpt1","python"),("gpt1","rust"),("gpt2","rust"),("gpt2","python")]
    for index,(family,engine) in enumerate(schedule,1):
        key=family+"-"+engine
        output=root/key
        if output.exists() or (root/(key+"-train.json")).exists():
            raise FileExistsError("Preserve the original worker output")
        model=meta["models"][family]
        parent=Path("runs")/model["parent"]/"weights.safetensors"
        if digest(parent)!=model["parent_sha256"]:
            raise ValueError("Parent checkpoint changed")
        command=[sys.executable,"-m","gpt.train"] if engine=="python" else [str(binary)]
        command += ["--config",str(root/(family+"-config.json")),"--weights",str(parent),"--device",cfg["device"],
                    "--threads",str(cfg["threads"]),"--seed",str(cfg["training_seed"])]
        if engine=="rust":
            command.append("train")
        command += ["--batch-plan",str(root/"plan.safetensors"),"--step-seed",str(cfg["training_seed"]),
                    "--steps",str(cfg["steps"]),"--micro-batch",str(cfg["batch"]),"--metrics",
                    "--eval-every",str(cfg["eval_every"]),"--eval-windows",str(2*cfg["validation_per_group"]),
                    "--target-position",str(cfg["target_position"]),"--output",str(output)]
        print(index,"/",len(schedule),"training",key,flush=True)
        result=launch(command,root/(key+"-train.log"))
        result.update(weights_sha256=digest(output/"weights.safetensors"),metrics_sha256=digest(output/"metrics.jsonl"))
        write(root/(key+"-train.json"),result)
        print("Finished",key,round(result["wall_s"],2),"seconds",flush=True)


def evaluate(root):
    meta=json.loads((root/"metadata.json").read_text())
    cfg=meta["settings"]
    binary=Path("rust/target/debug/transformer-forge")
    if digest(binary)!=meta["rust_binary"]:
        raise ValueError("Rust binary changed")
    for family in cfg["families"]:
        for trainer in ("python","rust"):
            key=family+"-"+trainer
            trained=root/key/"weights.safetensors"
            phase=json.loads((root/(key+"-train.json")).read_text())
            if digest(trained)!=phase["weights_sha256"]:
                raise ValueError("Trained checkpoint changed")
            for condition in ("direct","worked","irrelevant","language"):
                input_file=(Path("runs/scoring-001/selected.safetensors") if condition=="language" else
                            Path("runs/prompt-002")/(condition+".safetensors"))
                expected=(json.loads(Path("docs/studies/scoring-001/report.json").read_text())["metadata"]["selected_sha256"]
                          if condition=="language" else meta["prompt_sha256"][condition])
                if digest(input_file)!=expected:
                    raise ValueError("Evaluation inputs changed")
                for engine in ("python","rust"):
                    label=f"{family}-{trainer}-{condition}-{engine}"
                    log=root/(label+".jsonl")
                    if log.exists() or (root/(label+".json")).exists():
                        raise FileExistsError("Preserve the original evaluation")
                    command=[sys.executable,"-m","gpt.measure"] if engine=="python" else [str(binary)]
                    command += ["--config",str(root/(family+"-config.json")),"--weights",str(trained),"--threads","1"]
                    if engine=="rust":
                        command.append("bench")
                    command += ["--input",str(input_file),"--batch","8"]
                    if condition!="language":
                        command += ["--greedy","--kv-cache","--cpu-clock","--generate","4"]
                    print("Evaluating",label,flush=True)
                    result=launch(command,log)
                    write(root/(label+".json"),{**result,"sha256":digest(log)})
    print("All practice evaluations complete",flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,default=Path("runs/practice-001"))
    p.add_argument("--mode",choices=("prepare","train","evaluate"),required=True)
    args=p.parse_args()
    if args.mode=="prepare":
        prepare(args.output,json.loads(CONFIG.read_text()))
    elif args.mode=="train":
        train(args.output)
    else:
        evaluate(args.output)


if __name__=="__main__":
    main()
