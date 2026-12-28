"""Run a matched, validation-gated staged curriculum pilot."""
import argparse
import json
import os
import random
import shutil
import subprocess
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file, save_file

from .benchmark import digest, launch, write
from .practice_study import splits, window
from .prompt_study import render
from .rehearsal_study import POOL_DIR, SCORING, source_map, SOURCE_FILES
from .tokenizer import load_tokenizer

PRIOR = Path("runs/rehearsal-001")
CONFIG = Path("configs/curriculum-001.json")
SOURCES = (*SOURCE_FILES, "gpt/curriculum_study.py", "gpt/curriculum_validation.py", "configs/curriculum-001.json")


def fresh_questions(seed, tokenizer, old, prompt_tokens):
    excluded = {tuple(sorted((q["a"], q["b"]))) for q in old}
    pools = {"no_carry": [], "carry": []}
    for a in range(10, 20):
        for b in range(70, 80):
            group = "carry" if a % 10 + b % 10 >= 10 else "no_carry"
            if tuple(sorted((a, b))) not in excluded and len(tokenizer.encode(str(a + b)).ids) == 1 and all(
                len(tokenizer.encode(render("direct", x, y)).ids) <= prompt_tokens for x, y in ((a, b), (b, a))
            ):
                pools[group].append((a, b))
    rng = random.Random(seed)
    rows = []
    for group, pool in pools.items():
        for a, b in rng.sample(pool, 32):
            if rng.randrange(2):
                a, b = b, a
            rows.append(dict(id=0, group=group, a=a, b=b, expected=a+b, split="new_shift"))
    rng.shuffle(rows)
    for index, row in enumerate(rows, 128):
        row["id"] = index
    return rows


def stage_difficulty(arm, stage, switched):
    if arm == "shuffled":
        return "balanced"
    if arm == "fixed":
        return "easy" if stage < 2 else "balanced"
    if arm == "adaptive":
        return "balanced" if switched else "easy"
    raise ValueError("Unknown schedule")


def gate(losses, threshold):
    passed = [loss <= threshold for loss in losses]
    if len(passed) != 2 or passed[0] != passed[1]:
        raise ValueError("Paired validation decisions disagree; preserve both workers")
    return passed[0]


def prepare(root, cfg):
    if root.exists() or root.is_symlink() or not root.resolve().is_relative_to(Path("runs").resolve()):
        raise ValueError("Choose a fresh local run folder")
    old = json.loads((PRIOR / "metadata.json").read_text())
    questions_path = PRIOR / "questions.json"
    if digest(questions_path) != old["question_sha256"] or digest(PRIOR / "direct.safetensors") != old["input_sha256"]:
        raise ValueError("Previous question bank changed")
    questions = json.loads(questions_path.read_text())
    old_questions = json.loads(Path("runs/prompt-002/questions.json").read_text())
    prior_cfg = json.loads(Path("configs/practice-001.json").read_text())
    train, valid = splits(prior_cfg, old_questions)
    strata = {group: [(a,b) for a,b,g in train if g == group] for group in ("no_carry", "carry")}
    tok = load_tokenizer(Path("datasets"))
    fresh = fresh_questions(cfg["new_question_seed"], tok, questions, cfg["prompt_tokens"])
    forbidden = {tuple(sorted((a,b))) for a,b,_ in train + valid} | {tuple(sorted((q["a"],q["b"]))) for q in questions}
    if any(tuple(sorted((q["a"],q["b"]))) in forbidden for q in fresh):
        raise ValueError("New question bank overlaps existing pairs")
    pad = tok.encode(".").ids[0]
    new_ids = []
    for q in fresh:
        row = tok.encode(render("direct", q["a"], q["b"])).ids
        new_ids.append([pad] * (cfg["prompt_tokens"] - len(row)) + row)
    ids = torch.cat((load_file(PRIOR / "direct.safetensors")["ids"], torch.tensor(new_ids, dtype=torch.int64)))
    validation = torch.tensor([window(tok,a,b,prior_cfg) for a,b,_ in valid], dtype=torch.int64)
    manifest = json.loads((POOL_DIR / "manifest.json").read_text())
    names, by_source = source_map(manifest)
    if digest(POOL_DIR / "train.bin") != old["pool_sha256"] or digest(SCORING) != old["language_test_sha256"]:
        raise ValueError("Language pool or test changed")
    root.mkdir(mode=0o700, parents=True)
    write(root / "questions.json", questions + fresh)
    save_file({"ids": ids}, root / "direct.safetensors")
    plans = {}
    for seed in cfg["plan_seeds"]:
        previous = PRIOR / f"plan-{seed}-mixed.safetensors"
        if digest(previous) != old["plans"][str(seed)]["arms"]["mixed"]["sha256"]:
            raise ValueError("Previous screened language plan changed")
        previous_data = load_file(previous)
        if not torch.equal(previous_data["validation"], validation):
            raise ValueError("Arithmetic validation changed")
        language = previous_data["train"][:, 1::2, :]
        starts = np.load(PRIOR / f"starts-{seed}.npy").reshape(800, 8)[:, :4]
        if digest(PRIOR / f"starts-{seed}.npy") != old["plans"][str(seed)]["starts_sha256"]:
            raise ValueError("Language positions changed")
        plans[str(seed)] = {}
        rng = random.Random(31000 + seed)
        for phase in range(cfg["stages"]):
            easy_rows, balanced_rows = [], []
            for step in range(cfg["stage_steps"]):
                def draw(group):
                    a,b = rng.choice(strata[group])
                    if rng.randrange(2): a,b = b,a
                    return window(tok,a,b,prior_cfg)
                easy = [draw("no_carry") for _ in range(4)]
                hard = [draw("carry") for _ in range(2)]
                balanced = [easy[0], easy[1], *hard]
                rng.shuffle(balanced)
                lang = language[phase * cfg["stage_steps"] + step]
                easy_rows.append(torch.stack([torch.tensor(easy[i]) if j == 0 else lang[i] for i in range(4) for j in range(2)]))
                balanced_rows.append(torch.stack([torch.tensor(balanced[i]) if j == 0 else lang[i] for i in range(4) for j in range(2)]))
            position = starts[phase*cfg["stage_steps"]:(phase+1)*cfg["stage_steps"]].reshape(-1)
            counts = dict(zip(names, np.bincount(by_source[position], minlength=len(names)).tolist(), strict=True))
            for difficulty, rows in (("easy", easy_rows), ("balanced", balanced_rows)):
                file = root / f"plan-{seed}-{phase+1}-{difficulty}.safetensors"
                save_file({"train": torch.stack(rows), "validation": validation}, file)
                plans[str(seed)][f"{phase+1}-{difficulty}"] = dict(sha256=digest(file),
                    easy_targets=800 if difficulty == "easy" else 400,
                    hard_targets=0 if difficulty == "easy" else 400, language_targets=800, language_by_source=counts)
    for family in cfg["families"]:
        shutil.copyfile(PRIOR / f"{family}-config.json", root / f"{family}-config.json")
        parent = Path("runs") / old["models"][family]["parent"] / "weights.safetensors"
        if digest(parent) != old["models"][family]["parent_sha256"] or digest(root / f"{family}-config.json") != old["models"][family]["config_sha256"]:
            raise ValueError("Parent or config changed")
    for p in root.glob("*.safetensors"): os.chmod(p, 0o600)
    os.chmod(root / "questions.json", 0o600)
    meta = dict(settings=cfg, models=old["models"], plans=plans, source_names=list(names),
                questions={"repeated":64,"fresh":64,"new_shift":64}, train_pairs=len(train), validation_pairs=len(valid),
                question_sha256=digest(root / "questions.json"), input_sha256=digest(root / "direct.safetensors"),
                language_test_sha256=old["language_test_sha256"], pool_sha256=old["pool_sha256"],
                validation_pool_sha256=old["validation_pool_sha256"], rust_binary=digest(Path("rust/target/debug/transformer-forge")),
                processor=old["processor"], system=old["system"], machine=old["machine"], torch=old["torch"], python=old["python"],
                rust=old["rust"], sources={p:digest(Path(p)) for p in SOURCES},
                git_revision=subprocess.check_output(["git","rev-parse","HEAD"], text=True).strip())
    write(root / "metadata.json", meta)
    print("Prepared 16 screened shared plans and 3 balanced question banks", flush=True)


def check_sources(meta):
    if digest(Path("rust/target/debug/transformer-forge")) != meta["rust_binary"] or any(digest(Path(p)) != h for p,h in meta["sources"].items()):
        raise ValueError("Binary or source changed after preparation")


def train(root):
    meta = json.loads((root / "metadata.json").read_text()); cfg = meta["settings"]
    check_sources(meta)
    for seed in cfg["plan_seeds"]:
        for family in cfg["families"]:
            for arm in cfg["arms"]:
                switched = False; gates = []; schedules = []
                for phase in range(cfg["stages"]):
                    difficulty = stage_difficulty(arm, phase, switched)
                    schedules.append(difficulty)
                    plan = root / f"plan-{seed}-{phase+1}-{difficulty}.safetensors"
                    if digest(plan) != meta["plans"][str(seed)][f"{phase+1}-{difficulty}"]["sha256"]:
                        raise ValueError("Training plan changed")
                    engines = ["python", "rust"]
                    if (seed + phase + cfg["families"].index(family) + cfg["arms"].index(arm)) % 2: engines.reverse()
                    losses = {}
                    for engine in engines:
                        key = f"{family}-{seed}-{arm}-{engine}"
                        base = root / key; out = base / f"stage-{phase+1}"; resultfile = base / f"stage-{phase+1}.json"
                        logfile = base / f"stage-{phase+1}.log"
                        if resultfile.exists():
                            result = json.loads(resultfile.read_text())
                            if digest(out / "weights.safetensors") != result["weights_sha256"] or digest(out / "metrics.jsonl") != result["metrics_sha256"]:
                                raise ValueError("Completed stage changed")
                        else:
                            if out.exists() or logfile.exists(): raise FileExistsError("Preserve the partial stage: " + key)
                            base.mkdir(mode=0o700, parents=True, exist_ok=True)
                            parent = (Path("runs") / meta["models"][family]["parent"] / "weights.safetensors") if phase == 0 else base / f"stage-{phase}" / "weights.safetensors"
                            expected = meta["models"][family]["parent_sha256"] if phase == 0 else json.loads((base / f"stage-{phase}.json").read_text())["weights_sha256"]
                            if digest(parent) != expected: raise ValueError("Stage parent changed")
                            command = [sys.executable,"-m","gpt.train"] if engine == "python" else ["rust/target/debug/transformer-forge"]
                            command += ["--config",str(root/f"{family}-config.json"),"--weights",str(parent),"--device",cfg["device"],"--threads",str(cfg["threads"]),"--seed",str(seed)]
                            if engine == "rust": command.append("train")
                            command += ["--batch-plan",str(plan),"--step-seed",str(seed),"--steps",str(cfg["stage_steps"]),"--micro-batch",str(cfg["batch"]),"--metrics","--eval-every",str(cfg["stage_steps"]),"--eval-windows","64","--target-position",str(cfg["target_position"]),"--output",str(out)]
                            print("Training",key,"stage",phase+1,difficulty,flush=True)
                            result = launch(command,logfile)
                            result.update(weights_sha256=digest(out / "weights.safetensors"), metrics_sha256=digest(out / "metrics.jsonl"), difficulty=difficulty, plan_sha256=digest(plan))
                            write(resultfile,result)
                        rows = [json.loads(x) for x in (out / "metrics.jsonl").read_text().splitlines()]
                        values = [x for x in rows if "val_loss" in x]
                        if [x["step"] for x in values] != [0,cfg["stage_steps"]] or result["difficulty"] != difficulty:
                            raise ValueError("Unexpected stage metrics or schedule")
                        losses[engine] = values[-1]["val_loss"]
                    if arm == "adaptive" and not switched:
                        passed = gate([losses["python"], losses["rust"]], cfg["validation_threshold"])
                        gates.append(dict(stage=phase+1, losses=losses, passed=passed, advances=passed and phase+1 < cfg["stages"]))
                        switched = passed
                for engine in ("python","rust"):
                    key = f"{family}-{seed}-{arm}-{engine}"; base = root / key
                    target = base / "weights.safetensors"; final = base / f"stage-{cfg['stages']}" / "weights.safetensors"
                    if not target.exists(): os.link(final,target)
                    if digest(target) != digest(final): raise ValueError("Final checkpoint mismatch")
                    phase_info = [json.loads((base / f"stage-{i+1}.json").read_text()) for i in range(cfg["stages"])]
                    write(root / (key + "-train.json"), dict(weights_sha256=digest(target),wall_s=sum(p["wall_s"] for p in phase_info),
                        peak_rss_mib=max(p["peak_rss_mib"] for p in phase_info), phases=phase_info, schedule=schedules, gates=gates))
                print("Completed",family,seed,arm,"schedule",schedules,"gates",gates,flush=True)


def evaluate(root):
    meta = json.loads((root / "metadata.json").read_text()); cfg=meta["settings"]; check_sources(meta)
    if digest(root / "direct.safetensors") != meta["input_sha256"] or digest(SCORING) != meta["language_test_sha256"]:
        raise ValueError("Evaluation input changed")
    workers=[]
    for family in cfg["families"]:
        parent=Path("runs") / meta["models"][family]["parent"] / "weights.safetensors"
        if digest(parent) != meta["models"][family]["parent_sha256"]: raise ValueError("Parent changed")
        for engine in ("python","rust"): workers.append((f"{family}-parent-direct-{engine}",family,parent,"direct",engine))
        for seed in cfg["plan_seeds"]:
            for trainer in ("python","rust"):
                key=f"{family}-{seed}-mixed-{trainer}"; weight=PRIOR/key/"weights.safetensors"
                if digest(weight) != json.loads((PRIOR/(key+"-train.json")).read_text())["weights_sha256"]: raise ValueError("Previous checkpoint changed")
                for engine in ("python","rust"): workers.append((f"{key}-direct-{engine}",family,weight,"direct",engine))
            for arm in cfg["arms"]:
                for trainer in ("python","rust"):
                    key=f"{family}-{seed}-{arm}-{trainer}"; weight=root/key/"weights.safetensors"
                    if digest(weight) != json.loads((root/(key+"-train.json")).read_text())["weights_sha256"]: raise ValueError("Checkpoint changed")
                    for condition in ("direct","language"):
                        for engine in ("python","rust"): workers.append((f"{key}-{condition}-{engine}",family,weight,condition,engine))
    for key,family,weight,condition,engine in workers:
        phase,log=root/(key+".json"),root/(key+".jsonl")
        if phase.exists():
            if digest(log) != json.loads(phase.read_text())["sha256"]: raise ValueError("Evaluation log changed")
            continue
        if log.exists(): raise FileExistsError("Preserve partial evaluation: "+key)
        command=[sys.executable,"-m","gpt.measure"] if engine=="python" else ["rust/target/debug/transformer-forge"]
        command += ["--config",str(root/f"{family}-config.json"),"--weights",str(weight),"--threads","1"]
        if engine=="rust": command.append("bench")
        command += ["--input",str(root/"direct.safetensors" if condition=="direct" else SCORING),"--batch","8"]
        if condition=="direct": command += ["--greedy","--kv-cache","--cpu-clock","--generate",str(cfg["generated_tokens"])]
        print("Evaluating",key,flush=True)
        result=launch(command,log); write(phase,{**result,"sha256":digest(log)})
    print("Completed",len(workers),"evaluation workers",flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument("--output",type=Path,default=Path("runs/curriculum-001")); p.add_argument("--mode",choices=("prepare","train","evaluate"),required=True); a=p.parse_args()
    if a.mode=="prepare": prepare(a.output,json.loads(CONFIG.read_text()))
    elif a.mode=="train": train(a.output)
    else: evaluate(a.output)

if __name__=="__main__": main()
