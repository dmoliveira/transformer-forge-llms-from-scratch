"""Verify public curriculum metrics, parity, decisions and pinned source digests."""
import argparse
import hashlib
import json
import math
import re
import subprocess
from collections import defaultdict
from pathlib import Path
from statistics import mean

BANKS={"repeated":(0,64),"fresh":(64,128),"new_shift":(128,192)}


def readlines(path): return [json.loads(x) for x in path.read_text().splitlines()]
def sha(path): return hashlib.sha256(path.read_bytes()).hexdigest()
def near(a,b): return math.isclose(a,b,rel_tol=1e-10,abs_tol=1e-10)


def audit(site,raw=None):
    data=json.loads((site/"report.json").read_text()); meta=data["metadata"]; cfg=meta["settings"]
    if len(data["training"])!=24 or len(data["generation"])!=68 or len(data["language"])!=48 or len(data["validation"])!=20: raise ValueError("Worker count differs")
    if cfg["stage_steps"]!=200 or cfg["stages"]!=4 or cfg["batch"]!=8: raise ValueError("Budget changed")
    for path,expected in meta["sources"].items():
        content=subprocess.check_output(["git","show",f"{meta['git_revision']}:{path}"])
        if hashlib.sha256(content).hexdigest()!=expected: raise ValueError("Pinned source differs: "+path)
    rows=defaultdict(list)
    for row in readlines(site/"training.jsonl"): rows[row["run"]].append(row)
    for key,run in data["training"].items():
        steps=[r for r in rows[key] if "train_loss" in r]; val=[r for r in rows[key] if "val_loss" in r]
        if [r["step"] for r in steps]!=list(range(1,801)) or [r["step"] for r in val]!=[0,200,400,600,800]: raise ValueError("Training trace incomplete: "+key)
        if run["steps"]!=800 or run["validation"]!=[{k:v for k,v in row.items() if k!="run"} for row in val] or run["easy_targets"]+run["hard_targets"]!=3200 or run["language_targets"]!=3200 or sum(run["language_by_source"].values())!=3200: raise ValueError("Training totals changed")
        family,seed,arm,engine=key.split("-"); switched=False; gates=iter(run["gates"])
        for index,kind in enumerate(run["schedule"]):
            expected="balanced" if arm=="shuffled" or (arm=="fixed" and index>=2) or (arm=="adaptive" and switched) else "easy"
            if kind!=expected: raise ValueError("Schedule violates rule")
            plan=meta["plans"][seed][f"{index+1}-{kind}"]
            if run["phases"][index]["plan_sha256"]!=plan["sha256"]: raise ValueError("Wrong stage plan")
            if arm=="adaptive" and not switched:
                item=next(gates); passed=[item["losses"][e]<=cfg["validation_threshold"] for e in ("python","rust")]
                if passed[0]!=passed[1] or item["stage"]!=index+1 or item["passed"]!=passed[0] or item["advances"]!=(passed[0] and index<3): raise ValueError("Incorrect validation gate")
                if not near(item["losses"][engine],val[index+1]["val_loss"]): raise ValueError("Gate loss differs from trace")
                switched=passed[0]
        if next(gates,None) is not None: raise ValueError("Unexpected gate")
    outcomes=defaultdict(list)
    for row in readlines(site/"outcomes.jsonl"):
        if set(row)!={"run","parsed","correct","equations","valid_steps","complete_proof","id","split","group","sha256"} or not re.fullmatch(r"[0-9a-f]{64}",row["sha256"]): raise ValueError("Unexpected outcome fields")
        outcomes[row["run"]].append(row)
    if set(outcomes)!=set(data["generation"]): raise ValueError("Generation coverage differs")
    for key,values in outcomes.items():
        if [v["id"] for v in values]!=list(range(192)): raise ValueError("Missing question outcome")
        for bank,(lo,hi) in BANKS.items():
            subset=values[lo:hi]; score=data["generation"][key]["splits"][bank]
            if any(r["split"]!=bank for r in subset) or score["n"]!=64: raise ValueError("Bank differs")
            for field in ("parsed","correct","valid_steps","complete_proof"):
                if score[field]!=sum(r[field] for r in subset): raise ValueError("Outcome total differs")
                for group in ("carry","no_carry"):
                    group_rows=[r for r in subset if r["group"]==group]
                    if len(group_rows)!=32 or score["groups"][group][field]!=sum(r[field] for r in group_rows): raise ValueError("Group differs")
    for key,item in data["language"].items():
        if len(item["sources"])!=12 or item["tokens"]!=3072 or not near(item["loss"],mean(r["loss"] for r in item["sources"])): raise ValueError("Language summary differs")
    for family in cfg["families"]:
        selected=data["selection"]["selected"][family]; choices={}
        for seed in cfg["plan_seeds"]:
            choices[str(seed)]=mean(data["validation"][f"{family}-{seed}-adaptive-{trainer}-validation-{engine}"]["loss"] for trainer in ("python","rust") for engine in ("python","rust"))
            if not near(choices[str(seed)],selected["candidate_loss"][str(seed)]): raise ValueError("Selection score differs")
        if selected["seed"]!=min(cfg["plan_seeds"],key=lambda s:(choices[str(s)],s)): raise ValueError("Selection differs")
    efficiency=json.loads((site/"efficiency.json").read_text())["results"]
    if set(efficiency)!=set(data["comparisons"]): raise ValueError("Efficiency comparison coverage differs")
    for key,entry in efficiency.items():
        if entry["lost"]!=data["comparisons"][key]["lost"] or entry["gained"]!=data["comparisons"][key]["gained"]: raise ValueError("Efficiency outcomes differ")
    if raw:
        if sha(raw/"questions.json")!=meta["question_sha256"] or sha(raw/"direct.safetensors")!=meta["input_sha256"]: raise ValueError("Raw inputs differ")
        for key,run in data["training"].items():
            if sha(raw/key/"weights.safetensors")!=run["weights_sha256"]: raise ValueError("Weights differ")
            for index,phase in enumerate(run["phases"]):
                if sha(raw/key/f"stage-{index+1}"/"metrics.jsonl")!=phase["metrics_sha256"]: raise ValueError("Stage trace differs")
        for collection in ("generation","language"):
            for key,item in data[collection].items():
                if sha(raw/(key+".jsonl"))!=item["sha256"]: raise ValueError("Raw scoring differs")
    parity=[v["changed_outputs"] for k,v in data["comparisons"].items() if "-to-rust-" in k]
    print("Verified 24 training runs, 68 generation workers, 48 language workers, 20 validation workers,",len(efficiency),"matched comparisons; parity output changes:",sum(parity))

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--site",type=Path,required=True);p.add_argument("--raw",type=Path);a=p.parse_args();audit(a.site,a.raw)
