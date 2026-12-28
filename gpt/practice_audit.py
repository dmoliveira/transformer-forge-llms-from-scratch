"""Independently verify arithmetic-practice metrics and optional private inputs."""

import argparse
import hashlib
import json
import math
import re
import subprocess
from collections import defaultdict
from pathlib import Path
from statistics import mean


def lines(path):
    return [json.loads(s) for s in path.read_text().splitlines()]


def fingerprint(raw):
    return hashlib.sha256(raw).hexdigest()


def audit(site, raw=None, write_audit=False):
    report=json.loads((site/"report.json").read_text())
    meta,cfg=report["metadata"],report["metadata"]["settings"]
    train=defaultdict(list)
    outcomes=defaultdict(list)
    timings=defaultdict(list)
    for row in lines(site/"training.jsonl"):
        train[row["run"]].append(row)
    for row in lines(site/"outcomes.jsonl"):
        if set(row)!={"run","id","group","parsed","correct","equations","valid_steps","complete_proof","sha256"}:
            raise ValueError("Unexpected outcome fields")
        if not re.fullmatch(r"[0-9a-f]{64}",row["sha256"]):
            raise ValueError("Bad output hash")
        outcomes[row["run"]].append(row)
    for row in lines(site/"observations.jsonl"):
        if set(row)!={"run","index","ms","first_ms","cpu_ms"}:
            raise ValueError("Unexpected timing fields")
        timings[row["run"]].append(row)
    if len(train)!=4 or len(outcomes)!=24 or set(outcomes)!=set(timings):
        raise ValueError("Incomplete worker set")
    if fingerprint(Path("docs/studies/prompt-002/report.json").read_bytes()) != meta["prompt_baseline_report_sha256"]:
        raise ValueError("Prompt baseline report changed")
    if fingerprint(Path("docs/studies/scoring-001/report.json").read_bytes()) != meta["language_baseline_report_sha256"]:
        raise ValueError("Language baseline report changed")
    previous=defaultdict(list)
    for row in lines(Path("docs/studies/prompt-002/outcomes.jsonl")):
        previous[row["run"]].append(row)
    short=json.loads(Path("docs/studies/scoring-001/report.json").read_text())
    for name,item in report["training"].items():
        records=train[name]
        steps=[r for r in records if "train_loss" in r]
        validation=[r for r in records if "val_loss" in r]
        if [r["step"] for r in steps]!=list(range(1,801)) or [r["step"] for r in validation]!=[0,200,400,600,800]:
            raise ValueError("Training trace is incomplete")
        if item["steps"]!=800 or item["supervised_targets"]!=6400 or item["context_positions"]!=179200:
            raise ValueError("Training work counts changed")
        if item["first_train_loss"]!=steps[0]["train_loss"] or item["final_train_loss"]!=steps[-1]["train_loss"]:
            raise ValueError("Training loss changed")
        for p in (50,95,99):
            ordered=sorted(r["train_ms"] for r in steps)
            if item["update_latency"][f"p{p}"]!=ordered[math.ceil(len(ordered)*p/100)-1]:
                raise ValueError("Training percentile changed")
        if [r["val_loss"] for r in item["validation"]]!=[r["val_loss"] for r in validation]:
            raise ValueError("Validation trace changed")
    for key,item in report["generation"].items():
        family,trainer,condition,engine=key.split("-")
        current=outcomes[key]
        old=previous[f"{family}-73-{condition}-{engine}"]
        if [r["id"] for r in current]!=list(range(64)) or len(old)!=64:
            raise ValueError("Missing test question")
        for field in ("parsed","correct","valid_steps","complete_proof"):
            if item[field]!=sum(r[field] for r in current):
                raise ValueError("Answer totals changed")
            for group in ("carry","no_carry"):
                if item["groups"][group][field]!=sum(r[field] for r in current if r["group"]==group):
                    raise ValueError("Answer group changed")
        expected=dict(lost=sum(a["correct"] and not b["correct"] for a,b in zip(old,current,strict=True)),
                      gained=sum(not a["correct"] and b["correct"] for a,b in zip(old,current,strict=True)),
                      changed_outputs=sum(a["sha256"]!=b["sha256"] for a,b in zip(old,current,strict=True)))
        if item["changes"]!=expected or item["baseline_correct"]!=sum(r["correct"] for r in old):
            raise ValueError("Parent comparison changed")
        batch=timings[key]
        if [r["index"] for r in batch]!=list(range(0,64,8)):
            raise ValueError("Incomplete inference batches")
        for col, name in (("ms","latency"),("first_ms","first_token")):
            values=sorted(r[col] for r in batch)
            for p in (50,95,99):
                if item[name][f"p{p}"]!=values[math.ceil(len(values)*p/100)-1]:
                    raise ValueError("Inference percentile changed")
        if not math.isclose(item["cpu_ms"],sum(r["cpu_ms"] for r in batch),rel_tol=1e-10):
            raise ValueError("CPU time changed")
    for family in cfg["families"]:
        for trainer in ("python","rust"):
            for engine in ("python","rust"):
                for old in ("direct","irrelevant"):
                    a=outcomes[f"{family}-{trainer}-{old}-{engine}"]
                    b=outcomes[f"{family}-{trainer}-worked-{engine}"]
                    observed=report["prompt_changes"][f"{family}-{trainer}-{old}-to-worked-{engine}"]
                    expected=dict(lost=sum(x["correct"] and not y["correct"] for x,y in zip(a,b,strict=True)),
                                  gained=sum(not x["correct"] and y["correct"] for x,y in zip(a,b,strict=True)),
                                  changed_outputs=sum(x["sha256"]!=y["sha256"] for x,y in zip(a,b,strict=True)),
                                  extra_calls=0,extra_input_tokens=0,extra_output_tokens=0)
                    if observed!=expected:
                        raise ValueError("Prompt comparison changed")
            for condition in ("direct","worked","irrelevant"):
                a,b=(outcomes[f"{family}-{trainer}-{condition}-{e}"] for e in ("python","rust"))
                expected=dict(changed_outputs=sum(x["sha256"]!=y["sha256"] for x,y in zip(a,b,strict=True)),
                              lost=sum(x["correct"] and not y["correct"] for x,y in zip(a,b,strict=True)),
                              gained=sum(not x["correct"] and y["correct"] for x,y in zip(a,b,strict=True)))
                if report["parity"][f"{family}-{trainer}-{condition}"]!=expected:
                    raise ValueError("Runtime parity changed")
    for family in cfg["families"]:
        for condition in ("direct","worked","irrelevant"):
            for engine in ("python","rust"):
                a,b=(outcomes[f"{family}-{trainer}-{condition}-{engine}"] for trainer in ("python","rust"))
                expected=dict(changed_outputs=sum(x["sha256"]!=y["sha256"] for x,y in zip(a,b,strict=True)),
                              lost=sum(x["correct"] and not y["correct"] for x,y in zip(a,b,strict=True)),
                              gained=sum(not x["correct"] and y["correct"] for x,y in zip(a,b,strict=True)))
                if report["trainer_parity"][f"{family}-{condition}-{engine}"]!=expected:
                    raise ValueError("Training backend comparison changed")
    for key,item in report["language"].items():
        family,trainer,_,engine=key.split("-")
        base=short["profiles"][short["summary"][family+"-batch-python"]["profile"]]["sources"]
        if len(item["sources"])!=12 or item["tokens"]!=3072:
            raise ValueError("Language test counts changed")
        for r in item["sources"]:
            if r["baseline_loss"]!=base[r["source"]]["loss"] or not math.isclose(r["delta"],r["loss"]-r["baseline_loss"],rel_tol=1e-10,abs_tol=1e-10):
                raise ValueError("Language source delta changed")
        if not math.isclose(item["delta"],mean(r["delta"] for r in item["sources"]),rel_tol=1e-10):
            raise ValueError("Language aggregate changed")
    rev=meta["git_revision"]
    if not re.fullmatch(r"[0-9a-f]{40}",rev):
        raise ValueError("Invalid source revision")
    for name,sha in meta["sources"].items():
        if not re.fullmatch(r"(?:gpt|rust)/[-a-zA-Z0-9_./]+",name) or ".." in name:
            raise ValueError("Invalid source path")
        if fingerprint(subprocess.check_output(["git","show",f"{rev}:{name}"]))!=sha:
            raise ValueError("Recorded source changed")
    checks=dict(training_workers=len(train),training_updates=sum(sum("train_loss" in r for r in rows) for rows in train.values()),
                generation_workers=len(outcomes),generation_outcomes=sum(map(len,outcomes.values())),language_workers=len(report["language"]),
                language_sources_per_worker=12,runtime_sequence_changes=sum(r["changed_outputs"] for r in report["parity"].values()))
    if raw:
        from safetensors.torch import load_file

        from .practice_study import window
        from .prompt_study import judge
        from .tokenizer import load_tokenizer
        tok=load_tokenizer(Path("datasets"))
        split=json.loads((raw/"splits.json").read_text())
        if fingerprint((raw/"splits.json").read_bytes())!=meta["splits_sha256"] or fingerprint((raw/"plan.safetensors").read_bytes())!=meta["plan_sha256"]:
            raise ValueError("Private split or plan changed")
        groups=[{tuple(sorted(v[:2])) for v in split[k]} for k in ("train","validation","test")]
        if list(map(len,groups))!=[692,64,64] or any(groups[i]&groups[j] for i,j in ((0,1),(0,2),(1,2))):
            raise ValueError("Operand splits overlap")
        from collections import Counter
        frequencies=Counter(a+b for a,b,_ in split["train"])
        common=min(k for k,v in frequencies.items() if v==max(frequencies.values()))
        baseline=report["constant_baseline"]
        if baseline["constant_answer"]!=common or baseline["correct"]!=sum(a+b==common for a,b in split["test"]):
            raise ValueError("Training-only constant baseline changed")
        allowed={tuple(window(tok,a,b,cfg)) for a,b,_ in split["train"] for a,b in ((a,b),(b,a))}
        plan=load_file(raw/"plan.safetensors")
        if tuple(plan["train"].shape)!=(800,8,33) or tuple(plan["validation"].shape)!=(64,33):
            raise ValueError("Unexpected training plan shape")
        used=plan["train"].reshape(-1,33).tolist()
        if any(tuple(row) not in allowed for row in used):
            raise ValueError("Training includes a non-training pair")
        expected=[window(tok,a,b,cfg) for a,b,_ in split["validation"]]
        if plan["validation"].tolist()!=expected:
            raise ValueError("Validation windows differ")
        questions=json.loads(Path("runs/prompt-002/questions.json").read_text())
        for key,current in outcomes.items():
            logfile=raw/(key+".jsonl")
            details=json.loads((raw/(key+".json")).read_text())
            if fingerprint(logfile.read_bytes())!=details["sha256"]:
                raise ValueError("Private output changed")
            i=0
            for batch in lines(logfile):
                for ids in batch["tokens"]:
                    judge_result=judge(tok.decode(ids),questions[i])
                    if any(current[i][k]!=v for k,v in judge_result.items()):
                        raise ValueError("Decoded result changed")
                    if current[i]["sha256"]!=fingerprint(json.dumps(ids,separators=(",", ":")).encode()):
                        raise ValueError("Generated sequence hash changed")
                    i+=1
            if i!=64:
                raise ValueError("Incomplete private outputs")
        for key,item in report["language"].items():
            for row,source in zip(lines(raw/(key+".jsonl")),item["sources"],strict=True):
                if row["loss"]!=source["loss"] or row["tokens"]!=source["tokens"]:
                    raise ValueError("Private language score changed")
        headers=[(raw/(name+"-train.log")).read_text().splitlines()[0] for name in report["training"]]
        if any("tokens/update=256" not in line for line in headers):
            raise ValueError("Original console progress differs from the recorded issue")
        checks.update(raw_verified=True,train_pairs=len(groups[0]),validation_pairs=len(groups[1]),
                      test_pairs=len(groups[2]),disjoint_pairs=True,train_windows_checked=len(used),
                      original_console_tokens_per_update=256,actual_supervised_targets_per_update=8)
    if write_audit:
        (site/"audit.json").write_text(json.dumps(checks,indent=2)+"\n")
    print(json.dumps(checks,indent=2))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--site",type=Path,default=Path("docs/studies/practice-001"))
    parser.add_argument("--raw",type=Path)
    parser.add_argument("--write-audit",action="store_true")
    args=parser.parse_args()
    audit(args.site,args.raw,args.write_audit)
