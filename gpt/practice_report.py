"""Summarize disjoint arithmetic practice without publishing questions or completions."""

import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path
from statistics import mean

from .benchmark import digest, write
from .prompt_study import judge
from .report import timing
from .tokenizer import load_tokenizer


def lines(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def study(root, destination):
    if destination.exists() or destination.is_symlink():
        raise FileExistsError("Choose a fresh report directory")
    meta=json.loads((root/"metadata.json").read_text())
    cfg=meta["settings"]
    parent=Path("runs/prompt-002")
    questions=json.loads((parent/"questions.json").read_text())
    if digest(parent/"questions.json")!=meta["test_questions_sha256"]:
        raise ValueError("Test questions changed")
    baseline=json.loads(Path("docs/studies/prompt-002/report.json").read_text())
    old={}
    for row in lines(Path("docs/studies/prompt-002/outcomes.jsonl")):
        old.setdefault(row["run"],[]).append(row)
    scoring=json.loads(Path("docs/studies/scoring-001/report.json").read_text())
    selected=scoring["metadata"]["selected"]
    if any(len(v)!=8 for v in selected.values()):
        raise ValueError("Expected eight test windows per source")
    sources=list(selected)
    tok=load_tokenizer(Path("datasets"))
    destination.mkdir(parents=True)
    training, generation, language, outcome, observations, training_rows = {}, {}, {}, {}, [], []
    for family in cfg["families"]:
        for trainer in ("python","rust"):
            name=f"{family}-{trainer}"
            details=json.loads((root/(name+"-train.json")).read_text())
            trainpath=root/name/"metrics.jsonl"
            if digest(trainpath)!=details["metrics_sha256"] or digest(root/name/"weights.safetensors")!=details["weights_sha256"]:
                raise ValueError("Training output changed")
            records=lines(trainpath)
            steps=[r for r in records if "train_loss" in r]
            validation=[r for r in records if "val_loss" in r]
            if len(steps)!=cfg["steps"] or [r["step"] for r in steps]!=list(range(1,cfg["steps"]+1)):
                raise ValueError("Incomplete training trace")
            if [r["step"] for r in validation]!=list(range(0,cfg["steps"]+1,cfg["eval_every"])):
                raise ValueError("Incomplete validation trace")
            for row in records:
                allowed={"step","lr","train_loss","train_ms"} if "train_loss" in row else {"step","val_loss","validation_ms"}
                if set(row)!=allowed:
                    raise ValueError("Unexpected training record")
                training_rows.append(dict(run=name,**row))
            clocks=timing([r["train_ms"] for r in steps])
            training[name]=dict(steps=len(steps),supervised_targets=meta["supervised_targets"],
                context_positions=meta["context_positions"],first_train_loss=steps[0]["train_loss"],
                final_train_loss=steps[-1]["train_loss"],validation=validation,update_latency=clocks,
                supervised_targets_per_s=1000*meta["supervised_targets"]/clocks["total_ms"],**details)
            for condition in ("direct","worked","irrelevant","language"):
                for engine in ("python","rust"):
                    key=f"{family}-{trainer}-{condition}-{engine}"
                    log=root/(key+".jsonl")
                    phase=json.loads((root/(key+".json")).read_text())
                    if digest(log)!=phase["sha256"]:
                        raise ValueError("Evaluation log changed")
                    data=lines(log)
                    if condition=="language":
                        if len(data)!=len(sources):
                            raise ValueError("Incomplete language test")
                        scores=[]
                        profile=scoring["summary"][family+"-batch-python"]["profile"]
                        baseline_sources=scoring["profiles"][profile]["sources"]
                        for i,row in enumerate(data):
                            if set(row)!={"loss","tokens","top1","top5","ms"} or row["tokens"]!=256:
                                raise ValueError("Unexpected language observation")
                            src=sources[i]
                            scores.append(dict(source=src,loss=row["loss"],baseline_loss=baseline_sources[src]["loss"],
                                               delta=row["loss"]-baseline_sources[src]["loss"],
                                               top1=row["top1"],top5=row["top5"],tokens=row["tokens"],ms=row["ms"]))
                        language[key]=dict(sources=scores,loss=mean(r["loss"] for r in scores),
                            baseline_loss=mean(r["baseline_loss"] for r in scores),
                            delta=mean(r["delta"] for r in scores),tokens=sum(r["tokens"] for r in scores),
                            latency=timing([r["ms"] for r in scores]),**phase)
                    else:
                        if len(data)!=8:
                            raise ValueError("Incomplete generation test")
                        values=[]
                        for i,row in enumerate(data):
                            if set(row)!={"index","tokens","ms","first_ms","cpu_ms"} or row["index"]!=8*i or len(row["tokens"])!=8:
                                raise ValueError("Unexpected generated batch")
                            observations.append(dict(run=key,index=row["index"],ms=row["ms"],first_ms=row["first_ms"],cpu_ms=row["cpu_ms"]))
                            for ids in row["tokens"]:
                                if len(ids)!=4 or any(type(v) is not int or not 0<=v<40478 for v in ids):
                                    raise ValueError("Bad output sequence")
                                question=questions[len(values)]
                                result=judge(tok.decode(ids),question)
                                result.update(id=question["id"],group=question["group"],
                                    sha256=hashlib.sha256(json.dumps(ids,separators=(",", ":")).encode()).hexdigest())
                                values.append(result)
                        outcome[key]=values
                        before=old[f"{family}-73-{condition}-{engine}"]
                        if [r["id"] for r in values]!=[r["id"] for r in before]:
                            raise ValueError("Parent questions changed")
                        changes=dict(lost=sum(a["correct"] and not b["correct"] for a,b in zip(before,values,strict=True)),
                            gained=sum(not a["correct"] and b["correct"] for a,b in zip(before,values,strict=True)),
                            changed_outputs=sum(a["sha256"]!=b["sha256"] for a,b in zip(before,values,strict=True)))
                        generation[key]=dict(n=64,parsed=sum(r["parsed"] for r in values),correct=sum(r["correct"] for r in values),
                            valid_steps=sum(r["valid_steps"] for r in values),complete_proof=sum(r["complete_proof"] for r in values),
                            groups={g:{k:sum(r[k] for r in values if r["group"]==g) for k in ("parsed","correct","valid_steps","complete_proof")}
                                    for g in ("carry","no_carry")},
                            baseline_correct=baseline["runs"][f"{family}-73-{condition}-{engine}"]["correct"],
                            changes=changes,latency=timing([r["ms"] for r in data]),first_token=timing([r["first_ms"] for r in data]),
                            cpu_ms=sum(r["cpu_ms"] for r in data),calls=64,input_tokens=64*28,output_tokens=64*4,
                            output_tokens_per_s=64000*4/sum(r["ms"] for r in data),**phase)
    parity={}
    for family in cfg["families"]:
        for trainer in ("python","rust"):
            for condition in ("direct","worked","irrelevant"):
                a,b=(outcome[f"{family}-{trainer}-{condition}-{engine}"] for engine in ("python","rust"))
                parity[f"{family}-{trainer}-{condition}"]=dict(
                    changed_outputs=sum(x["sha256"]!=y["sha256"] for x,y in zip(a,b,strict=True)),
                    lost=sum(x["correct"] and not y["correct"] for x,y in zip(a,b,strict=True)),
                    gained=sum(not x["correct"] and y["correct"] for x,y in zip(a,b,strict=True)))
    prompt_changes, trainer_parity = {}, {}
    for family in cfg["families"]:
        for trainer in ("python", "rust"):
            for engine in ("python", "rust"):
                for prior in ("direct", "irrelevant"):
                    a = outcome[f"{family}-{trainer}-{prior}-{engine}"]
                    b = outcome[f"{family}-{trainer}-worked-{engine}"]
                    prompt_changes[f"{family}-{trainer}-{prior}-to-worked-{engine}"] = dict(
                        lost=sum(x["correct"] and not y["correct"] for x,y in zip(a,b,strict=True)),
                        gained=sum(not x["correct"] and y["correct"] for x,y in zip(a,b,strict=True)),
                        changed_outputs=sum(x["sha256"] != y["sha256"] for x,y in zip(a,b,strict=True)),
                        extra_calls=0, extra_input_tokens=0, extra_output_tokens=0)
        for condition in ("direct", "worked", "irrelevant"):
            for engine in ("python", "rust"):
                a = outcome[f"{family}-python-{condition}-{engine}"]
                b = outcome[f"{family}-rust-{condition}-{engine}"]
                trainer_parity[f"{family}-{condition}-{engine}"] = dict(
                    lost=sum(x["correct"] and not y["correct"] for x,y in zip(a,b,strict=True)),
                    gained=sum(not x["correct"] and y["correct"] for x,y in zip(a,b,strict=True)),
                    changed_outputs=sum(x["sha256"] != y["sha256"] for x,y in zip(a,b,strict=True)))
    split=json.loads((root/"splits.json").read_text())
    if digest(root/"splits.json") != meta["splits_sha256"]:
        raise ValueError("Practice split changed")
    counts=Counter(a+b for a,b,_ in split["train"])
    common=min(k for k,v in counts.items() if v==max(counts.values()))
    constant=dict(selection="Most frequent sum in the unique training-pair pool, with the smaller sum breaking ties",
                  added="Post-hoc diagnostic",constant_answer=common,training_pairs=len(split["train"]),
                  test_pairs=len(questions),correct=sum(r["expected"]==common for r in questions),
                  groups={g:sum(r["expected"]==common for r in questions if r["group"]==g) for g in ("carry","no_carry")},
                  model_calls=0,input_tokens=0,output_tokens=0)
    meta["prompt_baseline_report_sha256"] = digest(Path("docs/studies/prompt-002/report.json"))
    meta["language_baseline_report_sha256"] = digest(Path("docs/studies/scoring-001/report.json"))
    meta["optimization"] = dict(optimizer="Adam",betas=[0.9,0.999],epsilon=1e-8,gradient_clip_norm=1.0,
                                schedule="Linear warmup, then cosine decay",objective="Full-vocabulary cross entropy on one answer token",
                                selection="Final fixed-budget checkpoint",training_process_cpu_s=None)
    record=dict(metadata=meta,training=training,generation=generation,language=language,parity=parity,
                prompt_changes=prompt_changes,trainer_parity=trainer_parity,constant_baseline=constant,
                total_training_worker_s=sum(r["wall_s"] for r in training.values()),
                total_evaluation_worker_s=sum(r["wall_s"] for r in generation.values())+sum(r["wall_s"] for r in language.values()))
    write(destination/"report.json",record)
    for filename,records in (("training.jsonl",training_rows),("observations.jsonl",observations),
        ("outcomes.jsonl",[dict(run=key,**row) for key,values in outcome.items() for row in values])):
        (destination/filename).write_text("".join(json.dumps(r,separators=(",", ":"),allow_nan=False)+"\n" for r in records))
    with (destination/"runs.csv").open("w",newline="") as stream:
        fields=["family","trainer","runtime","condition","n","parsed","correct","gained","lost","batch_p50_ms","batch_p95_ms","batch_p99_ms","output_tokens_per_s","cpu_s","worker_s","peak_rss_mib"]
        writer=csv.DictWriter(stream,fieldnames=fields,lineterminator="\n")
        writer.writeheader()
        for key,r in generation.items():
            family,trainer,condition,engine=key.split("-")
            writer.writerow(dict(family=family,trainer=trainer,runtime=engine,condition=condition,n=r["n"],parsed=r["parsed"],correct=r["correct"],
                gained=r["changes"]["gained"],lost=r["changes"]["lost"],batch_p50_ms=r["latency"]["p50"],batch_p95_ms=r["latency"]["p95"],
                batch_p99_ms=r["latency"]["p99"],output_tokens_per_s=r["output_tokens_per_s"],cpu_s=r["cpu_ms"]/1000,worker_s=r["wall_s"],peak_rss_mib=r["peak_rss_mib"]))
    with (destination/"datasets.csv").open("w",newline="") as stream:
        fields=["family","trainer","runtime","source","loss","baseline_loss","delta","tokens","top1","top5","ms"]
        writer=csv.DictWriter(stream,fieldnames=fields,lineterminator="\n")
        writer.writeheader()
        for key,r in language.items():
            family,trainer,_,engine=key.split("-")
            for item in r["sources"]:
                writer.writerow(dict(family=family,trainer=trainer,runtime=engine,**item))
    for family in cfg["families"]:
        for trainer in ("python","rust"):
            r=generation[f"{family}-{trainer}-direct-{trainer}"]
            lang=language[f"{family}-{trainer}-language-{trainer}"]
            print(family,trainer,"direct",r["correct"],"/ 64, parsed",r["parsed"],"language delta",round(lang["delta"],5),flush=True)
    print("Practice report ready",len(generation),"generation workers,",len(language),"language workers",flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input",type=Path,default=Path("runs/practice-001"))
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    study(args.input,args.output)
