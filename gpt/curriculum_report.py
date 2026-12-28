"""Export reviewed curriculum results without prompts, token IDs or model weights."""
import argparse
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean

from .benchmark import digest, write
from .prompt_study import judge
from .report import timing
from .tokenizer import load_tokenizer

BANKS = {"repeated": (0,64), "fresh": (64,128), "new_shift": (128,192)}


def lines(path):
    return [json.loads(x) for x in path.read_text().splitlines()]


def compare(before, after):
    if [x["id"] for x in before] != [x["id"] for x in after]:
        raise ValueError("Question ordering differs")
    return dict(lost=sum(a["correct"] and not b["correct"] for a,b in zip(before,after,strict=True)),
                gained=sum(not a["correct"] and b["correct"] for a,b in zip(before,after,strict=True)),
                changed_outputs=sum(a["sha256"] != b["sha256"] for a,b in zip(before,after,strict=True)),
                extra_calls=0, extra_input_tokens=0, extra_output_tokens=0)


def export(root, dest):
    if dest.exists() or dest.is_symlink(): raise FileExistsError("Choose a fresh report folder")
    meta=json.loads((root/"metadata.json").read_text()); cfg=meta["settings"]
    if digest(root/"questions.json") != meta["question_sha256"] or digest(root/"direct.safetensors") != meta["input_sha256"]: raise ValueError("Inputs changed")
    questions=json.loads((root/"questions.json").read_text())
    if [q["id"] for q in questions] != list(range(192)): raise ValueError("Question IDs changed")
    for bank,(lo,hi) in BANKS.items():
        if any(q["split"] != bank for q in questions[lo:hi]) or any(sum(q["group"]==g for q in questions[lo:hi]) != 32 for g in ("carry","no_carry")):
            raise ValueError("Bank balance changed")
    validation=json.loads((root/"validation-summary.json").read_text())
    if digest(root/"validation-language.safetensors") != validation["validation"]["sha256"]: raise ValueError("Selection input changed")
    old=json.loads(Path("docs/studies/rehearsal-001/report.json").read_text())
    language_parent=json.loads(Path("docs/studies/scoring-001/report.json").read_text())
    tokenizer=load_tokenizer(Path("datasets"))
    training={}; training_rows=[]; generation={}; language={}; observations=[]; outcomes={}; comparisons={}
    for family in cfg["families"]:
        for seed in cfg["plan_seeds"]:
            for arm in cfg["arms"]:
                for trainer in ("python","rust"):
                    key=f"{family}-{seed}-{arm}-{trainer}"; base=root/key
                    phase=json.loads((root/(key+"-train.json")).read_text()); records=[]; valid=[]
                    exposure=dict(easy_targets=0,hard_targets=0,language_targets=0,language_by_source={x:0 for x in meta["source_names"]})
                    if digest(base/"weights.safetensors") != phase["weights_sha256"]: raise ValueError("Final weights changed")
                    for index,difficulty in enumerate(phase["schedule"]):
                        part=phase["phases"][index]; path=base/f"stage-{index+1}"/"metrics.jsonl"
                        if digest(path) != part["metrics_sha256"]: raise ValueError("Training trace changed")
                        plan=meta["plans"][str(seed)][f"{index+1}-{difficulty}"]
                        if digest(root/f"plan-{seed}-{index+1}-{difficulty}.safetensors") != plan["sha256"]: raise ValueError("Plan changed")
                        for field in ("easy_targets","hard_targets","language_targets"): exposure[field]+=plan[field]
                        for source,count in plan["language_by_source"].items(): exposure["language_by_source"][source]+=count
                        rows=lines(path); steps=[r for r in rows if "train_loss" in r]; vals=[r for r in rows if "val_loss" in r]
                        if [r["step"] for r in steps] != list(range(1,201)) or [r["step"] for r in vals] != [0,200]: raise ValueError("Incomplete phase")
                        for row in rows:
                            if "val_loss" in row and row["step"]==0 and index: continue
                            revised={**row,"step":row["step"]+index*200}; training_rows.append(dict(run=key,**revised))
                            if "train_loss" in row: records.append(revised)
                            else: valid.append(revised)
                    clocks=timing([r["train_ms"] for r in records])
                    training[key]=dict(steps=len(records),validation=valid,update_latency=clocks,
                        supervised_targets_per_s=1000*6400/clocks["total_ms"],first_train_loss=records[0]["train_loss"],
                        final_train_loss=records[-1]["train_loss"],**exposure,**phase)
                    for engine in ("python","rust"):
                        lkey=f"{key}-language-{engine}"; log=root/(lkey+".jsonl"); detail=json.loads((root/(lkey+".json")).read_text())
                        if digest(log)!=detail["sha256"]: raise ValueError("Language result changed")
                        values=lines(log)
                        if len(values)!=12 or any(x["tokens"]!=256 for x in values): raise ValueError("Incomplete language results")
                        profile=language_parent["summary"][family+"-batch-python"]["profile"]
                        baseline=language_parent["profiles"][profile]["sources"]
                        prior=old["language"][f"{family}-{seed}-mixed-{trainer}-language-{engine}"]
                        scores=[]
                        for source,row,previous in zip(meta["source_names"],values,prior["sources"],strict=True):
                            if previous["source"] != source: raise ValueError("Source ordering changed")
                            scores.append(dict(source=source,**row,baseline_loss=baseline[source]["loss"],
                                delta=row["loss"]-baseline[source]["loss"],previous_loss=previous["loss"],
                                vs_previous_loss=row["loss"]-previous["loss"]))
                            observations.append(dict(run=lkey,source=source,ms=row["ms"]))
                        language[lkey]=dict(sources=scores,loss=mean(x["loss"] for x in scores),
                            baseline_loss=mean(x["baseline_loss"] for x in scores),delta=mean(x["delta"] for x in scores),
                            vs_previous_loss=mean(x["vs_previous_loss"] for x in scores),tokens=sum(x["tokens"] for x in scores),
                            latency=timing([x["ms"] for x in scores]),**detail)
    keys=[]
    for family in cfg["families"]:
        keys.extend(f"{family}-parent-direct-{engine}" for engine in ("python","rust"))
        for seed in cfg["plan_seeds"]:
            for arm in ["mixed",*cfg["arms"]]:
                for trainer in ("python","rust"):
                    keys.extend(f"{family}-{seed}-{arm}-{trainer}-direct-{engine}" for engine in ("python","rust"))
    for key in keys:
        log=root/(key+".jsonl"); phase=json.loads((root/(key+".json")).read_text())
        if digest(log)!=phase["sha256"]: raise ValueError("Generation result changed")
        records=lines(log)
        if len(records)!=24: raise ValueError("Expected 24 generation batches")
        values=[]
        for i,row in enumerate(records):
            if set(row)!={"index","tokens","ms","first_ms","cpu_ms"} or row["index"]!=i*8 or len(row["tokens"])!=8: raise ValueError("Bad generation trace")
            observations.append(dict(run=key,index=row["index"],ms=row["ms"],first_ms=row["first_ms"],cpu_ms=row["cpu_ms"]))
            for ids in row["tokens"]:
                if len(ids)!=4 or any(type(x)!=int or not 0<=x<40478 for x in ids): raise ValueError("Bad generated output")
                q=questions[len(values)]; score=judge(tokenizer.decode(ids),q)
                score.update(id=q["id"],split=q["split"],group=q["group"],sha256=hashlib.sha256(json.dumps(ids,separators=(",",":")).encode()).hexdigest())
                values.append(score)
        outcomes[key]=values; split={}
        for bank,(lo,hi) in BANKS.items():
            subset=values[lo:hi]; groups={}
            for group in ("carry","no_carry"):
                group_rows=[x for x in subset if x["group"]==group]
                groups[group]={field:sum(x[field] for x in group_rows) for field in ("parsed","correct","valid_steps","complete_proof")}
            split[bank]=dict(n=64,groups=groups,**{field:sum(x[field] for x in subset) for field in ("parsed","correct","valid_steps","complete_proof")})
        generation[key]=dict(splits=split,latency=timing([r["ms"] for r in records]),first_token=timing([r["first_ms"] for r in records]),
            cpu_ms=sum(r["cpu_ms"] for r in records),calls=192,input_tokens=192*28,output_tokens=192*4,
            output_tokens_per_s=1000*192*4/sum(r["ms"] for r in records),**phase)
    for family in cfg["families"]:
        for seed in cfg["plan_seeds"]:
            for trainer in ("python","rust"):
                for engine in ("python","rust"):
                    for arm in cfg["arms"]:
                        key=f"{family}-{seed}-{arm}-{trainer}-direct-{engine}"
                        for bank,(lo,hi) in BANKS.items():
                            for basis,base in (("parent",f"{family}-parent-direct-{engine}"),
                                ("shuffled",f"{family}-{seed}-shuffled-{trainer}-direct-{engine}"),
                                ("fixed",f"{family}-{seed}-fixed-{trainer}-direct-{engine}"),
                                ("previous",f"{family}-{seed}-mixed-{trainer}-direct-{engine}")):
                                comparisons[f"{key}-{bank}-vs-{basis}"]=compare(outcomes[base][lo:hi],outcomes[key][lo:hi])
            for arm in cfg["arms"]:
                for trainer in ("python","rust"):
                    left=f"{family}-{seed}-{arm}-{trainer}-direct-python"; right=f"{family}-{seed}-{arm}-{trainer}-direct-rust"
                    for bank,(lo,hi) in BANKS.items(): comparisons[f"{left}-to-rust-{bank}"]=compare(outcomes[left][lo:hi],outcomes[right][lo:hi])
                for engine in ("python","rust"):
                    left=f"{family}-{seed}-{arm}-python-direct-{engine}"; right=f"{family}-{seed}-{arm}-rust-direct-{engine}"
                    for bank,(lo,hi) in BANKS.items(): comparisons[f"{left}-to-rust-trainer-{bank}"]=compare(outcomes[left][lo:hi],outcomes[right][lo:hi])
    for key,item in language.items():
        family,seed,arm,trainer,_,engine=key.split("-")
        control=language[f"{family}-{seed}-shuffled-{trainer}-language-{engine}"]
        item["vs_shuffled_loss"]=item["loss"]-control["loss"]
        for row,prior in zip(item["sources"],control["sources"],strict=True): row["vs_shuffled_loss"]=row["loss"]-prior["loss"]
    meta["optimizer"]=dict(name="Adam",betas=[0.9,0.999],epsilon=1e-8,gradient_clip_norm=1.0,
        schedule="Linear warmup and cosine decay restart at each 200-update stage",training_process_cpu_s=None)
    result=dict(metadata=meta,training=training,generation=generation,language=language,
        selection={**validation["validation"],"selected":validation["selected"],"criterion":validation["criterion"]},
        validation=validation["results"],comparisons=comparisons,
        total_training_worker_s=sum(x["wall_s"] for x in training.values()),
        total_evaluation_worker_s=sum(x["wall_s"] for x in generation.values())+sum(x["wall_s"] for x in language.values()),
        total_validation_worker_s=sum(x["wall_s"] for x in validation["results"].values()))
    dest.mkdir(parents=True); write(dest/"report.json",result)
    for filename,rows in (("training.jsonl",training_rows),("outcomes.jsonl",[dict(run=k,**r) for k,v in outcomes.items() for r in v]),("observations.jsonl",observations)):
        (dest/filename).write_text(''.join(json.dumps(x,separators=(',',':'),allow_nan=False)+'\n' for x in rows))
    with (dest/"runs.csv").open("w",newline="") as f:
        fields=["run","bank","n","correct","parsed","carry_correct","no_carry_correct","lost_vs_shuffled","gained_vs_shuffled","p50_ms","p95_ms","p99_ms","tokens_per_s","cpu_s","worker_s","peak_rss_mib"]
        w=csv.DictWriter(f,fieldnames=fields,lineterminator="\n"); w.writeheader()
        for key,item in generation.items():
            for bank,score in item["splits"].items():
                comp=comparisons.get(f"{key}-{bank}-vs-shuffled",{})
                w.writerow(dict(run=key,bank=bank,n=score["n"],correct=score["correct"],parsed=score["parsed"],
                    carry_correct=score["groups"]["carry"]["correct"],no_carry_correct=score["groups"]["no_carry"]["correct"],
                    lost_vs_shuffled=comp.get("lost",""),gained_vs_shuffled=comp.get("gained",""),
                    p50_ms=item["latency"]["p50"],p95_ms=item["latency"]["p95"],p99_ms=item["latency"]["p99"],
                    tokens_per_s=item["output_tokens_per_s"],cpu_s=item["cpu_ms"]/1000,worker_s=item["wall_s"],peak_rss_mib=item["peak_rss_mib"]))
    with (dest/"datasets.csv").open("w",newline="") as f:
        fields=["run","source","loss","baseline_loss","delta","previous_loss","vs_previous_loss","vs_shuffled_loss","tokens","top1","top5","ms"]
        w=csv.DictWriter(f,fieldnames=fields,lineterminator="\n"); w.writeheader()
        for key,item in language.items():
            for row in item["sources"]: w.writerow(dict(run=key,**row))
    print("Exported",len(training),"training,",len(generation),"generation,",len(language),"language workers",flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__); p.add_argument("--input",type=Path,default=Path("runs/curriculum-001")); p.add_argument("--output",type=Path,required=True); a=p.parse_args(); export(a.input,a.output)
