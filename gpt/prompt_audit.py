"""Independently rebuild the prompt study summaries from its public observations."""

import argparse
import csv
import hashlib
import json
import math
import re
import subprocess
from collections import Counter, defaultdict
from pathlib import Path


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def nearest(values, p):
    return sorted(values)[math.ceil(len(values) * p / 100) - 1]


def audit(site, raw=None, write_csv=False):
    report = json.loads((site / "report.json").read_text())
    meta, runs = report["metadata"], report["runs"]
    cfg = meta["settings"]
    outcomes = defaultdict(list)
    observations = defaultdict(list)
    for row in rows(site / "outcomes.jsonl"):
        if set(row) != {"run", "id", "group", "sha256", "parsed", "correct", "equations", "valid_steps", "complete_proof"}:
            raise ValueError("Unexpected public outcome fields")
        if not re.fullmatch(r"[0-9a-f]{64}", row["sha256"]):
            raise ValueError("Invalid output fingerprint")
        outcomes[row["run"]].append(row)
    for row in rows(site / "observations.jsonl"):
        if set(row) != {"run", "index", "ms", "first_ms", "cpu_ms"}:
            raise ValueError("Unexpected public timing fields")
        observations[row["run"]].append(row)
    expected = {f"{m}-{s}-{c}-{e}" for m in cfg["models"] for s in cfg["training_seeds"]
                for c in cfg["conditions"] for e in ("python", "rust")}
    if set(outcomes) != set(observations) or set(runs) != expected or set(meta["order"]) != expected:
        raise ValueError("Worker set changed")
    reference = {}
    for key in meta["order"]:
        outcomes_for_run, timings, item = outcomes[key], observations[key], runs[key]
        if len(outcomes_for_run) != 64 or [r["id"] for r in outcomes_for_run] != list(range(64)):
            raise ValueError("Question set changed")
        if Counter(r["group"] for r in outcomes_for_run) != {"carry": 32, "no_carry": 32}:
            raise ValueError("Question groups are unbalanced")
        if len(timings) != 8 or [r["index"] for r in timings] != list(range(0, 64, 8)):
            raise ValueError("Missing timed batch")
        if item["n"] != 64 or item["calls"] != 64 or item["input_tokens"] != 64 * meta["input_tokens"] or item["output_tokens"] != 64 * meta["output_tokens"]:
            raise ValueError("Incorrect work count")
        for field in ("parsed", "correct", "valid_steps", "complete_proof"):
            if item[field] != sum(r[field] for r in outcomes_for_run):
                raise ValueError("Outcome total changed")
            for group in ("carry", "no_carry"):
                if item["groups"][group][field] != sum(r[field] for r in outcomes_for_run if r["group"] == group):
                    raise ValueError("Group total changed")
        if item["steps_present"] != sum(r["equations"] > 0 for r in outcomes_for_run):
            raise ValueError("Step total changed")
        for column, outkey in (("ms", "batch_latency"), ("first_ms", "first_token")):
            values = [r[column] for r in timings]
            target = item[outkey]
            if target["n"] != len(values) or any(not math.isclose(nearest(values,p),target[f"p{p}"],rel_tol=1e-10) for p in (50,95,99)):
                raise ValueError("Percentiles changed")
        if not math.isclose(sum(r["cpu_ms"] for r in timings), item["cpu_ms"], rel_tol=1e-10):
            raise ValueError("CPU time changed")
        family, seed, condition, engine = key.split("-")
        reference[(family, seed, condition, engine)] = outcomes_for_run
    for m in cfg["models"]:
        for s in map(str,cfg["training_seeds"]):
            for c in cfg["conditions"]:
                a,b=(reference[(m,s,c,e)] for e in ("python", "rust"))
                expected_parity = dict(changed_outputs=sum(x["sha256"]!=y["sha256"] for x,y in zip(a,b,strict=True)),
                    lost=sum(x["correct"] and not y["correct"] for x,y in zip(a,b,strict=True)),
                    gained=sum(not x["correct"] and y["correct"] for x,y in zip(a,b,strict=True)))
                if report["parity"][f"{m}-{s}-{c}"] != expected_parity:
                    raise ValueError("Backend comparison changed")
            for old in ("direct", "irrelevant"):
                for e in ("python", "rust"):
                    a,b=(reference[(m,s,c,e)] for c in (old,"worked"))
                    check=report["comparisons"][f"{m}-{s}-{old}-to-worked-{e}"]
                    for field,pred in (("lost",lambda x,y:x["correct"] and not y["correct"]),
                                       ("gained",lambda x,y:not x["correct"] and y["correct"]),
                                       ("changed_outputs",lambda x,y:x["sha256"]!=y["sha256"])):
                        if check[field] != sum(pred(x,y) for x,y in zip(a,b,strict=True)):
                            raise ValueError("Prompt comparison changed")
                    if any(check[k] != 0 for k in ("extra_calls", "extra_input_tokens", "extra_output_tokens")):
                        raise ValueError("Unequal budgets")
    rev = meta["git_revision"]
    if not re.fullmatch(r"[0-9a-f]{40}",rev):
        raise ValueError("Invalid source revision")
    for name, sha in meta["sources"].items():
        if not re.fullmatch(r"(?:gpt|rust)/[-a-zA-Z0-9_./]+",name) or ".." in name:
            raise ValueError("Invalid source path")
        blob=subprocess.check_output(["git", "show", f"{rev}:{name}"])
        if hashlib.sha256(blob).hexdigest()!=sha:
            raise ValueError("A recorded source differs from its commit")
    distinct={}
    for m in cfg["models"]:
        for s in cfg["training_seeds"]:
            for e in ("python", "rust"):
                group=[row["sha256"] for c in cfg["conditions"] for row in reference[(m,str(s),c,e)]]
                distinct[f"{m}-{s}-{e}"]=len(set(group))
    checks = {"workers":len(runs), "outcomes":sum(map(len,outcomes.values())), "timed_batches":sum(map(len,observations.values())),
              "independent_questions":64, "models":len(meta["models"]), "distinct_outputs_per_model_seed_runtime":distinct}
    if raw:
        from .prompt_study import judge
        from .tokenizer import load_tokenizer
        tok=load_tokenizer(Path("datasets"))
        questions=json.loads((raw/"questions.json").read_text())
        if hashlib.sha256((raw/"questions.json").read_bytes()).hexdigest()!=meta["question_sha256"]:
            raise ValueError("Raw question set changed")
        digits=0
        for key in meta["order"]:
            f=raw/(key+".jsonl")
            info=json.loads((raw/(key+".json")).read_text())
            if hashlib.sha256(f.read_bytes()).hexdigest()!=info["sha256"]:
                raise ValueError("Raw worker changed")
            observed=reference[tuple(key.split("-"))]
            seen=[]
            for batch in rows(f):
                for tokens in batch["tokens"]:
                    text=tok.decode(tokens)
                    digits+=any(c.isdigit() for c in text)
                    i=len(seen)
                    result=judge(text,questions[i])
                    if any(observed[i][field]!=result[field] for field in result):
                        raise ValueError("Public outcome does not match raw completion")
                    if observed[i]["sha256"]!=hashlib.sha256(json.dumps(tokens,separators=(",", ":")).encode()).hexdigest():
                        raise ValueError("Output digest does not match")
                    seen.append(tokens)
            if len(seen)!=64:
                raise ValueError("Incomplete raw outputs")
        checks["outputs_with_decimal_digits"]=digits
        checks["raw_verified"]=True
    if write_csv:
        fields=["run","model","seed","condition","runtime","questions","parsed","correct","valid_steps","complete_proof",
                "no_carry_correct","carry_correct","input_tokens","output_tokens","calls","batch_p50_ms","batch_p95_ms","batch_p99_ms",
                "first_p50_ms","cpu_s","worker_s","peak_rss_mib"]
        with (site/"runs.csv").open("w",newline="") as stream:
            writer=csv.DictWriter(stream,fieldnames=fields,lineterminator="\n")
            writer.writeheader()
            for key in meta["order"]:
                m,s,c,e=key.split("-")
                r=runs[key]
                writer.writerow(dict(run=key,model=m,seed=s,condition=c,runtime=e,questions=r["n"],parsed=r["parsed"],correct=r["correct"],
                    valid_steps=r["valid_steps"],complete_proof=r["complete_proof"],no_carry_correct=r["groups"]["no_carry"]["correct"],
                    carry_correct=r["groups"]["carry"]["correct"],input_tokens=r["input_tokens"],output_tokens=r["output_tokens"],calls=r["calls"],
                    batch_p50_ms=r["batch_latency"]["p50"],batch_p95_ms=r["batch_latency"]["p95"],batch_p99_ms=r["batch_latency"]["p99"],
                    first_p50_ms=r["first_token"]["p50"],cpu_s=r["cpu_ms"]/1000,worker_s=r["wall_s"],peak_rss_mib=r["peak_rss_mib"]))
        (site/"audit.json").write_text(json.dumps(checks,indent=2)+"\n")
    print(json.dumps(checks,indent=2))


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--site",type=Path,default=Path("docs/studies/prompt-001"))
    parser.add_argument("--raw",type=Path)
    parser.add_argument("--write-csv",action="store_true")
    args=parser.parse_args()
    audit(args.site,args.raw,args.write_csv)
