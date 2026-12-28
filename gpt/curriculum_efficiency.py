"""Audit matched curriculum question outcomes with the host efficiency checker."""
import argparse
import hashlib
import importlib.util
import json
from collections import defaultdict
from pathlib import Path

BANKS={"repeated":(0,64),"fresh":(64,128),"new_shift":(128,192)}


def task_rows(rows):
    return [dict(task_id=str(row["id"]),passed=row["correct"],turns=1,prompt_tokens=28,
                 completion_tokens=4,cached_prompt_tokens=0,session_prompts=[[[28,0]]]) for row in rows]


def export(site,tool):
    if not tool.is_file() or tool.suffix != ".py": raise ValueError("Provide evaluate_efficiency.py")
    spec=importlib.util.spec_from_file_location("efficiency_evaluator",tool); module=importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    values=defaultdict(list)
    for line in (site/"outcomes.jsonl").read_text().splitlines():
        row=json.loads(line); values[row["run"]].append(row)
    def compare(a,b):
        if [x["id"] for x in a] != [x["id"] for x in b]: raise ValueError("Question order differs")
        result=module.compare_results({"baseline":task_rows(a),"candidate":task_rows(b)},compact=True)
        return dict(passed=result["passed"],flags=result["flags"],lost=sum(x["correct"] and not y["correct"] for x,y in zip(a,b,strict=True)),
                    gained=sum(not x["correct"] and y["correct"] for x,y in zip(a,b,strict=True)))
    result={}
    for family in ("gpt1","gpt2"):
        for seed in (73,137):
            for trainer in ("python","rust"):
                for engine in ("python","rust"):
                    for arm in ("shuffled","fixed","adaptive"):
                        key=f"{family}-{seed}-{arm}-{trainer}-direct-{engine}"
                        for bank,(lo,hi) in BANKS.items():
                            for basis,baseline in (("parent",f"{family}-parent-direct-{engine}"),
                                ("shuffled",f"{family}-{seed}-shuffled-{trainer}-direct-{engine}"),
                                ("fixed",f"{family}-{seed}-fixed-{trainer}-direct-{engine}"),
                                ("previous",f"{family}-{seed}-mixed-{trainer}-direct-{engine}")):
                                result[f"{key}-{bank}-vs-{basis}"]=compare(values[baseline][lo:hi],values[key][lo:hi])
            for arm in ("shuffled","fixed","adaptive"):
                for trainer in ("python","rust"):
                    a=f"{family}-{seed}-{arm}-{trainer}-direct-python"; b=f"{family}-{seed}-{arm}-{trainer}-direct-rust"
                    for bank,(lo,hi) in BANKS.items(): result[f"{a}-to-rust-{bank}"]=compare(values[a][lo:hi],values[b][lo:hi])
                for engine in ("python","rust"):
                    a=f"{family}-{seed}-{arm}-python-direct-{engine}"; b=f"{family}-{seed}-{arm}-rust-direct-{engine}"
                    for bank,(lo,hi) in BANKS.items(): result[f"{a}-to-rust-trainer-{bank}"]=compare(values[a][lo:hi],values[b][lo:hi])
    if len(result)!=720: raise ValueError(f"Incomplete matched comparisons: {len(result)}")
    output=site/"efficiency.json"
    if output.exists(): raise FileExistsError("Preserve existing efficiency report")
    output.write_text(json.dumps(dict(source_sha256=hashlib.sha256(tool.read_bytes()).hexdigest(),comparison="One call, 28 input and four output tokens per question.",results=result),indent=2,allow_nan=False)+"\n")
    print(len(result),"matched comparisons,",sum(bool(v["flags"]) for v in result.values()),"flagged")

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--site",type=Path,required=True);p.add_argument("--tool",type=Path,required=True);a=p.parse_args();export(a.site,a.tool)
