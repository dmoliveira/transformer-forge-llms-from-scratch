"""Compare the last prediction of each held-out window with the host evaluator."""
import argparse
import hashlib
import importlib.util
import json
from collections import defaultdict
from pathlib import Path


def task_rows(rows):
    return [dict(task_id=str(r['index']),passed=r['last_top1'],turns=1,prompt_tokens=32,completion_tokens=1,
                 cached_prompt_tokens=0,session_prompts=[[[32,0]]]) for r in rows]


def export(site,tool):
    spec=importlib.util.spec_from_file_location('efficiency_evaluator',tool);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    rows=defaultdict(list)
    for line in (site/'scores.jsonl').read_text().splitlines():
        row=json.loads(line);rows[row['run']].append(row)
    def compare(a,b):
        if [x['index'] for x in a]!=list(range(128)) or [x['index'] for x in b]!=list(range(128)):raise ValueError('Scoring positions differ')
        out=module.compare_results({'baseline':task_rows(a),'candidate':task_rows(b)},compact=True)
        return dict(passed=out['passed'],flags=out['flags'],lost=sum(x['last_top1'] and not y['last_top1'] for x,y in zip(a,b,strict=True)),
                    gained=sum(not x['last_top1'] and y['last_top1'] for x,y in zip(a,b,strict=True)))
    result={}
    for family in ('gpt1','gpt2'):
        for seed in (73,137):
            for regime in ('equal_targets','equal_bytes'):
                for trainer in ('python','rust'):
                    for engine in ('python','rust'):
                        after=f'{family}-{seed}-{regime}-dropout-{trainer}-score-{engine}'
                        for basis,before in [('control',f'{family}-{seed}-{regime}-control-{trainer}-score-{engine}'),('parent',f'{family}-parent-score-{engine}'),('previous',f'{family}-previous-{trainer}-score-{engine}')]:
                            result[f'{after}-vs-{basis}']=compare(rows[before],rows[after])
                    for arm in ('control','dropout'):
                        before=f'{family}-{seed}-{regime}-{arm}-{trainer}-score-python';after=f'{family}-{seed}-{regime}-{arm}-{trainer}-score-rust'
                        result[f'{before}-to-rust']=compare(rows[before],rows[after])
                for engine in ('python','rust'):
                    for arm in ('control','dropout'):
                        before=f'{family}-{seed}-{regime}-{arm}-python-score-{engine}';after=f'{family}-{seed}-{regime}-{arm}-rust-score-{engine}'
                        result[f'{before}-to-rust-trainer']=compare(rows[before],rows[after])
    if len(result)!=160:raise ValueError('Incomplete matched comparisons')
    dest=site/'efficiency.json'
    if dest.exists():raise FileExistsError('Preserve original comparisons')
    dest.write_text(json.dumps(dict(source_sha256=hashlib.sha256(tool.read_bytes()).hexdigest(),
        scope='Last-token top-1 for 128 fixed 32-token contexts. One scoring pass per window, batched in groups of eight; the full report evaluates all 4,096 positions.',results=result),indent=2,allow_nan=False)+'\n')
    print(len(result),'matched comparisons,',sum(bool(v['flags']) for v in result.values()),'flagged')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--site',type=Path,required=True);p.add_argument('--tool',type=Path,required=True);a=p.parse_args();export(a.site,a.tool)
