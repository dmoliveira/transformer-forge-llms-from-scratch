"""Audit public BPE-dropout metrics and optionally replay private input checks."""
import argparse
import hashlib
import json
import math
import re
import subprocess
from collections import defaultdict
from pathlib import Path
from statistics import mean


def read(path):return json.loads(path.read_text())
def rows(path):return [json.loads(x) for x in path.read_text().splitlines()]
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def hashed(value):return hashlib.sha256(json.dumps(value,separators=(',',':')).encode()).hexdigest()
def near(a,b):return math.isclose(a,b,rel_tol=1e-9,abs_tol=1e-9)


def audit(site,raw=None):
    data=read(site/'report.json');meta=data['metadata'];cfg=meta['settings']
    if (len(data['training']),len(data['scoring']),len(data['generation']),len(data['validation']))!=(32,76,76,16):raise ValueError('Worker counts differ')
    for path,expected in meta['sources'].items():
        blob=subprocess.check_output(['git','show',f"{meta['git_revision']}:{path}"])
        if hashlib.sha256(blob).hexdigest()!=expected:raise ValueError('Pinned source changed: '+path)
    training=defaultdict(list)
    for row in rows(site/'training.jsonl'):training[row['run']].append(row)
    for key,item in data['training'].items():
        family,seed,regime,arm,trainer=key.split('-');plan=meta['plans'][f'{regime}-{seed}-{arm}'];record=training[key]
        steps=[x for x in record if 'train_loss' in x];valid=[{k:v for k,v in x.items() if k!='run'} for x in record if 'val_loss'in x]
        expected=[x for x in range(plan['steps']+1) if x%cfg['eval_every']==0 or x==plan['steps']]
        if [x['step'] for x in steps]!=list(range(1,plan['steps']+1)) or [x['step'] for x in valid]!=expected or valid!=item['validation']:raise ValueError('Training trace differs')
        if item['supervised_targets']!=plan['steps']*8*32 or item['plan_sha256']!=plan['sha256'] or item['exposure']!=plan['exposure']:raise ValueError('Training budget differs')
        if regime=='equal_targets' and (plan['steps']!=100 or plan['padding_targets']!=0):raise ValueError('Equal-target budget differs')
    for seed in cfg['segmentation_seeds']:
        a=meta['plans'][f'equal_bytes-{seed}-control'];b=meta['plans'][f'equal_bytes-{seed}-dropout']
        for source in cfg['sources']:
            expected=meta['training_selection'][source]['raw_bytes']
            if any(plan['exposure'][source]['raw_bytes_lower']!=expected or plan['exposure'][source]['raw_bytes_upper']!=expected for plan in (a,b)):raise ValueError('Equal-text budget differs')
    score=defaultdict(list)
    for row in rows(site/'scores.jsonl'):
        if len(row['losses'])!=32 or not near(sum(row['losses']),row['nll']) or not all(re.fullmatch('[a-f0-9]{64}',row[x]) for x in ('top1_sha256','top5_sha256')):raise ValueError('Invalid score row')
        score[row['run']].append(row)
    if set(score)!=set(data['scoring']):raise ValueError('Score coverage differs')
    for key,values in score.items():
        if [r['index'] for r in values]!=list(range(128)):raise ValueError('Score ordering differs')
        if sum(r['historical_overlap'] for r in values)!=data['screen']['test_historical_overlap_windows']:raise ValueError('Historical overlap count differs')
        for population_name in ('full','historical_screened'):
            filtered=values if population_name=='full' else [r for r in values if not r['historical_overlap']]
            item=data['scoring'][key] if population_name=='full' else data['scoring'][key][population_name]
            for source in cfg['sources']:
                group=[r for r in filtered if r['source']==source];summary=item['sources'][source];tokens=32*len(group)
                expected=64 if population_name=='full' else 64-data['screen']['test_historical_overlap_by_source'][source]
                if len(group)!=expected or summary['tokens']!=tokens or summary['normalized_bytes']!=sum(r['bytes'] for r in group):raise ValueError('Source coverage differs')
                nll=sum(r['nll'] for r in group);rare=sum(r['rare_tokens'] for r in group)
                if not near(summary['loss'],nll/tokens) or not near(summary['bits_per_normalized_byte'],nll/(math.log(2)*summary['normalized_bytes'])) or not near(summary['rare_loss'],sum(r['rare_nll'] for r in group)/rare):raise ValueError('Quality summary differs')
                if not near(summary['top1'],100*sum(r['top1'] for r in group)/tokens) or not near(summary['top5'],100*sum(r['top5'] for r in group)/tokens):raise ValueError('Hit summary differs')
            nll=sum(r['nll'] for r in filtered)
            if not near(item['aggregate']['loss'],nll/(32*len(filtered))) or not near(item['aggregate']['bits_per_normalized_byte'],nll/(math.log(2)*sum(r['bytes'] for r in filtered))):raise ValueError('Pooled aggregate differs')
            for metric in ('loss','bits_per_normalized_byte','top1','top5','rare_loss','rare_top1','rare_top5'):
                if not near(item['equal_source'][metric],mean(item['sources'][source][metric] for source in cfg['sources'])):raise ValueError('Equal-source aggregate differs')
    generation=defaultdict(list)
    for row in rows(site/'outcomes.jsonl'):
        if set(row)!={'run','index','source','sha256'} or not re.fullmatch('[a-f0-9]{64}',row['sha256']):raise ValueError('Unexpected public outcome fields')
        generation[row['run']].append(row)
    if set(generation)!=set(data['generation']) or any([r['index'] for r in value]!=list(range(128)) for value in generation.values()):raise ValueError('Generation coverage differs')
    for family in cfg['families']:
        chosen=data['selection']['selected'][family];choices={}
        for seed in cfg['segmentation_seeds']:
            choices[str(seed)]=mean(data['validation'][f'{family}-{seed}-equal_targets-dropout-{trainer}-validation-{engine}']['loss'] for trainer in ('python','rust') for engine in ('python','rust'))
            if not near(choices[str(seed)],chosen['candidate_loss'][str(seed)]):raise ValueError('Validation selection differs')
        if chosen['seed']!=min(cfg['segmentation_seeds'],key=lambda x:(choices[str(x)],x)):raise ValueError('Wrong selected seed')
    efficiency=read(site/'efficiency.json')['results']
    if set(efficiency)!=set(data['comparisons']):raise ValueError('Matched efficiency coverage differs')
    if raw:
        import numpy as np
        from safetensors.torch import load_file
        from .rehearsal_study import fingerprints,language_screen
        for split in ('validation','test'):
            if sha(raw/f'{split}.safetensors')!=meta['evaluation'][split]['sha256'] or sha(raw/f'{split}-info.json')!=meta['evaluation'][split]['info_sha256']:raise ValueError('Private held-out inputs changed')
        if sha(raw/'prompts.safetensors')!=meta['prompts_sha256'] or sha(raw/'encoding.jsonl')!=meta['encoding_sha256'] or sha(raw/'provenance.json')!=data['provenance']['sha256']:raise ValueError('Prepared inputs changed')
        if sha(Path('datasets/tokenizer.json'))!=meta['tokenizer']['sha256'] or read(raw/'provenance.json')['tokenizer_sha256']!=meta['tokenizer']['sha256']:raise ValueError('Tokenizer checksum changed')
        val=load_file(raw/'validation.safetensors')['ids'].numpy();test=load_file(raw/'test.safetensors')['ids'].numpy()
        a=fingerprints(val);b=fingerprints(test)
        if a & b:raise ValueError('Validation and test share exact 29-token spans')
        historical,_=language_screen();banned=historical|a|b
        if sum(bool(fingerprints([row])&historical) for row in val)!=data['screen']['validation_historical_overlap_windows'] or sum(bool(fingerprints([row])&historical) for row in test)!=data['screen']['test_historical_overlap_windows']:raise ValueError('Historical overlap count differs')
        for key,plan in meta['plans'].items():
            path=raw/f'plan-{key}.safetensors'
            if sha(path)!=plan['sha256']:raise ValueError('Private plan changed')
            windows=load_file(path)['train'].numpy().reshape(-1,33)
            if not np.array_equal(windows[:-1,-1],windows[1:,0]):raise ValueError('Packed stream differs')
            stream=np.concatenate((windows[0],windows[1:,1:].reshape(-1)))
            if fingerprints([stream]) & banned:raise ValueError('Training stream shares an exact held-out span')
        truth=load_file(raw/'test.safetensors')['ids'][:,1:].tolist();info=read(raw/'test-info.json')
        for key,values in score.items():
            path=raw/(key+'.jsonl')
            if sha(path)!=data['scoring'][key]['sha256']:raise ValueError('Private scoring log changed')
            batches=[r for r in rows(path) if not r['warmup']]
            for i,row in enumerate(values):
                batch=batches[i//8];offset=i%8;losses=batch['losses'][offset*32:(offset+1)*32];ranks=batch['ranks'][offset*160:(offset+1)*160];target=truth[i]
                if row['historical_overlap']!=bool(fingerprints([test[i]])&historical):raise ValueError('Historical overlap flag differs')
                if losses!=row['losses'] or hashed(ranks)!=row['top5_sha256'] or hashed(ranks[::5])!=row['top1_sha256']:raise ValueError('Exported scoring differs')
                top1=[target[j]==ranks[j*5] for j in range(32)];top5=[target[j] in ranks[j*5:j*5+5] for j in range(32)];mask=info[i]['rare_mask']
                if row['top1']!=sum(top1) or row['top5']!=sum(top5) or row['rare_top1']!=sum(x and y for x,y in zip(top1,mask,strict=True)) or row['last_top1']!=top1[-1] or row['last_top5']!=top5[-1]:raise ValueError('Private hit check differs')
        for key,values in generation.items():
            path=raw/(key+'.jsonl')
            if sha(path)!=data['generation'][key]['sha256']:raise ValueError('Private generation log changed')
            batches=rows(path)
            for i,row in enumerate(values):
                if row['sha256']!=hashed(batches[i//8]['tokens'][i%8]):raise ValueError('Generation hash differs')
        for key,item in data['training'].items():
            if sha(raw/key/'weights.safetensors')!=item['weights_sha256'] or sha(raw/key/'metrics.jsonl')!=item['metrics_sha256']:raise ValueError('Private training artifact changed')
    parity=sum(v for k,v in data['generation_comparisons'].items() if '-to-rust' in k)
    print('Verified 32 training, 76 scoring, 76 generation, 16 validation workers and 160 matched comparisons; generation parity changes:',parity,'; private input audit:',bool(raw))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--site',type=Path,required=True);p.add_argument('--raw',type=Path);a=p.parse_args();audit(a.site,a.raw)
