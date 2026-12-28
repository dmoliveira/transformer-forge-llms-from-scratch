"""Prepare, train and score paired BPE-dropout experiments."""
import argparse
import hashlib
import itertools
import json
import math
import os
import platform
import random
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path
from statistics import mean

import numpy as np
import pyarrow.parquet as pq
import torch
from safetensors.torch import load_file, save_file

from .benchmark import digest, launch, write
from .bpe_dropout import SeededBPE
from .rehearsal_study import SOURCE_FILES, fingerprints, language_screen

CONFIG=Path('configs/bpe-001.json')
PRIOR=Path('runs/rehearsal-001')
SOURCES=(*SOURCE_FILES,'gpt/bpe_dropout.py','gpt/bpe_study.py','gpt/score_windows.py','rust/src/score.rs','configs/bpe-001.json')


def source_files():
    patterns={
        'tinystories':('datasets/raw/tinystories/train-00000*.parquet','datasets/raw/tinystories/validation-*.parquet'),
        'wiki':('datasets/raw/wiki/train-00000*.parquet',None),
    }
    data={}
    for source,(train_pattern,valid_pattern) in patterns.items():
        def choose(pattern):
            paths=sorted(Path('.').glob(pattern))
            if len(paths)!=1: raise ValueError('Expected exactly one pinned raw shard: '+source)
            path=paths[0];manifest_path=Path('datasets/packed')/source/path.stem/'manifest.json'
            manifest=json.loads(manifest_path.read_text())
            if digest(path)!=manifest['sha256']: raise ValueError('Raw shard checksum changed: '+source)
            return path,manifest
        data[source]={'train':choose(train_pattern),'valid':choose(valid_pattern) if valid_pattern else None}
    return data


def rows(path):
    index=0
    for batch in pq.ParquetFile(path).iter_batches(batch_size=128,columns=['text']):
        for value in batch.column(0).to_pylist():
            if isinstance(value,str) and value.strip(): yield index,value.strip()
            index+=1


def fingerprint(text):
    raw=text.encode('utf8')
    return hashlib.sha256(raw).hexdigest(),int.from_bytes(hashlib.blake2b(raw,digest_size=8).digest(),'little')


def excerpt(text,limit):
    return text.encode('utf8')[:limit].decode('utf8','ignore')


def select_heldout(data,bpe,cfg):
    samples={'validation':{},'test':{}}; seen=set(); fingerprints_seen=set(); hashes=set(); discarded=Counter()
    for source in cfg['sources']:
        samples['validation'][source]=[];samples['test'][source]=[]
        path=data[source]['valid'][0] if source=='tinystories' else data[source]['train'][0]
        for index,text in rows(path):
            sha,h=fingerprint(text)
            if source=='wiki' and h%100: continue
            split='validation' if ((h//100 if source=='wiki' else h)%2)==0 else 'test'
            target=cfg['validation_windows_per_source'] if split=='validation' else cfg['test_windows_per_source']
            if len(samples[split][source])>=target: continue
            if sha in hashes: discarded['duplicate_document']+=1;continue
            text=excerpt(text,cfg['max_excerpt_bytes']); normalized=bpe.tokenizer.normalizer.normalize_str(text)
            encoding=bpe.tokenizer.encode(normalized,add_special_tokens=False)
            original=bpe.tokenizer.encode(text,add_special_tokens=False)
            if original.ids!=encoding.ids: discarded['normalization_changed_ids']+=1;continue
            if len(encoding.ids)<33: discarded['short_document']+=1;continue
            ids=encoding.ids[:33];off=encoding.offsets[:33]; row=np.asarray(ids,dtype='<u2').tobytes()
            if row in seen: discarded['duplicate_window']+=1;continue
            if any(a<0 or b<a for a,b in off) or any(off[i][1]>off[i+1][1] for i in range(32)):
                discarded['offset_order']+=1;continue
            window_bytes=len(normalized[off[0][1]:off[32][1]].encode('utf8'))
            if window_bytes<1: discarded['empty_bytes']+=1;continue
            seen.add(row);hashes.add(sha)
            samples[split][source].append(dict(ids=ids,offsets=off,normalized=normalized,doc_hash=sha,
                                               position=index,normalized_bytes=window_bytes))
            if all(len(samples[k][source]) >= (cfg['validation_windows_per_source'] if k=='validation' else cfg['test_windows_per_source']) for k in ('validation','test')): break
        if any(len(samples[k][source]) != (cfg['validation_windows_per_source'] if k=='validation' else cfg['test_windows_per_source']) for k in ('validation','test')):
            raise ValueError('Not enough distinct held-out documents: '+source)
    all_rows=[r['ids'] for split in ('validation','test') for source in cfg['sources'] for r in samples[split][source]]
    return samples,hashes,fingerprints(all_rows),dict(discarded)


def select_training(data,bpe,cfg,heldout_hashes,banned):
    records={}; encoding=[]; counters={}; total_words=Counter()
    for source_index,source in enumerate(cfg['sources']):
        accepted=[]; counts=Counter(); processed=0
        generators={s:random.Random(s*100+source_index) for s in cfg['segmentation_seeds']}
        for index,text in rows(data[source]['train'][0]):
            doc_hash,h=fingerprint(text)
            if source=='wiki' and h%100==0: counts['historical_heldout']+=1;continue
            if doc_hash in heldout_hashes: counts['selected_heldout_document']+=1;continue
            short=excerpt(text,cfg['max_excerpt_bytes']); raw_bytes=len(short.encode('utf8'))
            if raw_bytes==0: counts['empty']+=1;continue
            values={}; stats={}; samples={}
            for seed,probability,rng in [(0,0,None)]+[(s,cfg['probability'],generators[s]) for s in cfg['segmentation_seeds']]:
                wall=time.perf_counter_ns(); cpu=time.process_time_ns()
                ids,info=bpe.encode(short,probability,rng)
                samples[seed]=dict(ms=(time.perf_counter_ns()-wall)/1e6,cpu_ms=(time.process_time_ns()-cpu)/1e6)
                values[seed]=ids;stats[seed]=info
            if values[0]!=bpe.tokenizer.encode(short,add_special_tokens=False).ids:
                counts['zero_probability_parity']+=1;continue
            if not values[0] or any(fingerprints([ids]) & banned for ids in values.values()):
                counts['exact_heldout_span']+=1;continue
            normalized=bpe.tokenizer.normalizer.normalize_str(short);normalized_bytes=len(normalized.encode('utf8'))
            total_words.update(stats[0]['words']);processed+=raw_bytes
            record=dict(source=source,position=index,doc_hash=doc_hash,raw_bytes=raw_bytes,normalized_bytes=normalized_bytes,
                        ids=values,stats=stats)
            accepted.append(record)
            for seed in values:
                info=stats[seed]
                encoding.append(dict(source=source,document=len(accepted)-1,seed=seed,probability=0 if seed==0 else cfg['probability'],
                    raw_bytes=raw_bytes,normalized_bytes=normalized_bytes,pieces=len(values[seed]),words=sum(info['words'].values()),
                    word_pieces=info['word_pieces'],unknowns=info['unknowns'],**samples[seed]))
            if processed>=cfg['bytes_per_source_min']: break
        if processed<cfg['bytes_per_source_min']:raise ValueError('Insufficient eligible training text: '+source)
        records[source]=accepted;counters[source]=dict(accepted_documents=len(accepted),raw_bytes=processed,
            normalized_bytes=sum(x['normalized_bytes'] for x in accepted),rejected=dict(counts))
    return records,encoding,counters,total_words


def rare_mask(sample,bpe,words,limit):
    spans=bpe.tokenizer.pre_tokenizer.pre_tokenize_str(sample['normalized']);mask=[]
    for start,end in sample['offsets'][1:33]:
        match=next((word for word,(left,right) in spans if left<=start and end<=right and right>left),None)
        mask.append(bool(match and len(match)>1 and match.isalpha() and words[match]<=limit))
    return mask


def packed_plan(root,cfg,records,validation,seed,arm,regime,bpe):
    selected_seed=0 if arm=='control' else seed
    packed=[];sources=[];separators=[];bounds=[]
    for items in itertools.zip_longest(*(records[source] for source in cfg['sources'])):
        for record in items:
            if record is None:continue
            token_ids=record['ids'][selected_seed];start=len(packed);packed.extend(token_ids+[bpe.separator]);end=len(packed)
            sources.extend([cfg['sources'].index(record['source'])]*(end-start));separators.extend([0]*len(token_ids)+[1])
            bounds.append(dict(start=start,end=end,source=record['source'],raw_bytes=record['raw_bytes'],normalized_bytes=record['normalized_bytes']))
    total_tokens=len(packed); max_steps=math.ceil((total_tokens-1)/(cfg['batch']*cfg['context']))
    steps=max_steps if regime=='equal_bytes' else cfg['equal_target_steps'];targets=steps*cfg['batch']*cfg['context']
    if regime=='equal_targets' and targets+1>total_tokens:raise ValueError('Insufficient tokens for equal-target plan')
    padding=max(0,targets+1-total_tokens);packed.extend([bpe.separator]*padding);sources.extend([-1]*padding);separators.extend([0]*padding)
    tensor=torch.tensor(packed[:targets+1],dtype=torch.int64)
    windows=torch.stack([tensor[i:i+33] for i in range(0,targets,32)]).reshape(steps,cfg['batch'],33)
    file=root/f'plan-{regime}-{seed}-{arm}.safetensors';save_file({'train':windows,'validation':validation},file);os.chmod(file,0o600)
    exposure={};target_source=Counter(sources[1:targets+1])
    for index,source in enumerate(cfg['sources']):
        complete=[r for r in bounds if r['source']==source and r['end']<=targets+1]
        partial=[r for r in bounds if r['source']==source and r['start']<targets+1<r['end']]
        exposure[source]=dict(targets=target_source[index],full_documents=len(complete),partial_documents=len(partial),
            raw_bytes_lower=sum(r['raw_bytes'] for r in complete),raw_bytes_upper=sum(r['raw_bytes'] for r in complete+partial),
            normalized_bytes_lower=sum(r['normalized_bytes'] for r in complete),normalized_bytes_upper=sum(r['normalized_bytes'] for r in complete+partial))
    return dict(sha256=digest(file),steps=steps,supervised_targets=targets,original_tokens=total_tokens,
                padding_targets=target_source[-1],separator_targets=sum(separators[1:targets+1]),exposure=exposure)


def prepare(root,cfg):
    if root.exists() or root.is_symlink() or not root.resolve().is_relative_to(Path('runs').resolve()):raise ValueError('Choose a fresh local run folder')
    data=source_files();bpe=SeededBPE();samples,heldout,heldout_spans,discarded=select_heldout(data,bpe,cfg)
    historical,screen=language_screen();banned=historical|heldout_spans
    records,encoding,counts,words=select_training(data,bpe,cfg,heldout,banned)
    root.mkdir(mode=0o700,parents=True)
    eval_info={}
    for split in ('validation','test'):
        selected=[r for source in cfg['sources'] for r in samples[split][source]]
        ids=torch.tensor([r['ids'] for r in selected],dtype=torch.int64)
        save_file({'ids':ids},root/f'{split}.safetensors');os.chmod(root/f'{split}.safetensors',0o600)
        info=[dict(source=source,normalized_bytes=r['normalized_bytes'],rare_mask=rare_mask(r,bpe,words,cfg['rare_word_max_training_count']),
                   unknown_targets=sum(x==bpe.unknown for x in r['ids'][1:])) for source in cfg['sources'] for r in samples[split][source]]
        if not any(any(r['rare_mask']) for r in info):raise ValueError('No rare-word target positions')
        write(root/f'{split}-info.json',info);os.chmod(root/f'{split}-info.json',0o600)
        eval_info[split]=dict(sha256=digest(root/f'{split}.safetensors'),info_sha256=digest(root/f'{split}-info.json'),
            rows=len(selected),normalized_bytes=sum(r['normalized_bytes'] for r in info),rare_targets=sum(sum(r['rare_mask']) for r in info),
            unknown_targets=sum(r['unknown_targets'] for r in info))
    test=load_file(root/'test.safetensors')['ids'];save_file({'ids':test[:,:cfg['prompt_tokens']].contiguous()},root/'prompts.safetensors');os.chmod(root/'prompts.safetensors',0o600)
    val=load_file(root/'validation.safetensors')['ids'];plans={}
    for regime in ('equal_targets','equal_bytes'):
        for seed in cfg['segmentation_seeds']:
            for arm in ('control','dropout'):
                plans[f'{regime}-{seed}-{arm}']=packed_plan(root,cfg,records,val,seed,arm,regime,bpe)
    for seed in cfg['segmentation_seeds']:
        left=plans[f'equal_bytes-{seed}-control'];right=plans[f'equal_bytes-{seed}-dropout']
        for source in cfg['sources']:
            for metric in ('raw_bytes_lower','raw_bytes_upper','normalized_bytes_lower','normalized_bytes_upper'):
                if left['exposure'][source][metric]!=right['exposure'][source][metric]:raise ValueError('Equal-text plans contain different selected bytes')
    (root/'encoding.jsonl').write_text(''.join(json.dumps(x,allow_nan=False,separators=(',',':'))+'\n' for x in encoding))
    old=json.loads((PRIOR/'metadata.json').read_text());models={}
    for family in cfg['families']:
        target=root/f'{family}-config.json';target.write_bytes((PRIOR/f'{family}-config.json').read_bytes());model=old['models'][family]
        parent=Path('runs')/model['parent']/'weights.safetensors'
        if digest(target)!=model['config_sha256'] or digest(parent)!=model['parent_sha256']:raise ValueError('Parent changed')
        models[family]=model
    archives={}
    for source in cfg['sources']:
        archives[source]={}
        for split in ('train','valid'):
            entry=data[source][split]
            if entry: archives[source][split]=dict(file=entry[0].name,sha256=entry[1]['sha256'],repo=entry[1]['source']['repo'],revision=entry[1]['source']['revision'])
    binary=Path('rust/target/debug/transformer-forge')
    meta=dict(settings=cfg,plans=plans,models=models,archives=archives,training_selection=counts,holdout_discarded=discarded,
        holdout_screen=screen,heldout_span_count=len(heldout_spans),evaluation=eval_info,prompts_sha256=digest(root/'prompts.safetensors'),
        encoding_sha256=digest(root/'encoding.jsonl'),training_word_types=len(words),rust_binary=digest(binary),
        processor=old['processor'],system=platform.system(),machine=platform.machine(),python=platform.python_version(),torch=str(torch.__version__),
        rust=subprocess.check_output(['rustc','--version'],text=True).strip(),sources={p:digest(Path(p)) for p in SOURCES},
        git_revision=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip())
    write(root/'metadata.json',meta)
    print('Prepared',len(plans),'shared BPE plans,',len(encoding),'encoding observations and',len(heldout_spans),'new held-out spans',flush=True)
    for key,value in plans.items():print(key,'steps',value['steps'],'padding targets',value['padding_targets'],flush=True)


def check_sources(meta):
    if digest(Path('rust/target/debug/transformer-forge'))!=meta['rust_binary'] or any(digest(Path(p))!=h for p,h in meta['sources'].items()):raise ValueError('Source or Rust binary changed')


def train(root):
    meta=json.loads((root/'metadata.json').read_text());cfg=meta['settings'];check_sources(meta)
    for regime in ('equal_targets','equal_bytes'):
        for seed in cfg['segmentation_seeds']:
            for family in cfg['families']:
                for arm in ('control','dropout'):
                    plan_key=f'{regime}-{seed}-{arm}';plan=root/f'plan-{plan_key}.safetensors'; spec=meta['plans'][plan_key]
                    if digest(plan)!=spec['sha256']:raise ValueError('Plan changed')
                    engines=['python','rust']
                    if (seed+cfg['families'].index(family)+(arm=='dropout')+(regime=='equal_bytes'))%2:engines.reverse()
                    for engine in engines:
                        key=f'{family}-{seed}-{regime}-{arm}-{engine}';out=root/key;phase=root/(key+'-train.json');log=root/(key+'-train.log')
                        if phase.exists():
                            previous=json.loads(phase.read_text())
                            if digest(out/'weights.safetensors')!=previous['weights_sha256'] or digest(out/'metrics.jsonl')!=previous['metrics_sha256']:raise ValueError('Completed training changed')
                            continue
                        if out.exists() or log.exists():raise FileExistsError('Preserve partial training: '+key)
                        parent=Path('runs')/meta['models'][family]['parent']/'weights.safetensors'
                        if digest(parent)!=meta['models'][family]['parent_sha256'] or digest(root/f'{family}-config.json')!=meta['models'][family]['config_sha256']:raise ValueError('Parent or config changed')
                        cmd=[sys.executable,'-m','gpt.train'] if engine=='python' else ['rust/target/debug/transformer-forge']
                        cmd+=['--config',str(root/f'{family}-config.json'),'--weights',str(parent),'--device',cfg['device'],'--threads',str(cfg['threads']),'--seed',str(seed)]
                        if engine=='rust':cmd.append('train')
                        cmd+=['--batch-plan',str(plan),'--step-seed',str(seed),'--steps',str(spec['steps']),'--micro-batch',str(cfg['batch']),'--metrics','--eval-every',str(cfg['eval_every']),'--eval-windows','64','--output',str(out)]
                        print('Training',key,'steps',spec['steps'],flush=True);result=launch(cmd,log)
                        result.update(weights_sha256=digest(out/'weights.safetensors'),metrics_sha256=digest(out/'metrics.jsonl'),plan_sha256=digest(plan));write(phase,result)
    print('Completed 32 training workers',flush=True)


def collect_worker(root,meta,key,family,weight,condition,engine):
    cfg=meta['settings'];phase=root/(key+'.json');log=root/(key+'.jsonl')
    if phase.exists():
        if digest(log)!=json.loads(phase.read_text())['sha256']:raise ValueError('Completed evaluation changed')
        return
    if log.exists():raise FileExistsError('Preserve partial evaluation: '+key)
    if condition in ('validation','score'):
        cmd=[sys.executable,'-m','gpt.score_windows'] if engine=='python' else ['rust/target/debug/transformer-forge']
    else: cmd=[sys.executable,'-m','gpt.measure'] if engine=='python' else ['rust/target/debug/transformer-forge']
    cmd+=['--config',str(root/f'{family}-config.json'),'--weights',str(weight),'--threads','1']
    if engine=='rust':cmd+=['--device','cpu','score' if condition in ('validation','score') else 'bench']
    if condition in ('validation','score'):
        cmd+=['--input',str(root/('validation.safetensors' if condition=='validation' else 'test.safetensors')),'--batch','8','--warmup-rows','8']
    else:
        cmd+=['--input',str(root/'prompts.safetensors'),'--batch','8','--greedy','--kv-cache','--cpu-clock','--generate',str(cfg['generated_tokens'])]
    print('Evaluating',key,flush=True);result=launch(cmd,log);write(phase,{**result,'sha256':digest(log)})


def validation(root):
    meta=json.loads((root/'metadata.json').read_text());cfg=meta['settings'];check_sources(meta)
    if digest(root/'validation.safetensors')!=meta['evaluation']['validation']['sha256']:raise ValueError('Validation changed')
    for family in cfg['families']:
        for seed in cfg['segmentation_seeds']:
            for trainer in ('python','rust'):
                name=f'{family}-{seed}-equal_targets-dropout-{trainer}';weight=root/name/'weights.safetensors'
                if digest(weight)!=json.loads((root/(name+'-train.json')).read_text())['weights_sha256']:raise ValueError('Candidate changed')
                for engine in ('python','rust'):collect_worker(root,meta,f'{name}-validation-{engine}',family,weight,'validation',engine)
    result={};selected={}
    for family in cfg['families']:
        choice={}
        for seed in cfg['segmentation_seeds']:
            vals=[]
            for trainer in ('python','rust'):
                for engine in ('python','rust'):
                    key=f'{family}-{seed}-equal_targets-dropout-{trainer}-validation-{engine}'
                    lines=[json.loads(x) for x in (root/(key+'.jsonl')).read_text().splitlines()];rows=[x for x in lines if not x['warmup']]
                    if len(rows)!=8 or any(x['rows']!=8 or len(x['losses'])!=256 for x in rows):raise ValueError('Incomplete validation scoring')
                    source_means=[mean(value for r in rows[i:i+4] for value in r['losses']) for i in (0,4)]
                    result[key]=dict(loss=mean(source_means),sources=dict(zip(cfg['sources'],source_means,strict=True)),log_sha256=digest(root/(key+'.jsonl')))
                    vals.append(result[key]['loss'])
            choice[str(seed)]=mean(vals)
        best=min(cfg['segmentation_seeds'],key=lambda s:(choice[str(s)],s));selected[family]=dict(seed=best,candidate_loss=choice)
    file=root/'validation-summary.json'
    if file.exists():raise FileExistsError('Preserve original selection')
    write(file,dict(results=result,selected=selected,criterion='Lowest equal-source validation loss for equal-target dropout, averaged over both trainers and inference runtimes; ties choose lower seed.'))
    print('Validation-selected seeds:',{k:v['seed'] for k,v in selected.items()},flush=True)


def evaluate(root):
    meta=json.loads((root/'metadata.json').read_text());cfg=meta['settings'];check_sources(meta)
    if not (root/'validation-summary.json').exists():raise ValueError('Select validation checkpoint before scoring test')
    if digest(root/'test.safetensors')!=meta['evaluation']['test']['sha256'] or digest(root/'prompts.safetensors')!=meta['prompts_sha256']:raise ValueError('Test inputs changed')
    old=json.loads((PRIOR/'validation-summary.json').read_text());models=[]
    for family in cfg['families']:
        parent=Path('runs')/meta['models'][family]['parent']/'weights.safetensors'
        if digest(parent)!=meta['models'][family]['parent_sha256']:raise ValueError('Parent changed')
        models.append((family+'-parent',family,parent))
        previous_seed=old['selected'][family]['seed']
        for trainer in ('python','rust'):
            name=f'{family}-{previous_seed}-mixed-{trainer}';weight=PRIOR/name/'weights.safetensors'
            if digest(weight)!=json.loads((PRIOR/(name+'-train.json')).read_text())['weights_sha256']:raise ValueError('Previous weights changed')
            models.append((f'{family}-previous-{trainer}',family,weight))
        for seed in cfg['segmentation_seeds']:
            for regime in ('equal_targets','equal_bytes'):
                for arm in ('control','dropout'):
                    for trainer in ('python','rust'):
                        name=f'{family}-{seed}-{regime}-{arm}-{trainer}';weight=root/name/'weights.safetensors'
                        if digest(weight)!=json.loads((root/(name+'-train.json')).read_text())['weights_sha256']:raise ValueError('Checkpoint changed')
                        models.append((name,family,weight))
    for label,family,weight in models:
        for condition in ('score','generate'):
            for engine in ('python','rust'):collect_worker(root,meta,f'{label}-{condition}-{engine}',family,weight,condition,engine)
    print('Completed',len(models)*4,'scoring and generation workers',flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,default=Path('runs/bpe-001'));p.add_argument('--mode',choices=('prepare','train','validation','evaluate'),required=True);a=p.parse_args()
    if a.mode=='prepare':prepare(a.output,json.loads(CONFIG.read_text()))
    elif a.mode=='train':train(a.output)
    elif a.mode=='validation':validation(a.output)
    else:evaluate(a.output)

if __name__=='__main__':main()
