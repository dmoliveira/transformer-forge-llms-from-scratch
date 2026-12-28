"""Export BPE-dropout measurements without texts, token IDs or checkpoints."""
import argparse
import csv
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean

import numpy as np
from safetensors.torch import load_file

from .benchmark import digest, write
from .report import timing
from .rehearsal_study import fingerprints, language_screen
from .tokenizer import SHA256, REVISION, URL


def lines(path): return [json.loads(x) for x in path.read_text().splitlines()]
def hashed(value): return hashlib.sha256(json.dumps(value,separators=(',',':')).encode()).hexdigest()


def aggregate(rows):
    tokens=sum(r['tokens'] for r in rows);byte_count=sum(r['bytes'] for r in rows);rare=sum(r['rare_tokens'] for r in rows)
    nll=sum(r['nll'] for r in rows);rare_nll=sum(r['rare_nll'] for r in rows)
    loss=nll/tokens
    return dict(windows=len(rows),tokens=tokens,normalized_bytes=byte_count,loss=loss,perplexity=math.exp(loss),
        bits_per_normalized_byte=nll/(math.log(2)*byte_count),top1=100*sum(r['top1'] for r in rows)/tokens,
        top5=100*sum(r['top5'] for r in rows)/tokens,rare_tokens=rare,
        rare_loss=rare_nll/rare if rare else None,rare_top1=100*sum(r['rare_top1'] for r in rows)/rare if rare else None,
        rare_top5=100*sum(r['rare_top5'] for r in rows)/rare if rare else None)


def population(values,sources):
    groups={source:aggregate([r for r in values if r['source']==source]) for source in sources}
    pooled=aggregate(values)
    equal=dict(pooled)
    for metric in ('loss','bits_per_normalized_byte','top1','top5','rare_loss','rare_top1','rare_top5'):
        points=[groups[source][metric] for source in sources]
        equal[metric]=mean(points) if all(x is not None for x in points) else None
    equal['perplexity']=math.exp(equal['loss'])
    return dict(sources=groups,aggregate=pooled,equal_source=equal)


def export(root,dest):
    if dest.exists() or dest.is_symlink():raise FileExistsError('Choose a fresh report folder')
    meta=json.loads((root/'metadata.json').read_text());cfg=meta['settings'];selection=json.loads((root/'validation-summary.json').read_text())
    for split in ('test','validation'):
        spec=meta['evaluation'][split]
        if digest(root/f'{split}.safetensors')!=spec['sha256'] or digest(root/f'{split}-info.json')!=spec['info_sha256']:raise ValueError('Held-out inputs changed')
    if digest(root/'prompts.safetensors')!=meta['prompts_sha256'] or digest(root/'encoding.jsonl')!=meta['encoding_sha256']:raise ValueError('Prepared input changed')
    provenance_file=root/'provenance.json'
    if not provenance_file.is_file():raise ValueError('Replay and preserve private document provenance first')
    provenance=json.loads(provenance_file.read_text())
    if digest(Path('datasets/tokenizer.json'))!=SHA256 or provenance.get('tokenizer_sha256')!=SHA256 or provenance.get('tokenizer_revision')!=REVISION:raise ValueError('Pinned tokenizer mismatch')
    meta['tokenizer']=dict(sha256=SHA256,revision=REVISION,url=URL,verification='Verified during post-run replay; original preparation did not separately record the tokenizer file hash.')
    provenance_summary=dict(sha256=digest(provenance_file),replayed_plans=len(meta['plans']),
        document_counts={split:{source:len(provenance[split][source]) for source in cfg['sources']} for split in ('training','validation','test')},
        scope='Document positions, source hashes and per-document segmentation hashes remain private.')
    info=json.loads((root/'test-info.json').read_text());test_ids=load_file(root/'test.safetensors')['ids'];targets=test_ids[:,1:].tolist()
    if len(info)!=128 or len(targets)!=128:raise ValueError('Test bank changed')
    validation_ids=load_file(root/'validation.safetensors')['ids'].numpy();test_array=test_ids.numpy()
    validation_spans=fingerprints(validation_ids);test_spans=fingerprints(test_array)
    historical,_=language_screen();banned=historical|validation_spans|test_spans
    validation_overlap=[bool(fingerprints([row])&historical) for row in validation_ids]
    test_overlap=[bool(fingerprints([row])&historical) for row in test_array]
    screen=dict(match_width_tokens=29,validation_test_shared_spans=len(validation_spans&test_spans),training_matches_by_plan={},
        historical_test_rows=meta['holdout_screen']['test_rows'],validation_historical_overlap_windows=sum(validation_overlap),
        test_historical_overlap_windows=sum(test_overlap),validation_historical_shared_spans=len(validation_spans&historical),
        test_historical_shared_spans=len(test_spans&historical),
        test_historical_overlap_by_source={source:sum(test_overlap[i] for i,r in enumerate(info) if r['source']==source) for source in cfg['sources']},
        sensitivity='Post-hoc exclusion of current test windows with any historical held-out 29-token overlap; the original test and validation selection remain unchanged.',
        limitation='Exact token spans do not establish document-level or pretraining independence.')
    if screen['validation_test_shared_spans']:raise ValueError('Validation/test span overlap')
    for name in meta['plans']:
        windows=load_file(root/f'plan-{name}.safetensors')['train'].numpy().reshape(-1,33)
        if not np.array_equal(windows[:-1,-1],windows[1:,0]):raise ValueError('Packed stream is discontinuous')
        stream=np.concatenate((windows[0],windows[1:,1:].reshape(-1)))
        screen['training_matches_by_plan'][name]=len(fingerprints([stream])&banned)
        if screen['training_matches_by_plan'][name]:raise ValueError('Training/holdout span overlap')
    encoding_rows=lines(root/'encoding.jsonl');encoding={}
    for source in cfg['sources']:
        for seed in [0,*cfg['segmentation_seeds']]:
            subset=[r for r in encoding_rows if r['source']==source and r['seed']==seed]
            if len(subset)!=meta['training_selection'][source]['accepted_documents']:raise ValueError('Encoding observations incomplete')
            wall=sum(r['ms'] for r in subset);cpu=sum(r['cpu_ms'] for r in subset);words=sum(r['words'] for r in subset)
            encoding[f'{source}-{seed}']=dict(source=source,seed=seed,probability=subset[0]['probability'],documents=len(subset),
                raw_bytes=sum(r['raw_bytes'] for r in subset),normalized_bytes=sum(r['normalized_bytes'] for r in subset),
                pieces=sum(r['pieces'] for r in subset),words=words,word_pieces=sum(r['word_pieces'] for r in subset),
                pieces_per_word=sum(r['word_pieces'] for r in subset)/words,unknowns=sum(r['unknowns'] for r in subset),
                wall_ms=wall,cpu_ms=cpu,bytes_per_s=1000*sum(r['raw_bytes'] for r in subset)/wall,
                latency=timing([r['ms'] for r in subset]))
    training={};training_rows=[]
    for family in cfg['families']:
        for seed in cfg['segmentation_seeds']:
            for regime in ('equal_targets','equal_bytes'):
                for arm in ('control','dropout'):
                    plan=meta['plans'][f'{regime}-{seed}-{arm}']
                    if digest(root/f'plan-{regime}-{seed}-{arm}.safetensors')!=plan['sha256']:raise ValueError('Plan changed')
                    for trainer in ('python','rust'):
                        key=f'{family}-{seed}-{regime}-{arm}-{trainer}';phase=json.loads((root/(key+'-train.json')).read_text());log=root/key/'metrics.jsonl'
                        if digest(log)!=phase['metrics_sha256'] or digest(root/key/'weights.safetensors')!=phase['weights_sha256'] or phase['plan_sha256']!=plan['sha256']:raise ValueError('Training artifact changed')
                        records=lines(log);steps=[r for r in records if 'train_loss' in r];valid=[r for r in records if 'val_loss' in r]
                        if [r['step'] for r in steps]!=list(range(1,plan['steps']+1)):raise ValueError('Missing training update')
                        expected=[x for x in range(plan['steps']+1) if x%cfg['eval_every']==0 or x==plan['steps']]
                        if [r['step'] for r in valid]!=expected:raise ValueError('Missing validation observation')
                        for r in records:
                            expected_fields={'step','train_loss','train_ms','lr'} if 'train_loss' in r else {'step','val_loss','validation_ms'}
                            if set(r)!=expected_fields:raise ValueError('Unexpected training fields')
                            training_rows.append(dict(run=key,**r))
                        clocks=timing([r['train_ms'] for r in steps]);training[key]=dict(steps=len(steps),supervised_targets=plan['supervised_targets'],
                            first_train_loss=steps[0]['train_loss'],final_train_loss=steps[-1]['train_loss'],validation=valid,update_latency=clocks,
                            targets_per_s=1000*plan['supervised_targets']/clocks['total_ms'],exposure=plan['exposure'],
                            separator_targets=plan['separator_targets'],padding_targets=plan['padding_targets'],**phase)
    labels=[]
    for family in cfg['families']:
        labels.append(f'{family}-parent');labels.extend(f'{family}-previous-{t}' for t in ('python','rust'))
        for seed in cfg['segmentation_seeds']:
            for regime in ('equal_targets','equal_bytes'):
                for arm in ('control','dropout'):
                    for trainer in ('python','rust'):labels.append(f'{family}-{seed}-{regime}-{arm}-{trainer}')
    scoring={};generation={};score_rows=[];generation_rows=[];observations=[];detail={};generated={}
    for label in labels:
        for engine in ('python','rust'):
            key=f'{label}-score-{engine}';log=root/(key+'.jsonl');phase=json.loads((root/(key+'.json')).read_text())
            if digest(log)!=phase['sha256']:raise ValueError('Scoring log changed')
            all_rows=lines(log);warm=[r for r in all_rows if r['warmup']];batches=[r for r in all_rows if not r['warmup']]
            if len(warm)!=1 or len(batches)!=16 or any(r['rows']!=8 or len(r['losses'])!=256 or len(r['ranks'])!=1280 for r in batches):raise ValueError('Scoring trace shape changed')
            values=[];flags=[];rare_flags=[];first_ids=[]
            for bi,batch in enumerate(batches):
                observations.append(dict(run=key,batch=bi,ms=batch['ms'],cpu_ms=batch['cpu_ms']))
                for offset in range(8):
                    i=bi*8+offset;row_info=info[i];losses=batch['losses'][offset*32:(offset+1)*32];ranks=batch['ranks'][offset*160:(offset+1)*160]
                    truth=targets[i];answers=[ranks[5*j] for j in range(32)];hits=[truth[j] in ranks[j*5:j*5+5] for j in range(32)]
                    correct=[truth[j]==answers[j] for j in range(32)];mask=row_info['rare_mask'];
                    if len(mask)!=32:raise ValueError('Rare-word mask changed')
                    row=dict(run=key,index=i,source=row_info['source'],historical_overlap=test_overlap[i],bytes=row_info['normalized_bytes'],tokens=32,
                        nll=sum(losses),losses=losses,top1=sum(correct),top5=sum(hits),rare_tokens=sum(mask),
                        rare_nll=sum(v for v,m in zip(losses,mask,strict=True) if m),
                        rare_top1=sum(v and m for v,m in zip(correct,mask,strict=True)),rare_top5=sum(v and m for v,m in zip(hits,mask,strict=True)),
                        last_top1=bool(correct[-1]),last_top5=bool(hits[-1]),top1_sha256=hashed(answers),top5_sha256=hashed(ranks))
                    values.append(row);score_rows.append(row);flags.extend(correct);rare_flags.extend(mask);first_ids.extend(answers)
            full=population(values,cfg['sources']);screened=population([r for r in values if not r['historical_overlap']],cfg['sources'])
            scoring[key]=dict(**full,historical_screened=screened,latency=timing([r['ms'] for r in batches]),
                cpu_ms=sum(r['cpu_ms'] for r in batches),tokens_per_s=1000*full['aggregate']['tokens']/sum(r['ms'] for r in batches),warmup_batches=1,**phase)
            detail[key]=dict(flags=flags,rare=rare_flags,top1=first_ids,losses=[x for row in values for x in row['losses']],hashes=[r['top5_sha256'] for r in values])
            key=f'{label}-generate-{engine}';log=root/(key+'.jsonl');phase=json.loads((root/(key+'.json')).read_text())
            if digest(log)!=phase['sha256']:raise ValueError('Generation log changed')
            batches=lines(log)
            if len(batches)!=16:raise ValueError('Generation trace shape changed')
            hashes=[]
            for bi,batch in enumerate(batches):
                if batch['index']!=bi*8 or len(batch['tokens'])!=8 or any(len(ids)!=cfg['generated_tokens'] for ids in batch['tokens']):raise ValueError('Bad generation batch')
                observations.append(dict(run=key,batch=bi,ms=batch['ms'],first_ms=batch['first_ms'],cpu_ms=batch['cpu_ms']))
                for offset,ids in enumerate(batch['tokens']):
                    i=bi*8+offset;value=hashed(ids);hashes.append(value);generation_rows.append(dict(run=key,index=i,source=info[i]['source'],sha256=value))
            generated[key]=hashes
            elapsed=sum(x['ms'] for x in batches);generation[key]=dict(calls=128,input_tokens=128*cfg['prompt_tokens'],
                output_tokens=128*cfg['generated_tokens'],output_tokens_per_s=1000*128*cfg['generated_tokens']/elapsed,
                latency=timing([x['ms'] for x in batches]),first_token=timing([x['first_ms'] for x in batches]),
                cpu_ms=sum(x['cpu_ms'] for x in batches),warmup_batches=3,**phase)
    comparisons={}
    def compare(before,after):
        a=detail[before];b=detail[after]
        if a['rare']!=b['rare'] or len(a['flags'])!=4096:raise ValueError('Matched scoring positions differ')
        def subset(windows):
            indices=[window*32+position for window in windows for position in range(32)]
            return dict(tokens=len(indices),lost_top1=sum(a['flags'][i] and not b['flags'][i] for i in indices),
                gained_top1=sum(not a['flags'][i] and b['flags'][i] for i in indices),
                changed_top1=sum(a['top1'][i]!=b['top1'][i] for i in indices),
                lost_rare_top1=sum(a['flags'][i] and not b['flags'][i] and a['rare'][i] for i in indices),
                gained_rare_top1=sum(not a['flags'][i] and b['flags'][i] and a['rare'][i] for i in indices),
                changed_top5_windows=sum(a['hashes'][i]!=b['hashes'][i] for i in windows),
                max_loss_abs=max(abs(a['losses'][i]-b['losses'][i]) for i in indices))
        result=subset(list(range(128)))
        result['historical_screened']=subset([i for i in range(128) if not test_overlap[i]])
        return result
    for family in cfg['families']:
        for seed in cfg['segmentation_seeds']:
            for regime in ('equal_targets','equal_bytes'):
                for trainer in ('python','rust'):
                    for engine in ('python','rust'):
                        after=f'{family}-{seed}-{regime}-dropout-{trainer}-score-{engine}'
                        for basis,before in [('control',f'{family}-{seed}-{regime}-control-{trainer}-score-{engine}'),('parent',f'{family}-parent-score-{engine}'),('previous',f'{family}-previous-{trainer}-score-{engine}')]:
                            comparisons[f'{after}-vs-{basis}']=compare(before,after)
                    for arm in ('control','dropout'):
                        left=f'{family}-{seed}-{regime}-{arm}-{trainer}-score-python';right=f'{family}-{seed}-{regime}-{arm}-{trainer}-score-rust'
                        comparisons[f'{left}-to-rust']=compare(left,right)
                for engine in ('python','rust'):
                    for arm in ('control','dropout'):
                        left=f'{family}-{seed}-{regime}-{arm}-python-score-{engine}';right=f'{family}-{seed}-{regime}-{arm}-rust-score-{engine}'
                        comparisons[f'{left}-to-rust-trainer']=compare(left,right)
    for key,entry in scoring.items():
        if '-dropout-' not in key:continue
        control=key.replace('-dropout-','-control-');previous='-'.join([key.split('-')[0],'previous',key.split('-')[4],'score',key.split('-')[-1]])
        for population_name in ('full','historical_screened'):
            current=entry if population_name=='full' else entry[population_name]
            baseline=scoring[control] if population_name=='full' else scoring[control][population_name]
            prior=scoring[previous] if population_name=='full' else scoring[previous][population_name]
            current['vs_control_loss']=current['aggregate']['loss']-baseline['aggregate']['loss']
            current['vs_previous_loss']=current['aggregate']['loss']-prior['aggregate']['loss']
            for source in cfg['sources']:
                current['sources'][source]['vs_control_loss']=current['sources'][source]['loss']-baseline['sources'][source]['loss']
                current['sources'][source]['vs_previous_loss']=current['sources'][source]['loss']-prior['sources'][source]['loss']
    generation_comparisons={}
    for family in cfg['families']:
        for seed in cfg['segmentation_seeds']:
            for regime in ('equal_targets','equal_bytes'):
                for trainer in ('python','rust'):
                    for engine in ('python','rust'):
                        after=f'{family}-{seed}-{regime}-dropout-{trainer}-generate-{engine}'
                        for basis,before in [('control',f'{family}-{seed}-{regime}-control-{trainer}-generate-{engine}'),('previous',f'{family}-previous-{trainer}-generate-{engine}')]:
                            generation_comparisons[f'{after}-vs-{basis}']=sum(a!=b for a,b in zip(generated[before],generated[after],strict=True))
    for family in cfg['families']:
        for seed in cfg['segmentation_seeds']:
            for regime in ('equal_targets','equal_bytes'):
                for arm in ('control','dropout'):
                    for trainer in ('python','rust'):
                        left=f'{family}-{seed}-{regime}-{arm}-{trainer}-generate-python';right=f'{family}-{seed}-{regime}-{arm}-{trainer}-generate-rust'
                        generation_comparisons[f'{left}-to-rust']=sum(a!=b for a,b in zip(generated[left],generated[right],strict=True))
                    for engine in ('python','rust'):
                        left=f'{family}-{seed}-{regime}-{arm}-python-generate-{engine}';right=f'{family}-{seed}-{regime}-{arm}-rust-generate-{engine}'
                        generation_comparisons[f'{left}-to-rust-trainer']=sum(a!=b for a,b in zip(generated[left],generated[right],strict=True))
    validations={}
    for key,value in selection['results'].items():
        phase=json.loads((root/(key+'.json')).read_text());log=root/(key+'.jsonl')
        if digest(log)!=value['log_sha256'] or digest(log)!=phase['sha256']:raise ValueError('Validation log changed')
        timed=[r for r in lines(log) if not r['warmup']]
        validations[key]=dict(**value,latency=timing([r['ms'] for r in timed]),cpu_ms=sum(r['cpu_ms'] for r in timed),**phase)
    meta['optimizer']=dict(name='Adam',betas=[0.9,0.999],epsilon=1e-8,gradient_clip_norm=1.0,
        schedule='Linear warmup then cosine decay over the condition\'s total steps',training_process_cpu_s=None)
    result=dict(metadata=meta,screen=screen,provenance=provenance_summary,encoding=encoding,training=training,scoring=scoring,generation=generation,validation=validations,
        selection={'selected':selection['selected'],'criterion':selection['criterion']},comparisons=comparisons,generation_comparisons=generation_comparisons,
        total_training_worker_s=sum(r['wall_s'] for r in training.values()),total_scoring_worker_s=sum(r['wall_s'] for r in scoring.values()),
        total_generation_worker_s=sum(r['wall_s'] for r in generation.values()),total_validation_worker_s=sum(r['wall_s'] for r in validations.values()))
    dest.mkdir(parents=True);write(dest/'report.json',result)
    public_encoding=[{key:value for key,value in row.items() if key!='document'} for row in encoding_rows]
    for filename,rows in [('training.jsonl',training_rows),('encoding.jsonl',public_encoding),('scores.jsonl',score_rows),('outcomes.jsonl',generation_rows),('observations.jsonl',observations)]:
        (dest/filename).write_text(''.join(json.dumps(x,separators=(',',':'),allow_nan=False)+'\n' for x in rows))
    with (dest/'datasets.csv').open('w',newline='') as f:
        fields=['run','population','source','windows','tokens','normalized_bytes','loss','perplexity','bits_per_normalized_byte','top1','top5','rare_tokens','rare_loss','rare_top1','rare_top5','vs_control_loss','vs_previous_loss'];w=csv.DictWriter(f,fieldnames=fields,lineterminator='\n');w.writeheader()
        for key,item in scoring.items():
            for population_name in ('full','historical_screened'):
                current=item if population_name=='full' else item[population_name]
                for source,value in current['sources'].items():w.writerow(dict(run=key,population=population_name,source=source,**value))
    with (dest/'runs.csv').open('w',newline='') as f:
        fields=['run','loss','bits_per_normalized_byte','top1','top5','rare_loss','rare_top1','score_p50_ms','score_p95_ms','score_p99_ms','score_tokens_per_s','score_cpu_s','score_wall_s','score_peak_rss_mib','generation_p50_ms','generation_p95_ms','generation_p99_ms','generation_tokens_per_s','generation_cpu_s','generation_wall_s','generation_peak_rss_mib'];w=csv.DictWriter(f,fieldnames=fields,lineterminator='\n');w.writeheader()
        for key,item in scoring.items():
            gen=generation[key.replace('-score-','-generate-')];a=item['aggregate'];w.writerow(dict(run=key,loss=a['loss'],bits_per_normalized_byte=a['bits_per_normalized_byte'],top1=a['top1'],top5=a['top5'],rare_loss=a['rare_loss'],rare_top1=a['rare_top1'],score_p50_ms=item['latency']['p50'],score_p95_ms=item['latency']['p95'],score_p99_ms=item['latency']['p99'],score_tokens_per_s=item['tokens_per_s'],score_cpu_s=item['cpu_ms']/1000,score_wall_s=item['wall_s'],score_peak_rss_mib=item['peak_rss_mib'],generation_p50_ms=gen['latency']['p50'],generation_p95_ms=gen['latency']['p95'],generation_p99_ms=gen['latency']['p99'],generation_tokens_per_s=gen['output_tokens_per_s'],generation_cpu_s=gen['cpu_ms']/1000,generation_wall_s=gen['wall_s'],generation_peak_rss_mib=gen['peak_rss_mib']))
    print('Exported',len(training),'training,',len(scoring),'scoring,',len(generation),'generation and',len(validations),'validation workers',flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--input',type=Path,default=Path('runs/bpe-001'));p.add_argument('--output',type=Path,required=True);a=p.parse_args();export(a.input,a.output)
