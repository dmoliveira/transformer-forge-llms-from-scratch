"""Replay BPE input selection and preserve private document provenance."""
import argparse
import hashlib
import json
import tempfile
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file

from .benchmark import digest, write
from .bpe_dropout import SeededBPE
from .bpe_study import packed_plan, rare_mask, select_heldout, select_training, source_files
from .rehearsal_study import language_screen
from .tokenizer import SHA256, REVISION


def replay(root):
    meta=json.loads((root/'metadata.json').read_text());cfg=meta['settings'];data=source_files()
    if digest(Path('datasets/tokenizer.json'))!=SHA256:raise ValueError('Pinned tokenizer checksum changed')
    bpe=SeededBPE()
    samples,heldout,new_spans,discarded=select_heldout(data,bpe,cfg);historical,_=language_screen()
    records,_,counts,words=select_training(data,bpe,cfg,heldout,historical|new_spans)
    if counts!=meta['training_selection'] or discarded!=meta['holdout_discarded']:raise ValueError('Selection counts changed')
    out={'tokenizer_sha256':SHA256,'tokenizer_revision':REVISION,'training':{},'validation':{},'test':{}}
    for source in cfg['sources']:
        out['training'][source]=[dict(position=r['position'],document_sha256=r['doc_hash'],raw_bytes=r['raw_bytes'],normalized_bytes=r['normalized_bytes'],
            segmentation_sha256={str(seed):hashlib.sha256(np.asarray(ids,dtype='<u2').tobytes()).hexdigest() for seed,ids in r['ids'].items()}) for r in records[source]]
    for split in ('validation','test'):
        selected=[r for source in cfg['sources'] for r in samples[split][source]]
        if not torch.equal(torch.tensor([r['ids'] for r in selected],dtype=torch.int64),load_file(root/f'{split}.safetensors')['ids']):raise ValueError('Replayed held-out windows differ')
        prior=json.loads((root/f'{split}-info.json').read_text())
        if [rare_mask(r,bpe,words,cfg['rare_word_max_training_count']) for r in selected] != [r['rare_mask'] for r in prior]:raise ValueError('Rare-word labels differ')
        for source in cfg['sources']:
            out[split][source]=[dict(position=r['position'],document_sha256=r['doc_hash'],normalized_bytes=r['normalized_bytes']) for r in samples[split][source]]
    val=load_file(root/'validation.safetensors')['ids']
    with tempfile.TemporaryDirectory(dir=root,prefix='.replay-') as name:
        dest=Path(name)
        for regime in ('equal_targets','equal_bytes'):
            for seed in cfg['segmentation_seeds']:
                for arm in ('control','dropout'):
                    key=f'{regime}-{seed}-{arm}';actual=packed_plan(dest,cfg,records,val,seed,arm,regime,bpe)
                    if actual!=meta['plans'][key] or digest(dest/f'plan-{key}.safetensors')!=meta['plans'][key]['sha256']:raise ValueError('Replayed plan differs: '+key)
    destination=root/'provenance.json'
    if destination.exists():raise FileExistsError('Keep existing provenance')
    write(destination,out);destination.chmod(0o600)
    print('Replayed all 8 plans, held-out windows and rare-word labels; preserved private document positions and checksums:',digest(destination))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,default=Path('runs/bpe-001'));a=p.parse_args();replay(a.output)
