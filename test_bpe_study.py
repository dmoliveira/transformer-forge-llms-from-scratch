import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch
from safetensors.torch import load_file

from gpt.bpe_study import excerpt, packed_plan


class BpeBudgetTest(unittest.TestCase):
    def test_utf8_excerpt_never_splits_a_character(self):
        self.assertEqual(excerpt('aébc', 2), 'a')
        self.assertEqual(excerpt('aébc', 3), 'aé')

    def test_same_bytes_and_fixed_targets_are_both_recorded(self):
        cfg=dict(sources=['stories','wiki'],batch=8,context=32,equal_target_steps=1)
        records={}
        for source in cfg['sources']:
            records[source]=[dict(source=source,ids={0:[2]*160,73:[3]*240},raw_bytes=300,normalized_bytes=290) for _ in range(2)]
        validation=torch.zeros((64,33),dtype=torch.int64)
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);bpe=SimpleNamespace(separator=1)
            full=[packed_plan(root,cfg,records,validation,73,arm,'equal_bytes',bpe) for arm in ('control','dropout')]
            fixed=[packed_plan(root,cfg,records,validation,73,arm,'equal_targets',bpe) for arm in ('control','dropout')]
            for source in cfg['sources']:
                self.assertEqual(full[0]['exposure'][source]['raw_bytes_lower'],600)
                self.assertEqual(full[1]['exposure'][source]['raw_bytes_upper'],600)
            self.assertGreater(full[1]['supervised_targets'],full[0]['supervised_targets'])
            self.assertEqual([r['supervised_targets'] for r in fixed],[256,256])
            self.assertTrue(all(r['padding_targets']<=255 for r in full))
            self.assertEqual(load_file(root/'plan-equal_targets-73-dropout.safetensors')['train'].shape,(1,8,33))

if __name__ == '__main__': unittest.main()
