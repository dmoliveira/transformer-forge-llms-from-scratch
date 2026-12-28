import math
import unittest

from gpt.bpe_report import aggregate, population


class BpeMetricsTest(unittest.TestCase):
    def test_byte_and_rare_metrics_use_their_own_denominators(self):
        rows=[dict(tokens=2,bytes=3,rare_tokens=1,nll=math.log(2)*3,rare_nll=math.log(2),top1=1,top5=2,rare_top1=1,rare_top5=1),
              dict(tokens=2,bytes=5,rare_tokens=1,nll=math.log(2)*5,rare_nll=math.log(2)*2,top1=0,top5=1,rare_top1=0,rare_top5=1)]
        result=aggregate(rows)
        self.assertEqual(result['windows'],2)
        self.assertAlmostEqual(result['bits_per_normalized_byte'],1)
        self.assertAlmostEqual(result['loss'],math.log(2)*2)
        self.assertEqual(result['top1'],25)
        self.assertEqual(result['top5'],75)
        self.assertAlmostEqual(result['rare_loss'],1.5*math.log(2))
        self.assertEqual(result['rare_top1'],50)
        self.assertEqual(result['rare_top5'],100)

    def test_equal_source_does_not_weight_larger_sources_more(self):
        a=dict(source='a',tokens=2,bytes=2,rare_tokens=1,nll=2,rare_nll=1,top1=1,top5=1,rare_top1=1,rare_top5=1)
        b=dict(source='b',tokens=4,bytes=4,rare_tokens=1,nll=12,rare_nll=3,top1=2,top5=2,rare_top1=0,rare_top5=1)
        result=population([a,b],['a','b'])
        self.assertAlmostEqual(result['aggregate']['loss'],14/6)
        self.assertAlmostEqual(result['equal_source']['loss'],2)
        self.assertEqual(result['equal_source']['rare_tokens'],2)

    def test_no_rare_positions_are_unavailable(self):
        result=aggregate([dict(tokens=1,bytes=1,rare_tokens=0,nll=1,rare_nll=0,top1=0,top5=0,rare_top1=0,rare_top5=0)])
        self.assertIsNone(result['rare_loss'])
        self.assertIsNone(result['rare_top1'])

if __name__=='__main__':unittest.main()
