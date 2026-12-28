import unittest
from gpt.curriculum_study import gate, stage_difficulty

class CurriculumPolicyTest(unittest.TestCase):
    def test_fixed_and_shuffled_schedules(self):
        self.assertEqual([stage_difficulty("fixed", i, False) for i in range(4)], ["easy", "easy", "balanced", "balanced"])
        self.assertEqual([stage_difficulty("shuffled", i, False) for i in range(4)], ["balanced"] * 4)

    def test_gate_requires_agreement(self):
        self.assertFalse(gate([4.7,4.8],4.6))
        self.assertTrue(gate([4.59,4.6],4.6))
        with self.assertRaises(ValueError): gate([4.59,4.61],4.6)
        self.assertEqual(stage_difficulty("adaptive",1,True), "balanced")
        self.assertEqual(stage_difficulty("adaptive",1,False), "easy")

if __name__ == "__main__": unittest.main()
