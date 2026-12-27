import unittest

from gpt.proof import describe, ground, holds, lesson, literal, solve


class InferenceTests(unittest.TestCase):
    def test_two_steps_and_variable_binding(self):
        context = (
            "Bob is young. Anne is red. Bob is red. "
            "If someone is red and young then they are quiet. All quiet people are smart."
        )
        known = solve(context)
        self.assertTrue(holds(literal("Bob is smart."), known))
        self.assertEqual(known[literal("Bob is smart.")].level, 2)
        self.assertFalse(holds(literal("Anne is smart"), known))
        self.assertNotIn("Claim:", lesson(context, known))

    def test_negation_reads_lower_strata(self):
        context = (
            "If someone is not red then they are big. If someone is young then they are red. "
            "Bob is young. Anne is green."
        )
        known = solve(context)
        self.assertFalse(holds(literal("Bob is big"), known))
        self.assertTrue(holds(literal("Anne is big"), known))
        self.assertTrue(holds(literal("Anne is not red"), known))
        self.assertNotIn(literal("Anne is not red"), known)
        self.assertIn("no proof of Anne is red", lesson(context, known))

    def test_relations_and_conjunction(self):
        context = (
            "The bald eagle sees the tiger. The tiger visits the cat. The bear is quiet. "
            "If something sees the tiger and the tiger visits the cat then it does not eat the cat."
        )
        known = solve(context)
        result = literal("The bald eagle does not eat the cat.")
        self.assertIn(result, known)
        self.assertEqual(literal(describe(result)), result)
        self.assertNotIn(literal("The bear does not eat the cat."), known)
        self.assertNotIn(literal("The tiger does not eat the cat."), known)

    def test_positive_cycle_does_not_invent_evidence(self):
        rules = "All quiet things are big. All big things are quiet. Erin is red."
        self.assertIsNone(lesson(rules, solve(rules)))
        self.assertFalse(holds(literal("Erin is big"), solve(rules)))

    def test_consistency_checks(self):
        with self.assertRaisesRegex(ValueError, "Cycle"):
            solve("If someone is not quiet then they are quiet. Bob is kind.")
        with self.assertRaisesRegex(ValueError, "Contradictory"):
            solve("Anne is smart. Anne is not smart.")
        with self.assertRaises(ValueError):
            list(ground("Unsupported language goes here."))

    def test_blocked_negative_cycle(self):
        context = "If someone is not smart and green then they are smart. Bob is quiet."
        self.assertFalse(holds(literal("Bob is smart"), solve(context)))

    def test_attribute_list(self):
        known = solve("Blue, young things are nice. The lion is blue. The lion is young.")
        self.assertTrue(holds(literal("The lion is nice."), known))
