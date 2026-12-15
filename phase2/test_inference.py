"""Small unit tests for the Phase 2 first-order inference engine.
Run from phase2 with: python -m unittest test_inference.py
"""
import unittest
from inference import unify, forward_chain, backward_chain, answer_with_rules
from rules_kb import FACTS, RULES


class InferenceTests(unittest.TestCase):
    def test_unify_variable(self):
        self.assertEqual(unify(("cool_ok", "?x"), ("cool_ok", "fridge1"), {}), {"?x": "fridge1"})

    def test_unify_identical(self):
        self.assertEqual(unify(("cool_ok", "fridge1"), ("cool_ok", "fridge1"), {}), {})

    def test_unify_mismatch(self):
        self.assertIsNone(unify(("cool_ok", "ac1"), ("cool_ok", "fridge1"), {}))

    def test_repeated_variable_mismatch(self):
        self.assertIsNone(unify(("p", "?x", "?x"), ("p", "a", "b"), {}))

    def test_forward_chain_derives_rule(self):
        facts, trace = forward_chain([("not_cooling", "fridge1"), ("appliance", "fridge1")], RULES)
        self.assertIn(("check_user_manual", "fridge1"), facts)
        self.assertTrue(any(item["rule"] == "R06" for item in trace))

    def test_backward_chain_proves_goal(self):
        proofs = backward_chain(("check_user_manual", "fridge1"),
                                [("not_cooling", "fridge1"), ("appliance", "fridge1")], RULES)
        self.assertTrue(proofs)
        self.assertTrue(any("R06" in line for line in proofs[0]["trace"]))

    def test_backward_chain_asks_for_missing_fact(self):
        asked = []
        def ask(fact):
            asked.append(fact)
            return None
        proofs = backward_chain(("call_technician", "washer1"),
                                [("not_starting", "washer1")], RULES, ask=ask)
        self.assertFalse(proofs)
        self.assertIn(("plugged_in", "washer1"), asked)

    def test_answer_with_rules_and_followups(self):
        state = {}
        first = answer_with_rules("My washing machine is not starting", state)
        self.assertIn("plugged in", first["reply"].lower())
        second = answer_with_rules("yes", state)
        self.assertIn("MCB", second["reply"])
        third = answer_with_rules("yes", state)
        self.assertIn("power light", third["reply"].lower())
        fourth = answer_with_rules("yes", state)
        self.assertIn("qualified technician", fourth["reply"])
        self.assertTrue(any("R01" in line for line in fourth["why"]))

    def test_at_least_fifteen_variable_rules(self):
        self.assertGreaterEqual(len(RULES), 15)
        self.assertTrue(all(any(isinstance(term, str) and term.startswith("?")
                                for term in rule.head + tuple(x for fact in rule.body for x in fact))
                            for rule in RULES))


if __name__ == "__main__":
    unittest.main()
