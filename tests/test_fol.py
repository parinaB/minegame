"""Comprehensive unit tests for Phase 2: First-Order Logic (FOL) Engine.

Tests:
1. Constants and Variables (representation, equality, hashing).
2. Successful and Failed Unification.
3. Occurs-Check (circular term detection).
4. Forward Chaining (FOL-FC-Ask).
5. Backward Chaining (FOL-BC-Ask).
6. Multiple Rule Applications (chained inferences).
7. Recursive Rules & Duplicate Prevention (cycle avoidance).
8. Proof Generation (ProofStep hierarchy, substitutions, rule tracking).
9. Knowledge Conversion from Phase 1 PropositionalKB.
"""

import unittest
from core.fol import (
    FOLKnowledgeBase,
    Predicate,
    Variable,
    Constant,
    Rule,
    ProofStep,
    unify,
    subst,
    occurs_check,
)
from core.kb import PropositionalKB
from core.proof import ProofEngine


class TestFOLEnginePhase2(unittest.TestCase):
    # ------------------------------------------------------------------
    # 1. Constants and Variables
    # ------------------------------------------------------------------
    def test_constants_and_variables(self):
        """Tests term representations, hashing, and equality."""
        x = Variable("?x")
        x2 = Variable("x")  # Automatically prefixes '?'
        self.assertEqual(x, x2)
        self.assertEqual(hash(x), hash(x2))
        self.assertEqual(repr(x), "?x")

        c1 = Constant((1, 2))
        c2 = Constant((1, 2))
        c3 = Constant("STRONG")
        self.assertEqual(c1, c2)
        self.assertEqual(c1, (1, 2))
        self.assertNotEqual(c1, c3)
        self.assertEqual(repr(c1), "(1, 2)")
        self.assertEqual(repr(c3), "STRONG")

    # ------------------------------------------------------------------
    # 2. Unification: Success and Failure
    # ------------------------------------------------------------------
    def test_unification_success(self):
        """Tests successful MGU derivations for terms and predicates."""
        x = Variable("?x")
        y = Variable("?y")
        c = Constant((3, 3))

        # Variable with Constant
        theta1 = unify(x, c)
        self.assertEqual(theta1, {x: c})
        self.assertEqual(subst(theta1, x), c)

        # Variable with Variable
        theta2 = unify(x, y)
        self.assertIn(x, theta2)
        self.assertEqual(theta2[x], y)

        # Identical Ground Predicates
        p1 = Predicate("Safe", (1, 2))
        p2 = Predicate("Safe", (1, 2))
        self.assertEqual(unify(p1, p2), {})

        # Predicate with Variables
        p_var = Predicate("Adjacent", x, y)
        p_ground = Predicate("Adjacent", (1, 1), (1, 2))
        theta_pred = unify(p_var, p_ground)
        self.assertIsNotNone(theta_pred)
        self.assertEqual(subst(theta_pred, p_var), p_ground)

    def test_unification_failure(self):
        """Tests cases where unification must return None."""
        # Different predicate names
        p1 = Predicate("Safe", (1, 2))
        p2 = Predicate("Mine", (1, 2))
        self.assertIsNone(unify(p1, p2))

        # Different predicate arity
        p3 = Predicate("Signal", (1, 1), "STRONG")
        p4 = Predicate("Signal", (1, 1))
        self.assertIsNone(unify(p3, p4))

        # Different constants
        c1 = Constant((1, 2))
        c2 = Constant((2, 2))
        self.assertIsNone(unify(c1, c2))

    # ------------------------------------------------------------------
    # 3. Occurs-Check
    # ------------------------------------------------------------------
    def test_occurs_check(self):
        """Verifies occurs-check prevents circular substitutions."""
        x = Variable("?x")
        # Direct self-occurrence in compound term f(?x)
        f_x = Predicate("f", x)
        self.assertTrue(occurs_check(x, f_x, {}))
        self.assertIsNone(unify(x, f_x))

        # Nested occurs check in tuple (?x, 1)
        nested = (x, 1)
        self.assertTrue(occurs_check(x, nested, {}))
        self.assertIsNone(unify(x, nested))

    # ------------------------------------------------------------------
    # 4. Forward Chaining (FOL-FC-Ask)
    # ------------------------------------------------------------------
    def test_forward_chaining(self):
        """Rule: Adjacent(?x, ?y) & NoTremor(?x) => Safe(?y)."""
        kb = FOLKnowledgeBase(size=8)
        # Assert sensor fact: NoTremor at (1, 2)
        pos = (1, 2)
        kb.tell(Predicate("NoTremor", pos))

        # Execute forward chaining
        answers = kb.fol_fc_ask(Predicate("Safe", Variable("?cell")))
        proven_cells = [subst(theta, Variable("?cell")).value for theta, _ in answers]

        # Neighbours of (1, 2) are (1, 1), (1, 3), (2, 2)
        self.assertIn((1, 3), proven_cells)
        self.assertIn((2, 2), proven_cells)

        # Check that ProofStep was recorded
        safe_2_2 = Predicate("Safe", (2, 2))
        self.assertIn(safe_2_2, kb.facts)
        proof = kb.proofs[safe_2_2]
        self.assertEqual(proof.rule_name, "NoTremorSafetyRule")
        self.assertIn("NoTremorSafetyRule", proof.format_proof())

    # ------------------------------------------------------------------
    # 5. Backward Chaining (FOL-BC-Ask)
    # ------------------------------------------------------------------
    def test_backward_chaining(self):
        """Tests goal-directed backward reasoning from query."""
        kb = FOLKnowledgeBase(size=8)
        kb.tell(Predicate("NoTremor", (2, 1)))

        # Goal query: Is (3, 1) Safe?
        query = Predicate("Safe", (3, 1))
        answers = kb.fol_bc_ask(query)
        self.assertTrue(len(answers) > 0, "Backward chaining failed to prove Safe((3, 1))")

        theta, proof = answers[0]
        self.assertEqual(proof.fact, query)
        self.assertEqual(proof.rule_name, "NoTremorSafetyRule")

        # Test ask() convenience wrapper
        proved, ask_proof = kb.ask(query)
        self.assertTrue(proved)
        self.assertIsNotNone(ask_proof)

    # ------------------------------------------------------------------
    # 6. Multiple Rule Applications (Chaining)
    # ------------------------------------------------------------------
    def test_multiple_rule_applications(self):
        """Tests deduction through a multi-step chain of rules:
        Rule 1: NoTremor(?x) & Adjacent(?x, ?y) => Safe(?y)
        Rule 2: Safe(?x) & Adjacent(?x, ?y) & Safe(?y) => ClearLink(?x, ?y)
        """
        kb = FOLKnowledgeBase(size=8)
        x = Variable("?x")
        y = Variable("?y")

        # Add Rule 2
        kb.add_rule(
            Rule(
                [Predicate("Safe", x), Predicate("Adjacent", x, y), Predicate("Safe", y)],
                Predicate("ClearLink", x, y),
                name="ClearLinkRule",
            )
        )

        # Tell NoTremor at (1, 2), which derives Safe((2, 2))
        kb.tell(Predicate("NoTremor", (1, 2)))
        kb.forward_chain()

        # Rule 2 should now fire between (1, 2) [safe] and (2, 2) [safe]!
        clear_link = Predicate("ClearLink", (1, 2), (2, 2))
        self.assertIn(clear_link, kb.facts)

        # Backward chaining query for ClearLink
        proved, proof = kb.ask(clear_link)
        self.assertTrue(proved)
        self.assertEqual(proof.rule_name, "ClearLinkRule")

    # ------------------------------------------------------------------
    # 7. Recursive Rules & Duplicate Prevention
    # ------------------------------------------------------------------
    def test_recursive_rules_and_duplicate_prevention(self):
        """Tests transitive recursive rule without infinite loop or duplicates:
        Path(?x, ?y) :- Adjacent(?x, ?y)
        Path(?x, ?z) :- Path(?x, ?y) & Adjacent(?y, ?z)
        """
        kb = FOLKnowledgeBase(size=8)
        x = Variable("?x")
        y = Variable("?y")
        z = Variable("?z")

        # Clear existing rules for this isolated transitive test
        kb.rules = [
            Rule([Predicate("Adjacent", x, y)], Predicate("Path", x, y), name="BaseAdjRule"),
            Rule([Predicate("Adjacent", x, y), Predicate("Path", y, z)], Predicate("Path", x, z), name="TransitivePathRule"),
        ]

        # Query 1-hop path
        path_1_hop = Predicate("Path", (1, 1), (1, 2))
        proved, proof = kb.ask(path_1_hop)
        self.assertTrue(proved)

        # Query 2-hop path via recursive rule
        path_2_hop = Predicate("Path", (1, 1), (1, 3))
        proved2, proof2 = kb.ask(path_2_hop)
        self.assertTrue(proved2)

        # Verify forward chaining terminates without duplicate explosion
        kb.facts.clear()
        kb.facts.add(Predicate("Adjacent", (1, 1), (1, 2)))
        kb.facts.add(Predicate("Adjacent", (1, 2), (1, 3)))
        initial_count = len(kb.facts)
        kb.forward_chain()
        # Should derive Path(1,1, 1,2), Path(1,2, 1,3), Path(1,1, 1,3)
        self.assertIn(Predicate("Path", (1, 1), (1, 3)), kb.facts)
        # Running again does not duplicate facts
        count_after = len(kb.facts)
        kb.forward_chain()
        self.assertEqual(len(kb.facts), count_after)

    # ------------------------------------------------------------------
    # 8. Proof Generation & ProofEngine Integration
    # ------------------------------------------------------------------
    def test_proof_generation_and_trace_integration(self):
        """Verifies hierarchical ProofStep traces integrate with ProofEngine."""
        kb = FOLKnowledgeBase(size=8)
        kb.tell(Predicate("NoTremor", (1, 2)))
        kb.forward_chain()

        safe_fact = Predicate("Safe", (2, 2))
        proof_step = kb.proofs.get(safe_fact)
        self.assertIsNotNone(proof_step)

        formatted = proof_step.format_proof()
        self.assertIn("NoTremorSafetyRule", formatted)
        self.assertIn("Safe((2, 2))", formatted)

        # Integration with ProofEngine
        engine = ProofEngine()
        engine.log_fol_proof(proof_step)
        self.assertTrue(len(engine.entries) > 0)
        self.assertIn("NoTremorSafetyRule", engine.entries[0])

    # ------------------------------------------------------------------
    # 9. Knowledge Conversion from Phase 1 PropositionalKB
    # ------------------------------------------------------------------
    def test_load_from_propositional_kb(self):
        """Tests loading facts from Phase 1 PropositionalKB into FOL."""
        prop_kb = PropositionalKB(size=8)
        # Ingest sensor observations in PropositionalKB
        prop_kb.tell_percept(pos=(1, 2), tremor=False, signal="STRONG")

        fol_kb = FOLKnowledgeBase(size=8)
        fol_kb.load_from_propositional_kb(prop_kb)

        # Verify PropositionalKB safe cells are now FOL facts
        self.assertIn(Predicate("Safe", (1, 1)), fol_kb.facts)
        self.assertIn(Predicate("Safe", (1, 2)), fol_kb.facts)
        self.assertIn(Predicate("Safe", (2, 2)), fol_kb.facts)
        self.assertIn(Predicate("NoTremor", (1, 2)), fol_kb.facts)
        self.assertIn(Predicate("StrongSignal", (1, 2)), fol_kb.facts)

        # Verify forward chaining derived FileCandidates from StrongSignal
        # Adjacent to (1, 2): (1, 1), (1, 3), (2, 2)
        self.assertIn(Predicate("FileCandidate", (1, 3)), fol_kb.facts)


if __name__ == "__main__":
    unittest.main()
