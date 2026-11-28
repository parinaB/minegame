"""Unit tests for Phase 1: Propositional Logic Knowledge Base & Inference Rules.

Tests cover:
1. 8x8 Grid representation & boundary checks.
2. Knowledge Base storage & tracking (visited, safe, mines, observations, file locations).
3. Base clearance guarantees at MP (1,1), (1,2), (2,1).
4. Mine and file mutual exclusion constraint.
5. Forward inference on No-Tremor observations.
6. Forward inference on Tremor disambiguation (single unconfirmed neighbour).
7. Reverse inference (DPLL refutation) on multi-tremor intersections.
8. File signal constraints (STRONG, WEAK, NONE) and candidate intersections.
9. Human-readable proof trace verification for all deductions.
"""

import unittest
from sim import SIZE, MP, neighbours, manhattan
from core.kb import PropositionalKB, Literal


class TestPropositionalKBPhase1(unittest.TestCase):
    def setUp(self):
        self.kb = PropositionalKB(size=8)

    # ------------------------------------------------------------------
    # 1. Grid Representation & State Storage
    # ------------------------------------------------------------------
    def test_grid_initial_state(self):
        """Verifies initial KB state conforms to mission specification."""
        self.assertEqual(self.kb.size, 8)
        # Visited should initially be empty
        self.assertEqual(len(self.kb.get_visited_cells()), 0)
        # Base clearance cells must be proven safe: (1,1), (1,2), (2,1)
        safe = self.kb.get_proven_safe_cells()
        self.assertIn((1, 1), safe)
        self.assertIn((1, 2), safe)
        self.assertIn((2, 1), safe)
        # No mines proven initially
        self.assertEqual(len(self.kb.get_proven_mine_cells()), 0)
        # File locations should exclude base clearance (64 - 3 = 61 cells)
        file_locs = self.kb.get_possible_file_locations()
        self.assertEqual(len(file_locs), 61)
        self.assertNotIn((1, 1), file_locs)
        self.assertNotIn((1, 2), file_locs)
        self.assertNotIn((2, 1), file_locs)

    def test_boundary_handling(self):
        """Verifies strict adherence to 8x8 boundaries."""
        # Corners have exactly 2 neighbours
        self.assertEqual(len(neighbours((1, 1))), 2)
        self.assertEqual(len(neighbours((8, 8))), 2)
        self.assertEqual(len(neighbours((1, 8))), 2)
        self.assertEqual(len(neighbours((8, 1))), 2)

        # Edges have exactly 3 neighbours
        self.assertEqual(len(neighbours((1, 4))), 3)
        self.assertEqual(len(neighbours((4, 1))), 3)

        # Center cells have exactly 4 neighbours
        self.assertEqual(len(neighbours((4, 4))), 4)

    # ------------------------------------------------------------------
    # 2. Mine & File Mutual Exclusion Constraint
    # ------------------------------------------------------------------
    def test_mine_file_mutual_exclusion(self):
        """Verifies a cell cannot contain both a mine and the classified file."""
        # If cell (5, 5) is proven to contain a mine, file cannot be at (5, 5)
        self.kb.tell_fact(self.kb.mine_sym(5, 5), is_true=True)
        self.kb.forward_infer()
        # Querying whether F_5_5 is False via reverse inference
        is_file_false = self.kb.ask(Literal(self.kb.file_sym(5, 5), positive=False))
        self.assertTrue(is_file_false)

    # ------------------------------------------------------------------
    # 3. Forward Inference: Tremor Rules
    # ------------------------------------------------------------------
    def test_forward_inference_no_tremor(self):
        """Rule: ~Tremor(r, c) => AND_{n in Neighbours} Safe(n)."""
        # Agent visits (1, 2) and observes Tremor=False
        self.kb.tell_percept(pos=(1, 2), tremor=False, signal="NONE")
        # Neighbours of (1, 2) are (1, 1), (1, 3), (2, 2)
        self.assertTrue(self.kb.is_safe(1, 3))
        self.assertTrue(self.kb.is_safe(2, 2))
        self.assertIn((1, 3), self.kb.get_proven_safe_cells())
        self.assertIn((2, 2), self.kb.get_proven_safe_cells())

        # Check proof trace exists and explains the deduction
        proof = self.kb.get_proof((1, 3), is_safe=True)
        self.assertIn("SAFE", proof)
        self.assertIn("Tremor=False", proof)

    def test_forward_inference_tremor_disambiguation(self):
        """Rule: Tremor(pos) and all neighbours except one are safe => last is MINE."""
        # Setup: Cell (1, 2) has neighbours (1, 1), (1, 3), (2, 2)
        # (1, 1) is safe by base clearance.
        # Suppose agent at (2, 1) observes Tremor=False, which proves (2, 2) safe:
        self.kb.tell_percept(pos=(2, 1), tremor=False, signal="NONE")
        self.assertTrue(self.kb.is_safe(2, 2))

        # Now agent at (1, 2) observes Tremor=True:
        # Since (1, 1) and (2, 2) are safe, (1, 3) MUST be a mine!
        self.kb.tell_percept(pos=(1, 2), tremor=True, signal="NONE")
        self.assertTrue(self.kb.is_mine(1, 3))
        self.assertFalse(self.kb.is_safe(1, 3))
        self.assertIn((1, 3), self.kb.get_proven_mine_cells())

        # Check proof trace
        proof = self.kb.get_proof((1, 3), is_safe=False)
        self.assertIn("MINE", proof)

    # ------------------------------------------------------------------
    # 4. Reverse Inference: DPLL Refutation & Multi-Tremor Interactions
    # ------------------------------------------------------------------
    def test_reverse_inference_dpll_refutation(self):
        """Verifies DPLL proves facts by refutation across intersecting tremors."""
        # Scenario:
        # Agent at (3, 3) observes Tremor=True (neighbours: (2,3), (4,3), (3,2), (3,4))
        self.kb.tell_percept(pos=(3, 3), tremor=True, signal="NONE")

        # Neighbours (2, 3), (4, 3), (3, 2) are subsequently proven safe by separate observations
        self.kb.tell_fact(self.kb.mine_sym(2, 3), is_true=False)
        self.kb.tell_fact(self.kb.mine_sym(4, 3), is_true=False)
        self.kb.tell_fact(self.kb.mine_sym(3, 2), is_true=False)

        # Reverse query ask_mine(3, 4) should return True via DPLL
        self.assertTrue(self.kb.ask_mine(3, 4))
        # Reverse query ask_safe(3, 4) should return False
        self.assertFalse(self.kb.ask_safe(3, 4))

        # Proof trace for DPLL refutation
        proof = self.kb.get_proof((3, 4), is_safe=False)
        self.assertTrue(len(proof) > 0)

    # ------------------------------------------------------------------
    # 5. File Signal Constraints & Geolocation
    # ------------------------------------------------------------------
    def test_signal_strong_filtering(self):
        """Rule: STRONG signal isolates candidates to Manhattan distance 1."""
        self.kb.tell_percept(pos=(4, 4), tremor=False, signal="STRONG")
        # Manhattan distance 1 from (4, 4): (3, 4), (5, 4), (4, 3), (4, 5)
        expected = {(3, 4), (5, 4), (4, 3), (4, 5)}
        self.assertEqual(self.kb.get_possible_file_locations(), expected)

    def test_signal_weak_filtering(self):
        """Rule: WEAK signal isolates candidates to Manhattan distance 2."""
        self.kb.tell_percept(pos=(1, 1), tremor=False, signal="WEAK")
        # Manhattan distance 2 from (1, 1) in an 8x8 grid: (1, 3), (2, 2), (3, 1)
        expected = {(1, 3), (2, 2), (3, 1)}
        self.assertEqual(self.kb.get_possible_file_locations(), expected)

    def test_signal_none_elimination(self):
        """Rule: NONE signal eliminates all cells within Manhattan distance <= 2."""
        initial_count = len(self.kb.get_possible_file_locations())
        self.kb.tell_percept(pos=(4, 4), tremor=False, signal="NONE")
        # All cells with manhattan(pos, (4, 4)) <= 2 must not be in possible_file_locations
        for loc in self.kb.get_possible_file_locations():
            self.assertGreater(manhattan((4, 4), loc), 2)
        self.assertLess(len(self.kb.get_possible_file_locations()), initial_count)

    def test_signal_intersection_exact_pinpoint(self):
        """Two STRONG signals from cells at distance 2 pinpoints their shared neighbour."""
        # Strong signal at (2, 4) and at (4, 4)
        self.kb.tell_percept(pos=(2, 4), tremor=False, signal="STRONG")
        self.kb.tell_percept(pos=(4, 4), tremor=False, signal="STRONG")
        # The intersection of Manhattan 1 from (2, 4) and (4, 4) is (3, 4)!
        self.assertEqual(self.kb.get_possible_file_locations(), {(3, 4)})

    # ------------------------------------------------------------------
    # 6. Sensor History & Proof Trace Retrieval
    # ------------------------------------------------------------------
    def test_sensor_history_logging(self):
        """Verifies all sensor observations are recorded with accurate metadata."""
        self.kb.tell_percept(pos=(1, 1), tremor=False, signal="NONE", last_result="START")
        obs = self.kb.get_sensor_observations()
        self.assertIn((1, 1), obs)
        self.assertEqual(obs[(1, 1)]["tremor"], False)
        self.assertEqual(obs[(1, 1)]["signal"], "NONE")
        self.assertEqual(obs[(1, 1)]["last_result"], "START")

    def test_proof_trace_retrieval(self):
        """Verifies proof traces provide descriptive, human-readable explanations."""
        self.kb.tell_percept(pos=(1, 2), tremor=False, signal="NONE")
        proof = self.kb.get_proof((2, 2), is_safe=True)
        self.assertIn("SAFE", proof)
        self.assertIn("(1, 2)", proof)


if __name__ == "__main__":
    unittest.main()
