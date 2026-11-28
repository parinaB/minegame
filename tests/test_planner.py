"""Unit tests for Phase 4: Tactical Navigation and Path Planning (core/planner.py).

Covers:
1. Optimal BFS pathfinding and simulator action sequence translation.
2. Grid boundary validation and out-of-bounds rejection.
3. Unreachable / disconnected target handling.
4. Strict mine avoidance (forbidden mine blocking).
5. Safe frontier extraction and edge cases.
6. Multi-objective frontier target selection (path cost, logic bonus, ML target prior).
7. Return routing to Mission Point MP = (1, 1) and action budget preservation.
8. Dead-end impasse probe risk ranking.
"""

import unittest
from core.planner import PathPlanner


class TestPathPlannerPhase4(unittest.TestCase):
    def setUp(self):
        self.planner = PathPlanner(size=8)

    # ------------------------------------------------------------------
    # 1. BFS Shortest Path & Action Translation
    # ------------------------------------------------------------------
    def test_bfs_shortest_path(self):
        """Verifies shortest path generation and action translation."""
        # A. Identity: start == goal
        actions = self.planner.bfs_path((1, 1), (1, 1), {(1, 1)})
        self.assertEqual(actions, [])

        # B. Linear horizontal path: (1, 1) -> (1, 3)
        allowed = {(1, 1), (1, 2), (1, 3)}
        actions = self.planner.bfs_path((1, 1), (1, 3), allowed)
        self.assertEqual(actions, [("MOVE", "E"), ("MOVE", "E")])

        # C. Non-linear detour around an obstacle
        # Grid:
        # (2, 1) - (2, 2) - (2, 3)
        #   |                 |
        # (1, 1) - [BLOCKED] - (1, 3)
        allowed_detour = {(1, 1), (2, 1), (2, 2), (2, 3), (1, 3)}
        actions = self.planner.bfs_path((1, 1), (1, 3), allowed_detour)
        self.assertEqual(actions, [("MOVE", "N"), ("MOVE", "E"), ("MOVE", "E"), ("MOVE", "S")])

        # D. Step to action invalid transitions
        with self.assertRaises(ValueError):
            self.planner.step_to_action((1, 1), (2, 2))  # Diagonal step
        with self.assertRaises(ValueError):
            self.planner.step_to_action((1, 1), (1, 3))  # Jump of 2 cells

    # ------------------------------------------------------------------
    # 2. Grid Boundaries & Out-of-Bounds Rejection
    # ------------------------------------------------------------------
    def test_grid_boundaries(self):
        """Verifies boundary checks and in-bounds neighbor generation."""
        # Coordinate boundary validation
        self.assertTrue(self.planner.is_valid_cell((1, 1)))
        self.assertTrue(self.planner.is_valid_cell((8, 8)))
        self.assertFalse(self.planner.is_valid_cell((0, 1)))
        self.assertFalse(self.planner.is_valid_cell((9, 1)))
        self.assertFalse(self.planner.is_valid_cell((1, 0)))
        self.assertFalse(self.planner.is_valid_cell((1, 9)))

        # BFS path with invalid start or goal must return None
        self.assertIsNone(self.planner.bfs_path((0, 1), (1, 1), {(1, 1)}))
        self.assertIsNone(self.planner.bfs_path((1, 1), (9, 9), {(1, 1)}))

        # In-bounds neighbors at corner cell (1, 1)
        nbrs_1_1 = self.planner.get_neighbours((1, 1))
        self.assertEqual(set(nbrs_1_1), {(1, 2), (2, 1)})

    # ------------------------------------------------------------------
    # 3. Unreachable / Disconnected Targets
    # ------------------------------------------------------------------
    def test_unreachable_targets(self):
        """Verifies graceful handling of unreachable or disconnected target cells."""
        # Target (5, 5) isolated from start (1, 1)
        allowed = {(1, 1), (1, 2), (5, 5)}
        actions = self.planner.bfs_path((1, 1), (5, 5), allowed)
        self.assertIsNone(actions, "Disconnected target must return None")

        # Empty allowed cells
        actions = self.planner.bfs_path((1, 1), (2, 1), set())
        self.assertEqual(actions, [("MOVE", "N")], "Goal cell itself is allowed by definition if adjacent")

    # ------------------------------------------------------------------
    # 4. Strict Mine Avoidance (Forbidden Mine Blocking)
    # ------------------------------------------------------------------
    def test_mine_avoidance(self):
        """Verifies that cells in forbidden_cells are strictly blocked."""
        # Grid:
        # (1, 1) -> (1, 2) [MINE] -> (1, 3)
        #   |                          |
        # (2, 1) -------> (2, 2) ---> (2, 3)
        allowed = {(1, 1), (1, 2), (1, 3), (2, 1), (2, 2), (2, 3)}
        forbidden = {(1, 2)}  # Proven mine

        actions = self.planner.bfs_path((1, 1), (1, 3), allowed, forbidden_cells=forbidden)
        # Must detour through row 2 to avoid the mine at (1, 2)
        self.assertEqual(actions, [("MOVE", "N"), ("MOVE", "E"), ("MOVE", "E"), ("MOVE", "S")])

        # If goal is a forbidden mine, it must be completely inaccessible
        actions_mine_goal = self.planner.bfs_path((1, 1), (1, 2), allowed, forbidden_cells=forbidden)
        self.assertIsNone(actions_mine_goal, "Path planning to a proven mine must return None")

    # ------------------------------------------------------------------
    # 5. Safe Frontier Extraction
    # ------------------------------------------------------------------
    def test_safe_frontier_extraction(self):
        """Verifies extraction of unvisited safe frontier cells."""
        visited = {(1, 1)}
        safe = {(1, 1), (1, 2), (2, 1), (3, 1)}
        forbidden = {(1, 2)}  # Hypothetical mine

        # Without forbidden
        frontier = self.planner.find_safe_frontier(visited, safe)
        self.assertEqual(frontier, {(1, 2), (2, 1)})

        # With forbidden mine at (1, 2)
        frontier_safe = self.planner.find_safe_frontier(visited, safe, forbidden_cells=forbidden)
        self.assertEqual(frontier_safe, {(2, 1)})

    # ------------------------------------------------------------------
    # 6. Multi-Objective Frontier Target Selection
    # ------------------------------------------------------------------
    def test_frontier_target_selection(self):
        """Verifies frontier selection with distance heuristic, ML target prior, and logic candidate bonus."""
        current_pos = (1, 2)
        # Candidate 1 at (1, 3), Candidate 2 at (2, 2)
        frontier = {(1, 3), (2, 2)}
        allowed = {(1, 1), (1, 2), (1, 3), (2, 2)}

        # A. ML Target prior at (1, 8) -> (1, 3) is closer to target
        best = self.planner.select_next_frontier_target(
            current_pos, frontier, allowed, file_prior=(1, 8)
        )
        self.assertEqual(best, (1, 3))

        # B. ML Target prior at (8, 2) -> (2, 2) is closer to target
        best = self.planner.select_next_frontier_target(
            current_pos, frontier, allowed, file_prior=(8, 2)
        )
        self.assertEqual(best, (2, 2))

        # C. Logic candidate bonus: even if (1, 8) is prior, if (2, 2) is in logic_candidates, it gets priority
        best_logic = self.planner.select_next_frontier_target(
            current_pos, frontier, allowed, file_prior=(1, 8), logic_candidates={(2, 2)}
        )
        self.assertEqual(best_logic, (2, 2), "Logic-proven file candidate must receive strong priority bonus")

    # ------------------------------------------------------------------
    # 7. Return Routing & Action Budget Preservation
    # ------------------------------------------------------------------
    def test_return_routing_and_budget_checks(self):
        """Verifies return path generation to MP (1, 1) and budget feasibility checks."""
        safe = {(1, 1), (1, 2), (1, 3), (2, 3), (3, 3)}
        current_pos = (3, 3)

        # A. Return path to MP (1, 1)
        ret_path = self.planner.compute_return_path(current_pos, safe)
        self.assertIsNotNone(ret_path)
        self.assertEqual(len(ret_path), 4)  # (3,3)->(2,3)->(1,3)->(1,2)->(1,1)

        ret_cost = self.planner.get_return_cost(current_pos, safe)
        self.assertEqual(ret_cost, 4)

        # B. Budget sufficiency checks: ret_cost=4 + extract=1 + margin=2 = 7 required
        self.assertTrue(self.planner.is_return_budget_sufficient(current_pos, safe, actions_left=10))
        self.assertTrue(self.planner.is_return_budget_sufficient(current_pos, safe, actions_left=7))
        self.assertFalse(self.planner.is_return_budget_sufficient(current_pos, safe, actions_left=6))

        # C. Safe exploration round-trip check
        # Candidate at (3, 4)
        safe_extended = safe | {(3, 4)}
        # To (3,4): cost 1. Return from (3,4) to MP: cost 5. Total = 1 + 5 + 1 (extract) + 2 (margin) = 9
        self.assertTrue(self.planner.can_explore_safely(current_pos, (3, 4), safe_extended, actions_left=15))
        self.assertFalse(self.planner.can_explore_safely(current_pos, (3, 4), safe_extended, actions_left=8))

    # ------------------------------------------------------------------
    # 8. Dead-End Impasse Probe Risk Ranking
    # ------------------------------------------------------------------
    def test_impasse_probe_ranking(self):
        """Verifies dead-end impasse probe ranking strictly excludes proven mines."""
        current_pos = (5, 5)
        unvisited = [(5, 4), (5, 6), (6, 5), (4, 5)]
        proven_mines = {(5, 4)}  # Must be strictly rejected
        intel_mines = {(5, 6)}   # Avoid if possible
        intel_clear = {(6, 5)}   # Favorable

        ranked = self.planner.rank_impasse_probes(
            current_pos,
            unvisited,
            proven_mines,
            intel_mines=intel_mines,
            intel_clear=intel_clear,
            file_target=(8, 5),
        )

        # Proven mine (5, 4) must NOT be in the ranked list
        self.assertNotIn((5, 4), ranked, "Logically proven mine must never be ranked as an impasse probe")

        # Favorable intel clear (6, 5) should be ranked first
        self.assertEqual(ranked[0], (6, 5))

        # Suspected intel mine (5, 6) should be ranked last among viable
        self.assertEqual(ranked[-1], (5, 6))


if __name__ == "__main__":
    unittest.main()
