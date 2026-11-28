"""Tactical Navigation & Safe Path Planner for Operation Dead Drop.

Implements:
- Optimal BFS Shortest Pathfinding over provably safe cells with forbidden mine blocking.
- Grid boundary validation and safe coordinate transitions.
- Safe Frontier Exploration prioritized toward logic-deduced candidates and ML target priors.
- Action Budget Management ensuring safe return route preservation to Mission Point (1,1).
- Autonomous Extraction Protocol upon securing the classified file.
- Fail-Safe Risk-Minimization Policy for dead-end impasse resolution.
"""

from collections import deque
from typing import Dict, List, Optional, Set, Tuple
from sim import DIRS, MP, neighbours, manhattan


class PathPlanner:
    """Autonomous navigation and tactical path planner."""

    def __init__(self, size: int = 8):
        self.size = size

    def is_valid_cell(self, cell: Tuple[int, int]) -> bool:
        """Validates that a cell coordinate is within grid boundaries [1..size]."""
        return 1 <= cell[0] <= self.size and 1 <= cell[1] <= self.size

    def get_neighbours(self, cell: Tuple[int, int]) -> List[Tuple[int, int]]:
        """Returns valid in-bounds cardinal neighbours of a cell."""
        return neighbours(cell)

    @staticmethod
    def step_to_action(cur: Tuple[int, int], nxt: Tuple[int, int]) -> Tuple[str, str]:
        """Translates single-step coordinate transition into simulator action tuple."""
        dr = nxt[0] - cur[0]
        dc = nxt[1] - cur[1]
        for name, delta in DIRS.items():
            if delta == (dr, dc):
                return ("MOVE", name)
        raise ValueError(f"Invalid non-adjacent step from {cur} to {nxt}")

    def bfs_path(
        self,
        start: Tuple[int, int],
        goal: Tuple[int, int],
        allowed_cells: Set[Tuple[int, int]],
        forbidden_cells: Optional[Set[Tuple[int, int]]] = None,
    ) -> Optional[List[Tuple[str, str]]]:
        """Computes shortest path of simulator actions from start to goal through allowed_cells.

        Guarantees that no cell in forbidden_cells (e.g. proven mines) is ever entered.
        Returns empty list if start == goal.
        Returns None if goal is unreachable through allowed_cells.
        """
        if not self.is_valid_cell(start) or not self.is_valid_cell(goal):
            return None

        forbidden = forbidden_cells or set()
        if start in forbidden or goal in forbidden:
            return None

        if start == goal:
            return []

        queue = deque([[start]])
        visited = {start}

        while queue:
            path = queue.popleft()
            node = path[-1]

            if node == goal:
                actions = []
                for i in range(len(path) - 1):
                    actions.append(self.step_to_action(path[i], path[i + 1]))
                return actions

            for nbr in self.get_neighbours(node):
                if (
                    nbr not in visited
                    and nbr not in forbidden
                    and (nbr in allowed_cells or nbr == goal)
                ):
                    visited.add(nbr)
                    queue.append(path + [nbr])

        return None

    def find_safe_frontier(
        self,
        visited_cells: Set[Tuple[int, int]],
        safe_cells: Set[Tuple[int, int]],
        forbidden_cells: Optional[Set[Tuple[int, int]]] = None,
    ) -> Set[Tuple[int, int]]:
        """Identifies unvisited cells that are proven safe and adjacent to at least one visited cell.

        Explicitly excludes any cells in forbidden_cells (e.g. proven mines).
        """
        forbidden = forbidden_cells or set()
        frontier = set()
        for cell in visited_cells:
            for nbr in self.get_neighbours(cell):
                if nbr not in visited_cells and nbr in safe_cells and nbr not in forbidden:
                    frontier.add(nbr)
        return frontier

    def compute_return_path(
        self,
        current_pos: Tuple[int, int],
        safe_cells: Set[Tuple[int, int]],
        forbidden_cells: Optional[Set[Tuple[int, int]]] = None,
    ) -> Optional[List[Tuple[str, str]]]:
        """Calculates optimal shortest safe route back to Mission Point MP = (1, 1)."""
        return self.bfs_path(current_pos, MP, safe_cells, forbidden_cells)

    def get_return_cost(
        self,
        current_pos: Tuple[int, int],
        safe_cells: Set[Tuple[int, int]],
        forbidden_cells: Optional[Set[Tuple[int, int]]] = None,
    ) -> Optional[int]:
        """Returns integer action cost of the shortest safe path to MP (1, 1), or None if unreachable."""
        path = self.compute_return_path(current_pos, safe_cells, forbidden_cells)
        return len(path) if path is not None else None

    def is_return_budget_sufficient(
        self,
        current_pos: Tuple[int, int],
        safe_cells: Set[Tuple[int, int]],
        actions_left: int,
        safety_margin: int = 2,
    ) -> bool:
        """Verifies if remaining actions allow safe return to MP plus extraction."""
        return_cost = self.get_return_cost(current_pos, safe_cells)
        if return_cost is None:
            return False
        # Cost to reach MP + 1 for ("EXTRACT",) + safety margin
        required_budget = return_cost + 1 + safety_margin
        return actions_left >= required_budget

    def can_explore_safely(
        self,
        current_pos: Tuple[int, int],
        candidate_target: Tuple[int, int],
        safe_cells: Set[Tuple[int, int]],
        actions_left: int,
        safety_margin: int = 2,
        forbidden_cells: Optional[Set[Tuple[int, int]]] = None,
    ) -> bool:
        """Checks if traveling to candidate_target and returning from candidate_target to MP fits in budget.

        Ensures the agent never overextends beyond the point of safe return.
        """
        path_to_target = self.bfs_path(current_pos, candidate_target, safe_cells, forbidden_cells)
        if path_to_target is None:
            return False

        # Simulate safe cells including candidate_target
        simulated_safe = safe_cells | {candidate_target}
        path_to_mp = self.bfs_path(candidate_target, MP, simulated_safe, forbidden_cells)
        if path_to_mp is None:
            return False

        total_actions_needed = len(path_to_target) + len(path_to_mp) + 1 + safety_margin
        return actions_left >= total_actions_needed

    def select_next_frontier_target(
        self,
        current_pos: Tuple[int, int],
        frontier: Set[Tuple[int, int]],
        allowed_cells: Set[Tuple[int, int]],
        file_prior: Optional[Tuple[int, int]] = None,
        logic_candidates: Optional[Set[Tuple[int, int]]] = None,
        actions_left: Optional[int] = None,
        safety_margin: int = 2,
        forbidden_cells: Optional[Set[Tuple[int, int]]] = None,
    ) -> Optional[Tuple[int, int]]:
        """Selects the optimal safe frontier cell minimizing traversal cost + heuristic to target.

        Incorporates:
        1. Action budget constraint: candidate must allow safe return to MP.
        2. Logic candidates: major priority if deduced from sensor signal readings.
        3. ML file prior: directional guidance toward multilaterated target.
        """
        if not frontier:
            return None

        best_cell = None
        min_total_cost = float("inf")

        for cand in frontier:
            # Budget check: skip candidates that would leave insufficient budget to return to MP
            if actions_left is not None:
                if not self.can_explore_safely(
                    current_pos, cand, allowed_cells, actions_left, safety_margin, forbidden_cells
                ):
                    continue

            path = self.bfs_path(current_pos, cand, allowed_cells, forbidden_cells)
            if path is None:
                continue

            path_cost = len(path)

            # Heuristic distance to file target prior
            heuristic_dist = manhattan(cand, file_prior) if file_prior else 0.0

            # Logic bonus: strong discount if cell is an actively deduced candidate file location
            logic_bonus = -5.0 if (logic_candidates and cand in logic_candidates) else 0.0

            total_cost = path_cost + 1.2 * heuristic_dist + logic_bonus
            if total_cost < min_total_cost:
                min_total_cost = total_cost
                best_cell = cand

        return best_cell

    def rank_impasse_probes(
        self,
        current_pos: Tuple[int, int],
        unvisited_nbrs: List[Tuple[int, int]],
        proven_mines: Set[Tuple[int, int]],
        intel_mines: Optional[Set[Tuple[int, int]]] = None,
        intel_clear: Optional[Set[Tuple[int, int]]] = None,
        file_target: Optional[Tuple[int, int]] = None,
    ) -> List[Tuple[int, int]]:
        """Ranks unvisited adjacent candidate cells by minimum operational risk during a dead-end impasse.

        Strictly avoids logically proven mines. Prioritizes cells with favorable intel/directional priors.
        """
        intel_mines_set = intel_mines or set()
        intel_clear_set = intel_clear or set()

        # Zero tolerance: strictly reject logically proven mines
        viable = [n for n in unvisited_nbrs if n not in proven_mines and self.is_valid_cell(n)]

        viable.sort(
            key=lambda c: (
                c in intel_mines_set,
                c not in intel_clear_set,
                manhattan(c, file_target) if file_target else 0,
            )
        )
        return viable
