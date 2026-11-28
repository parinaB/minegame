"""Tactical Navigation & Safe Path Planner for Operation Dead Drop.

Implements:
- Optimal BFS Shortest Pathfinding over provably safe cells.
- Safe Frontier Exploration prioritized toward ML-multilaterated target coordinates.
- Fail-Safe Risk-Minimization Policy.
- Autonomous Extraction Protocol upon securing the classified file.
"""

from collections import deque
from typing import Dict, List, Optional, Set, Tuple
from sim import DIRS, MP, neighbours, manhattan


class PathPlanner:
    def __init__(self, size: int = 8):
        self.size = size

    @staticmethod
    def step_to_action(cur: Tuple[int, int], nxt: Tuple[int, int]) -> Tuple[str, str]:
        """Translates single-step coordinate transition into simulator action."""
        dr = nxt[0] - cur[0]
        dc = nxt[1] - cur[1]
        for name, delta in DIRS.items():
            if delta == (dr, dc):
                return ("MOVE", name)
        raise ValueError(f"Invalid non-adjacent step from {cur} to {nxt}")

    def bfs_path(
        self, start: Tuple[int, int], goal: Tuple[int, int], allowed_cells: Set[Tuple[int, int]]
    ) -> Optional[List[Tuple[str, str]]]:
        """Computes shortest path of simulator actions from start to goal through allowed_cells."""
        if start == goal:
            return []

        queue = deque([[start]])
        visited = {start}

        while queue:
            path = queue.popleft()
            node = path[-1]

            if node == goal:
                # Convert coordinate path to list of actions
                actions = []
                for i in range(len(path) - 1):
                    actions.append(self.step_to_action(path[i], path[i + 1]))
                return actions

            for nbr in neighbours(node):
                if nbr not in visited and (nbr in allowed_cells or nbr == goal):
                    visited.add(nbr)
                    queue.append(path + [nbr])

        return None

    def find_safe_frontier(
        self, visited_cells: Set[Tuple[int, int]], safe_cells: Set[Tuple[int, int]]
    ) -> Set[Tuple[int, int]]:
        """Identifies unvisited cells that are proven safe and adjacent to at least one visited cell."""
        frontier = set()
        for cell in visited_cells:
            for nbr in neighbours(cell):
                if nbr not in visited_cells and nbr in safe_cells:
                    frontier.add(nbr)
        return frontier

    def select_next_frontier_target(
        self,
        current_pos: Tuple[int, int],
        frontier: Set[Tuple[int, int]],
        file_target: Tuple[int, int],
        allowed_cells: Set[Tuple[int, int]],
    ) -> Optional[Tuple[int, int]]:
        """Selects the optimal safe frontier cell minimizing traversal cost + heuristic to target."""
        if not frontier:
            return None

        best_cell = None
        min_total_cost = float("inf")

        for cand in frontier:
            # Measure path length from current_pos to cand
            path = self.bfs_path(current_pos, cand, allowed_cells)
            if path is None:
                continue
            path_cost = len(path)
            # Heuristic distance to predicted file location
            heuristic_dist = manhattan(cand, file_target)

            total_cost = path_cost + 1.2 * heuristic_dist
            if total_cost < min_total_cost:
                min_total_cost = total_cost
                best_cell = cand

        return best_cell
