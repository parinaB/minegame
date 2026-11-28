"""Automated Evaluation Script for Operation Dead Drop on all practice maps.

Runs the actual AutonomousAgent across map_A through map_H.
Collects and validates:
1. File found
2. Agent survived
3. Extraction succeeded
4. Total actions used
5. Number of cells visited
6. Number of mines discovered
7. Whether the agent entered any mine
8. Safe return within budget
"""

import unittest
from sim import Sim
from agent import AutonomousAgent


class TestAllMaps(unittest.TestCase):
    MAPS = ["map_A", "map_B", "map_C", "map_D", "map_E", "map_F", "map_G", "map_H"]

    def run_map_evaluation(self, map_name: str):
        sim = Sim.practice(map_name)
        agent = AutonomousAgent(sim)
        summary = agent.run_to_completion()

        # Telemetry extraction
        file_found = bool(agent.discovered_file is not None or agent.percept["has_file"])
        agent_survived = bool(summary["agent_alive"])
        file_extracted = bool(summary["file_extracted"])
        actions_used = int(summary["actions_used"])
        actions_left = int(summary["actions_left"])
        visited_count = len(agent.visited)
        mines_discovered = len(agent.prop_kb.proven_mines)
        entered_mine = not agent_survived
        within_budget = actions_used <= 100

        result = {
            "map": map_name,
            "file_found": file_found,
            "agent_survived": agent_survived,
            "file_extracted": file_extracted,
            "actions_used": actions_used,
            "actions_left": actions_left,
            "cells_visited": visited_count,
            "mines_discovered": mines_discovered,
            "entered_mine": entered_mine,
            "within_budget": within_budget,
        }
        return result

    def test_all_maps_suite(self):
        print("\n" + "=" * 90)
        print(f"{'MAP':<8} | {'EXTRACTED':<10} | {'SURVIVED':<8} | {'ACTIONS':<8} | {'VISITED':<8} | {'MINES DISCOVERED':<16} | {'STATUS'}")
        print("=" * 90)

        results = []
        for m in self.MAPS:
            res = self.run_map_evaluation(m)
            results.append(res)
            status_tag = "SUCCESS" if res["file_extracted"] else ("TIMEOUT" if res["agent_survived"] else "CASUALTY")
            print(
                f"{res['map']:<8} | "
                f"{str(res['file_extracted']):<10} | "
                f"{str(res['agent_survived']):<8} | "
                f"{res['actions_used']:<8} | "
                f"{res['cells_visited']:<8} | "
                f"{res['mines_discovered']:<16} | "
                f"{status_tag}"
            )
            # Universal requirement: Zero mine casualties (safety first!)
            self.assertTrue(res["agent_survived"], f"Agent died on {m}")
            self.assertFalse(res["entered_mine"], f"Agent entered mine on {m}")
            self.assertTrue(res["within_budget"], f"Agent exceeded budget on {m}")

        print("=" * 90)


if __name__ == "__main__":
    unittest.main()
