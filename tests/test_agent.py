"""End-to-end integration tests for Operation Dead Drop agent.

Verifies:
1. Complete mission extraction (file_extracted=True) within 100 action limit.
2. Survival (agent_alive=True).
3. Zero casualties: agent never steps into any hidden mine or cell logically proven to be a mine.
4. Trajectory efficiency and action budget preservation.
"""

import unittest
from sim import Sim
import agent


class TestAgentEndToEnd(unittest.TestCase):
    def test_run_map_A(self):
        """Validates mission execution on practice Map A."""
        sim = Sim.practice("map_A")
        agent.run(sim)
        summary = sim.summary()

        self.assertTrue(summary["file_extracted"], "Agent failed to extract file on Map A")
        self.assertTrue(summary["agent_alive"], "Agent died on Map A")
        self.assertLessEqual(summary["actions_used"], 100, "Action budget exceeded on Map A")
        self.assertLessEqual(summary["actions_used"], 30, f"Map A path suboptimal: {summary['actions_used']} actions")

        # Verify that throughout the entire trace, no step ever resulted in MINE or entered a mine cell
        for action, result, pos in sim._trace:
            self.assertNotEqual(result, "MINE", f"Detonation at {pos} during action {action}")
            self.assertNotIn(pos, sim._mines, f"Agent entered mine at {pos}")

    def test_run_map_B(self):
        """Validates mission execution on practice Map B."""
        sim = Sim.practice("map_B")
        agent.run(sim)
        summary = sim.summary()

        self.assertTrue(summary["file_extracted"], "Agent failed to extract file on Map B")
        self.assertTrue(summary["agent_alive"], "Agent died on Map B")
        self.assertLessEqual(summary["actions_used"], 100, "Action budget exceeded on Map B")
        self.assertLessEqual(summary["actions_used"], 45, f"Map B path suboptimal: {summary['actions_used']} actions")

        # Verify that throughout the entire trace, no step ever resulted in MINE or entered a mine cell
        for action, result, pos in sim._trace:
            self.assertNotEqual(result, "MINE", f"Detonation at {pos} during action {action}")
            self.assertNotIn(pos, sim._mines, f"Agent entered mine at {pos}")


if __name__ == "__main__":
    unittest.main()
