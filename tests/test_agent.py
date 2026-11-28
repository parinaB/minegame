"""End-to-end integration tests for Operation Dead Drop agent."""

import unittest
from sim import Sim
import agent


class TestAgentEndToEnd(unittest.TestCase):
    def test_run_map_A(self):
        sim = Sim.practice("map_A")
        agent.run(sim)
        summary = sim.summary()
        self.assertTrue(summary["file_extracted"], "Agent failed to extract file on Map A")
        self.assertTrue(summary["agent_alive"], "Agent died on Map A")
        self.assertLessEqual(summary["actions_used"], 100, "Action budget exceeded on Map A")
        self.assertLessEqual(summary["actions_used"], 30, f"Map A path suboptimal: {summary['actions_used']} actions")

    def test_run_map_B(self):
        sim = Sim.practice("map_B")
        agent.run(sim)
        summary = sim.summary()
        self.assertTrue(summary["file_extracted"], "Agent failed to extract file on Map B")
        self.assertTrue(summary["agent_alive"], "Agent died on Map B")
        self.assertLessEqual(summary["actions_used"], 100, "Action budget exceeded on Map B")
        self.assertLessEqual(summary["actions_used"], 45, f"Map B path suboptimal: {summary['actions_used']} actions")


if __name__ == "__main__":
    unittest.main()
