"""Automated Integration Tests for Mission Control Frontend API (server.py).

Verifies:
1. /api/maps endpoint lists available maps.
2. /api/init initializes simulation on Map A and Map B with correct telemetry.
3. /api/step advances simulation state by exactly one step.
4. /api/run executes full missions to extraction on both Map A and Map B.
5. /api/state returns current telemetry without side effects.
6. Static route / serves frontend index.html.
7. Verification that hidden mines and file coordinates are NEVER leaked in telemetry.
"""

import unittest
from fastapi.testclient import TestClient
from server import app


class TestFrontendAPI(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.client = TestClient(app)

    def test_maps_endpoint(self):
        """Verifies maps listing endpoint."""
        res = self.client.get("/api/maps")
        self.assertEqual(res.status_code, 200)
        data = res.json()
        self.assertIn("maps", data)
        self.assertIn("maps_meta", data)
        for expected in ["map_A", "map_B", "map_C", "map_D", "map_E", "map_F", "map_G", "map_H"]:
            self.assertIn(expected, data["maps"])

    def test_init_map_A(self):
        """Verifies session initialization on Map A."""
        res = self.client.post("/api/init", json={"map": "map_A"})
        self.assertEqual(res.status_code, 200)
        data = res.json()

        # Telemetry validation
        self.assertEqual(data["pos"], [1, 1])
        self.assertEqual(data["actions_left"], 100)
        self.assertEqual(data["actions_used"], 0)
        self.assertTrue(data["agent_alive"])
        self.assertFalse(data["has_file"])
        self.assertFalse(data["mission_over"])

        # Grid knowledge validation: Base clearance (1,1), (1,2), (2,1)
        proven_safe = [tuple(c) for c in data["grid"]["proven_safe"]]
        self.assertIn((1, 1), proven_safe)
        self.assertIn((1, 2), proven_safe)
        self.assertIn((2, 1), proven_safe)

        # Pre-mission ML intelligence present
        self.assertIsNotNone(data["ml"]["multilateration"])
        self.assertEqual(data["ml"]["multilateration"]["estimated_cell"], [1, 8])
        self.assertIsNotNone(data["ml"]["ping_clustering"])
        self.assertEqual(data["ml"]["ping_clustering"]["estimated_cell"], [1, 8])
        self.assertGreater(len(data["ml"]["live_intel"]), 0)

        # Zero leakage check: hidden mines or file must not appear
        self.assertNotIn("_mines", data["grid"])
        self.assertNotIn("_file", data["grid"])

        # Simple status panel fields validation
        self.assertIn("simple_status", data)
        status = data["simple_status"]
        self.assertEqual(status["position"], "Row 1, Column 1")
        self.assertEqual(status["actions"], "0 used / 100 remaining")
        self.assertEqual(status["agent_status"], "Exploring")
        self.assertEqual(status["last_action"], "None (Start)")
        self.assertIn("Tremor", status["latest_observation"])
        self.assertEqual(status["file_status"], "Not Found")

        # Simple events log validation
        self.assertIn("simple_events", data)
        self.assertGreater(len(data["simple_events"]), 0)
        self.assertIn("Agent started at Mission Point (1, 1).", data["simple_events"][0])

        # Discovered elements validation
        self.assertIn("discovered_mines", data)
        self.assertIn("discovered_file", data)
        self.assertIsNone(data["discovered_file"])

    def test_init_map_B(self):
        """Verifies session initialization on Map B."""
        res = self.client.post("/api/init", json={"map": "map_B"})
        self.assertEqual(res.status_code, 200)
        data = res.json()

        self.assertEqual(data["pos"], [1, 1])
        self.assertEqual(data["ml"]["multilateration"]["estimated_cell"], [8, 1])
        self.assertEqual(data["ml"]["ping_clustering"]["estimated_cell"], [8, 1])

    def test_step_simulation(self):
        """Verifies single action stepping."""
        self.client.post("/api/init", json={"map": "map_A"})
        res_step = self.client.post("/api/step")
        self.assertEqual(res_step.status_code, 200)
        data = res_step.json()

        self.assertEqual(data["step_count"], 1)
        self.assertEqual(data["actions_left"], 99)
        self.assertEqual(data["actions_used"], 1)
        self.assertIsNotNone(data["last_action"])
        self.assertIn(data["last_result"], ["OK", "START", "FOUND_FILE"])

    def test_run_simulation_map_A(self):
        """Verifies auto-run on Map A executes complete extraction."""
        self.client.post("/api/init", json={"map": "map_A"})
        res_run = self.client.post("/api/run", json={"max_steps": 100})
        self.assertEqual(res_run.status_code, 200)
        data = res_run.json()

        self.assertIn("steps", data)
        self.assertIn("final_summary", data)
        summary = data["final_summary"]

        self.assertTrue(summary["file_extracted"], "File was not extracted on Map A")
        self.assertTrue(summary["agent_alive"], "Agent was destroyed on Map A")
        self.assertLessEqual(summary["actions_used"], 30, "Action count exceeded budget")

    def test_run_simulation_map_B(self):
        """Verifies auto-run on Map B executes complete extraction."""
        self.client.post("/api/init", json={"map": "map_B"})
        res_run = self.client.post("/api/run", json={"max_steps": 100})
        self.assertEqual(res_run.status_code, 200)
        data = res_run.json()

        summary = data["final_summary"]
        self.assertTrue(summary["file_extracted"], "File was not extracted on Map B")
        self.assertTrue(summary["agent_alive"], "Agent was destroyed on Map B")
        self.assertLessEqual(summary["actions_used"], 45, "Action count exceeded budget")

    def test_state_endpoint(self):
        """Verifies get_state endpoint."""
        self.client.post("/api/init", json={"map": "map_A"})
        res = self.client.get("/api/state")
        self.assertEqual(res.status_code, 200)
        data = res.json()
        self.assertEqual(data["pos"], [1, 1])

    def test_frontend_root_served(self):
        """Verifies root endpoint serves HTML frontend."""
        res = self.client.get("/")
        self.assertEqual(res.status_code, 200)
        self.assertIn("OPERATION DEAD DROP", res.text)
        self.assertIn("SIMULATION GRID", res.text)
        self.assertIn("btn-start", res.text)
        self.assertIn("btn-step", res.text)
        self.assertIn("btn-reset", res.text)

    def test_simplified_frontend_lifecycle(self):
        """Verifies full lifecycle of simplified frontend state across step-by-step navigation."""
        # 1. Reset Map A
        init_res = self.client.post("/api/init", json={"map": "map_A"}).json()
        self.assertIsNone(init_res["discovered_file"])
        self.assertEqual(init_res["simple_status"]["file_status"], "Not Found")
        self.assertEqual(init_res["simple_status"]["agent_status"], "Exploring")

        # 2. Step until file found or mission complete
        file_discovered = False
        step_res = init_res
        while not step_res["mission_over"]:
            step_res = self.client.post("/api/step").json()
            if step_res["has_file"]:
                file_discovered = True
                self.assertIsNotNone(step_res["discovered_file"])
                self.assertEqual(step_res["simple_status"]["file_status"], "Collected")
                self.assertIn(step_res["simple_status"]["agent_status"], ["Returning", "Extracted"])

        # 3. Mission Extraction verification
        self.assertTrue(file_discovered, "Agent failed to discover file during navigation")
        self.assertEqual(step_res["simple_status"]["agent_status"], "Extracted")
        self.assertTrue(step_res["agent_alive"])
        self.assertTrue(any("extracted" in ev.lower() for ev in step_res["simple_events"]))


if __name__ == "__main__":
    unittest.main()
