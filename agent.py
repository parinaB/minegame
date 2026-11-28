"""Autonomous Minefield Navigation Agent for Operation Dead Drop.

Adheres strictly to the organisers' simulator interface:
    run(sim)
Coordinates pre-mission ML intelligence, Level 1 Propositional reasoning,
Level 2 First-Order Logic proof generation, safe BFS tactical planning,
and step-by-step telemetry generation for the Mission Control Dashboard.
"""

import os
from typing import Any, Dict, List, Optional, Set, Tuple
import numpy as np
import pandas as pd

from sim import MP, SIZE, neighbours, manhattan, DIRS
from ml.intel_classifier import IntelClassifier
from ml.multilateration import MultilaterationEstimator
from ml.ping_clustering import PingClusterer
from core.kb import PropositionalKB
from core.fol import FOLKnowledgeBase, Predicate
from core.planner import PathPlanner
from core.proof import ProofEngine


class AutonomousAgent:
    """Encapsulated Autonomous Agent session supporting both step-by-step telemetry and full mission runs."""

    def __init__(self, sim):
        self.sim = sim
        self.proof_engine = ProofEngine()
        self.proof_engine.log_header(getattr(sim, "name", "Battlefield"))

        # 1. Pre-Mission Intelligence & Geolocation Models
        self.intel_clf = IntelClassifier().fit(sim.data_path("intel_history.csv"))
        self.multi_est = MultilaterationEstimator().fit(sim.data_path("ping_calibration.csv"))
        self.ping_clust = PingClusterer()

        # Telemetry storage for ML observations
        self.ml_telemetry: Dict[str, Any] = {
            "multilateration": None,
            "ping_clustering": None,
            "live_intel": [],
            "fused": None,
        }

        # Default file target estimate: center of grid
        self.estimated_file_pos: Tuple[int, int] = (SIZE, SIZE)

        # Multi-modal sensing: Listening Posts Multilateration
        lp_path = sim.map_path("listening_posts.csv")
        lp_res = None
        if os.path.exists(lp_path):
            lp_cell, lp_sse, lp_conf, _ = self.multi_est.multilaterate(lp_path)
            self.estimated_file_pos = lp_cell
            lp_res = {
                "estimated_cell": list(lp_cell),
                "residual_sse": float(lp_sse),
                "confidence": float(lp_conf),
            }
            self.proof_engine.log_ml_inference(
                "MULTILATERATION",
                f"Estimated file at {lp_cell} with RSSI residual SSE={lp_sse:.3f} (confidence={lp_conf*100:.1f}%)"
            )
            self.ml_telemetry["multilateration"] = lp_res

        # Multi-modal sensing: SIGINT Pings DBSCAN
        pings_path = sim.map_path("sigint_pings.csv")
        ping_res = None
        if os.path.exists(pings_path):
            ping_cell, centroid, conf, metrics = self.ping_clust.cluster_pings(pings_path)
            ping_res = {
                "estimated_cell": list(ping_cell),
                "centroid": [float(centroid[0]), float(centroid[1])],
                "confidence": float(conf),
                "num_clusters": int(metrics.get("num_clusters", 0)),
                "noise_count": int(metrics.get("noise_count", 0)),
                "noise_ratio": float(metrics.get("noise_ratio", 0.0)),
                "silhouette_score": float(metrics["silhouette_score"]) if metrics.get("silhouette_score") is not None else None,
            }
            self.proof_engine.log_ml_inference(
                "PING_CLUSTERING",
                f"DBSCAN isolated primary cluster at {ping_cell} (centroid={centroid}) with {conf*100:.1f}% confidence"
            )
            self.ml_telemetry["ping_clustering"] = ping_res
            if not os.path.exists(lp_path):
                self.estimated_file_pos = ping_cell

        # Multi-modal sensing: Sensor Fusion Consensus
        if lp_res and ping_res:
            sources_agree = bool(lp_res["estimated_cell"] == ping_res["estimated_cell"])
            dist = abs(lp_res["estimated_cell"][0] - ping_res["estimated_cell"][0]) + abs(
                lp_res["estimated_cell"][1] - ping_res["estimated_cell"][1]
            )
            if sources_agree:
                fused_cell = lp_res["estimated_cell"]
                fused_conf = float(np.clip(1.0 - (1.0 - lp_res["confidence"]) * (1.0 - ping_res["confidence"]), 0.70, 0.99))
            else:
                fused_cell = lp_res["estimated_cell"] if lp_res["confidence"] >= ping_res["confidence"] else ping_res["estimated_cell"]
                fused_conf = float(max(lp_res["confidence"], ping_res["confidence"]) * (1.0 / (1.0 + 0.5 * dist)))
            self.ml_telemetry["fused"] = {
                "fused_cell": fused_cell,
                "confidence": fused_conf,
                "sources_agree": sources_agree,
                "conflict_distance": dist,
            }

        # Multi-modal sensing: Live Tactical Intel
        live_intel_path = sim.map_path("intel_live.csv")
        self.intel_reliable_clear: Set[Tuple[int, int]] = set()
        self.intel_suspected_mines: Set[Tuple[int, int]] = set()

        if os.path.exists(live_intel_path):
            df_live = pd.read_csv(live_intel_path)
            df_evaluated = self.intel_clf.evaluate_live_reports(df_live, use_cost_threshold=True)
            for _, row in df_evaluated.iterrows():
                cell = (int(row["row"]), int(row["col"]))
                report_dict = {
                    "report_id": str(row.get("report_id", "")),
                    "row": int(row["row"]),
                    "col": int(row["col"]),
                    "claim": str(row.get("claim", "")),
                    "source": str(row.get("source", "")),
                    "prob_accurate": float(row.get("prob_accurate", 0.0)),
                    "is_reliable": bool(row.get("is_reliable", False)),
                }
                self.ml_telemetry["live_intel"].append(report_dict)
                if row["is_reliable"]:
                    if row["claim"] == "CLEAR":
                        self.intel_reliable_clear.add(cell)
                    elif row["claim"] == "MINE":
                        self.intel_suspected_mines.add(cell)
                    self.proof_engine.log_ml_inference(
                        "INTEL_CLASSIFIER",
                        f"Report {row['report_id']} ({row['claim']} at {cell}): Trusted (P={row['prob_accurate']:.3f})"
                    )

        # 2. Reasoning & Planning Subsystems
        self.prop_kb = PropositionalKB(size=SIZE)
        self.fol_kb = FOLKnowledgeBase(size=SIZE)
        self.planner = PathPlanner(size=SIZE)

        # 3. Execution Session State
        self.percept = sim.reset()
        self.visited: Set[Tuple[int, int]] = {self.percept["pos"]}
        self.planned_actions: List[Tuple[str, str]] = []
        self.step_count: int = 0
        self.last_action: Optional[Tuple[str, ...]] = None
        self.last_rationale: str = "Mission initialized at Mission Point (1, 1)."
        self.recent_deductions: List[str] = []
        self.recent_proofs: List[Dict[str, Any]] = []
        self.discovered_file: Optional[Tuple[int, int]] = None
        self.simple_events: List[str] = ["Agent started at Mission Point (1, 1)."]

        # Process initial percept
        self._process_percept()

    def _process_percept(self):
        """Updates Propositional and FOL Knowledge Bases with the latest percept."""
        cur_pos = self.percept["pos"]
        prev_safe = set(self.prop_kb.confirmed_safe)
        prev_mines = set(self.prop_kb.proven_mines)

        self.prop_kb.tell_percept(cur_pos, self.percept["tremor"], self.percept["signal"])

        # Legitimate file discovery check
        if self.percept["has_file"] or self.percept.get("last_result") == "FOUND_FILE":
            if self.discovered_file is None:
                self.discovered_file = cur_pos
                self.simple_events.append(f"File found at ({cur_pos[0]}, {cur_pos[1]})!")
                self.simple_events.append("File collected.")
                self.simple_events.append("Returning to Mission Point.")

        # Record newly proven safe cells
        new_safe = set(self.prop_kb.confirmed_safe) - prev_safe
        for s_cell in sorted(new_safe):
            msg = f"Cell {s_cell} proven SAFE via {'BaseClearance' if s_cell in {(1,1),(1,2),(2,1)} else 'Tremor=False Unit Propagation'}."
            self.recent_deductions.append(msg)
        if new_safe and self.step_count > 0:
            if len(new_safe) == 1:
                self.simple_events.append(f"Cell {next(iter(new_safe))} confirmed safe.")
            else:
                self.simple_events.append(f"{len(new_safe)} cells confirmed safe.")

        # Record newly proven mines
        new_mines = set(self.prop_kb.proven_mines) - prev_mines
        for m_cell in sorted(new_mines):
            msg = f"Cell {m_cell} logically proven MINE via DPLL Constraint Propagation."
            self.recent_deductions.append(msg)
            self.simple_events.append(f"Mine discovered at {m_cell}!")

        # FOL Proof Logging
        if not self.percept["tremor"]:
            self.fol_kb.tell(Predicate("NoTremor", cur_pos))
            premises = [f"Observed Tremor=False at {cur_pos}", f"All cardinal neighbours {neighbours(cur_pos)} confirmed safe"]
            self.proof_engine.log_proof(cur_pos, "SAFETY_ORIGIN", "NoTremorSafetyRule", premises)
            self.recent_proofs.append({
                "cell": list(cur_pos),
                "conclusion": "SAFETY_ORIGIN",
                "rule": "NoTremorSafetyRule",
                "premises": premises,
            })

        if self.percept["signal"] == "STRONG":
            self.fol_kb.tell(Predicate("StrongSignal", cur_pos))
            premises = [f"Observed STRONG signal at {cur_pos}", "File is at Manhattan distance 1"]
            self.proof_engine.log_proof(cur_pos, "SIGNAL_PROXIMITY", "StrongSignalRule", premises)
            self.recent_proofs.append({
                "cell": list(cur_pos),
                "conclusion": "SIGNAL_PROXIMITY",
                "rule": "StrongSignalRule",
                "premises": premises,
            })

        # Sensor Truth Overrides Intel
        for nbr in neighbours(cur_pos):
            if not self.percept["tremor"] and nbr in self.intel_suspected_mines:
                self.intel_suspected_mines.remove(nbr)
                premises = [f"Sensor Tremor=False at {cur_pos} directly refutes prior intel claiming mine at {nbr}"]
                self.proof_engine.log_proof(nbr, "SAFE (INTEL OVERRIDDEN)", "SensorTruthOverride", premises)
                self.recent_proofs.append({
                    "cell": list(nbr),
                    "conclusion": "SAFE (INTEL OVERRIDDEN)",
                    "rule": "SensorTruthOverride",
                    "premises": premises,
                })

        # Refine target if candidate file cells were narrowed
        if len(self.prop_kb.confirmed_safe) > len(prev_safe):
            if self.prop_kb.candidate_file_cells:
                if len(self.prop_kb.candidate_file_cells) == 1:
                    self.estimated_file_pos = next(iter(self.prop_kb.candidate_file_cells))
                elif self.estimated_file_pos not in self.prop_kb.candidate_file_cells:
                    self.estimated_file_pos = min(
                        self.prop_kb.candidate_file_cells,
                        key=lambda c: manhattan(c, self.estimated_file_pos)
                    )

    def _get_planned_coordinates(self) -> List[List[int]]:
        """Projects current planned action list into sequence of grid coordinates."""
        coords = []
        curr = self.percept["pos"]
        delta_map = {"N": (1, 0), "S": (-1, 0), "E": (0, 1), "W": (0, -1)}
        for act in self.planned_actions:
            if act[0] == "MOVE" and act[1] in delta_map:
                dr, dc = delta_map[act[1]]
                curr = (curr[0] + dr, curr[1] + dc)
                coords.append(list(curr))
        return coords

    def _execute_action(self, action: Tuple[str, ...], rationale: str):
        """Executes a single simulator action, logs events and updates percepts."""
        self.last_action = action
        self.last_rationale = rationale
        self.percept = self.sim.step(action)
        cur_pos = self.percept["pos"]

        # Plain-English event logging
        if action[0] == "MOVE":
            dir_name = {"N": "North", "S": "South", "E": "East", "W": "West"}.get(action[1], action[1])
            self.simple_events.append(f"Agent moved {dir_name} to ({cur_pos[0]}, {cur_pos[1]}).")
        elif action[0] == "EXTRACT":
            self.simple_events.append("Agent executed extraction at Mission Point.")

        if self.percept["tremor"]:
            self.simple_events.append("Tremor detected! Mine nearby.")
        else:
            self.simple_events.append("No tremor detected.")

        if self.percept["signal"] == "STRONG":
            self.simple_events.append("Strong signal detected! File is 1 cell away.")
        elif self.percept["signal"] == "WEAK":
            self.simple_events.append("Weak signal detected! File is 2 cells away.")

        if not self.percept["agent_alive"]:
            self.simple_events.append(f"Mine detonated at ({cur_pos[0]}, {cur_pos[1]})! Agent destroyed.")
        elif self.percept.get("last_result") == "EXTRACTED":
            self.simple_events.append("Mission successfully extracted!")

        self.proof_engine.log_action(action, self.percept["last_result"], cur_pos, rationale)
        self._process_percept()

    def step(self) -> Dict[str, Any]:
        """Executes a single tactical planning and simulator action step."""
        if self.percept["mission_over"]:
            return self.get_telemetry()

        self.step_count += 1
        cur_pos = self.percept["pos"]
        self.visited.add(cur_pos)

        # Log incoming percept to trace
        self.proof_engine.log_percept(
            self.step_count, cur_pos, self.percept["tremor"], self.percept["signal"], self.percept["actions_left"]
        )

        action: Optional[Tuple[str, ...]] = None
        rationale: str = ""

        # -------------------------------------------------------------
        # Case 0: Budget Emergency — Safe Return to MP
        # -------------------------------------------------------------
        return_cost = self.planner.get_return_cost(cur_pos, self.prop_kb.confirmed_safe, self.prop_kb.proven_mines)
        if return_cost is not None and self.percept["actions_left"] <= return_cost + 2 and not self.percept["has_file"]:
            if cur_pos == MP:
                action = ("EXTRACT",)
                rationale = "Budget exhausted at Mission Point. Extracting to prevent abandonment."
                self._execute_action(action, rationale)
                return self.get_telemetry()
            else:
                self.planned_actions = self.planner.compute_return_path(cur_pos, self.prop_kb.confirmed_safe, self.prop_kb.proven_mines) or []
                action = self.planned_actions.pop(0) if self.planned_actions else ("MOVE", "S")
                rationale = f"Emergency return: actions_left ({self.percept['actions_left']}) <= return_cost ({return_cost}) + 2."
                self._execute_action(action, rationale)
                return self.get_telemetry()

        # -------------------------------------------------------------
        # Case 1: Carrying the file!
        # -------------------------------------------------------------
        if self.percept["has_file"]:
            if cur_pos == MP:
                action = ("EXTRACT",)
                rationale = "At Mission Point with classified file. Executing mission extraction."
                self._execute_action(action, rationale)
                return self.get_telemetry()
            else:
                self.planned_actions = self.planner.compute_return_path(cur_pos, self.prop_kb.confirmed_safe, self.prop_kb.proven_mines) or []
                if not self.planned_actions:
                    self.planned_actions = self.planner.compute_return_path(cur_pos, self.visited, self.prop_kb.proven_mines) or []

                action = self.planned_actions.pop(0) if self.planned_actions else ("MOVE", "S")
                rationale = f"Returning to MP {MP} via proven safe path. Remaining steps: {len(self.planned_actions)}"
                self._execute_action(action, rationale)
                return self.get_telemetry()

        # -------------------------------------------------------------
        # Case 2: In search of the file
        # -------------------------------------------------------------
        # Direct step into file if adjacent and safe
        if self.estimated_file_pos in neighbours(cur_pos) and self.prop_kb.is_safe(*self.estimated_file_pos) and not self.prop_kb.is_mine(*self.estimated_file_pos):
            action = self.planner.step_to_action(cur_pos, self.estimated_file_pos)
            self.planned_actions.clear()
            rationale = f"Classified file identified at adjacent cell {self.estimated_file_pos}. Retrieving file."
            self._execute_action(action, rationale)
            return self.get_telemetry()

        # Follow safe planned route if active
        if self.planned_actions:
            next_action = self.planned_actions[0]
            dr, dc = {"N": (1, 0), "S": (-1, 0), "E": (0, 1), "W": (0, -1)}[next_action[1]]
            nxt_pos = (cur_pos[0] + dr, cur_pos[1] + dc)
            if (self.prop_kb.is_safe(*nxt_pos) or nxt_pos == self.estimated_file_pos) and not self.prop_kb.is_mine(*nxt_pos):
                action = self.planned_actions.pop(0)
                rationale = f"Following BFS safe exploration corridor toward {self.estimated_file_pos}"
                self._execute_action(action, rationale)
                return self.get_telemetry()
            else:
                self.planned_actions.clear()

        # Find safe unvisited frontier
        frontier = self.planner.find_safe_frontier(self.visited, self.prop_kb.confirmed_safe, forbidden_cells=self.prop_kb.proven_mines)

        if frontier:
            best_frontier_cell = self.planner.select_next_frontier_target(
                cur_pos,
                frontier,
                self.prop_kb.confirmed_safe,
                file_prior=self.estimated_file_pos,
                logic_candidates=self.prop_kb.candidate_file_cells,
                actions_left=self.percept["actions_left"],
                forbidden_cells=self.prop_kb.proven_mines,
            )
            if best_frontier_cell is not None:
                self.planned_actions = self.planner.bfs_path(cur_pos, best_frontier_cell, self.prop_kb.confirmed_safe, self.prop_kb.proven_mines) or []
                if self.planned_actions:
                    action = self.planned_actions.pop(0)
                    rationale = f"Navigating to proven safe frontier cell {best_frontier_cell} targeting {self.estimated_file_pos}"
                    self._execute_action(action, rationale)
                    return self.get_telemetry()

        # -------------------------------------------------------------
        # Case 3: Fail-Safe Impasse Resolution (Dead-End)
        # -------------------------------------------------------------
        unvisited_nbrs = [n for n in neighbours(cur_pos) if n not in self.visited and not self.prop_kb.is_mine(*n)]
        if not unvisited_nbrs:
            for v_cell in self.visited:
                cand_nbrs = [n for n in neighbours(v_cell) if n not in self.visited and not self.prop_kb.is_mine(*n)]
                if cand_nbrs:
                    self.planned_actions = self.planner.bfs_path(cur_pos, v_cell, self.prop_kb.confirmed_safe, self.prop_kb.proven_mines) or []
                    if self.planned_actions:
                        action = self.planned_actions.pop(0)
                        rationale = f"Backtracking through safe territory to explore frontier at {v_cell}"
                        self._execute_action(action, rationale)
                        return self.get_telemetry()
            # Complete grid impasse: retreat toward MP
            self.planned_actions = self.planner.compute_return_path(cur_pos, self.prop_kb.confirmed_safe, self.prop_kb.proven_mines) or []
            action = self.planned_actions.pop(0) if self.planned_actions else ("MOVE", "S")
            rationale = "Grid impasse: retreating toward Mission Point."
            self._execute_action(action, rationale)
            return self.get_telemetry()
        else:
            ranked = self.planner.rank_impasse_probes(
                cur_pos,
                unvisited_nbrs,
                self.prop_kb.proven_mines,
                intel_mines=self.intel_suspected_mines,
                intel_clear=self.intel_reliable_clear,
                file_target=self.estimated_file_pos,
            )
            chosen = ranked[0]
            action = self.planner.step_to_action(cur_pos, chosen)
            rationale = f"Impasse probe: Stepping into candidate {chosen} based on minimum risk ranking."
            self._execute_action(action, rationale)
            return self.get_telemetry()

    def get_telemetry(self) -> Dict[str, Any]:
        """Returns structured, real-time telemetry dictionary for the frontend."""
        cur_pos = self.percept["pos"]
        frontier = self.planner.find_safe_frontier(
            self.visited, self.prop_kb.confirmed_safe, forbidden_cells=self.prop_kb.proven_mines
        )

        # Format human-readable last action
        action_str = "None (Start)"
        if self.last_action:
            if self.last_action[0] == "MOVE" and len(self.last_action) > 1:
                dname = {"N": "North", "S": "South", "E": "East", "W": "West"}.get(self.last_action[1], self.last_action[1])
                action_str = f"Move {dname}"
            elif self.last_action[0] == "EXTRACT":
                action_str = "Extract"
            else:
                action_str = " ".join(self.last_action)

        # Determine agent status: Exploring / Returning / Dead / Extracted
        if self.percept.get("last_result") == "EXTRACTED" or (self.percept["mission_over"] and self.percept["agent_alive"] and cur_pos == MP and self.percept["has_file"]):
            agent_status = "Extracted"
        elif not self.percept["agent_alive"]:
            agent_status = "Dead"
        elif self.percept["has_file"]:
            agent_status = "Returning"
        else:
            agent_status = "Exploring"

        # Determine file status: Not Found / Found / Collected
        if self.percept["has_file"] or self.percept.get("last_result") == "EXTRACTED":
            file_status = "Collected"
        elif self.discovered_file is not None:
            file_status = "Found"
        else:
            file_status = "Not Found"

        simple_status = {
            "position": f"Row {cur_pos[0]}, Column {cur_pos[1]}",
            "actions": f"{100 - self.percept['actions_left']} used / {self.percept['actions_left']} remaining",
            "agent_status": agent_status,
            "last_action": action_str,
            "latest_observation": f"{'Tremor' if self.percept['tremor'] else 'No Tremor'} | Signal: {self.percept['signal']}",
            "file_status": file_status,
        }

        return {
            "step_count": self.step_count,
            "pos": list(cur_pos),
            "tremor": bool(self.percept["tremor"]),
            "signal": str(self.percept["signal"]),
            "last_result": str(self.percept["last_result"]),
            "agent_alive": bool(self.percept["agent_alive"]),
            "has_file": bool(self.percept["has_file"]),
            "actions_left": int(self.percept["actions_left"]),
            "actions_used": int(100 - self.percept["actions_left"]),
            "mission_over": bool(self.percept["mission_over"]),
            "last_action": list(self.last_action) if self.last_action else None,
            "last_rationale": self.last_rationale,
            "simple_status": simple_status,
            "simple_events": self.simple_events[-25:],
            "discovered_mines": [list(c) for c in sorted(self.prop_kb.proven_mines)],
            "discovered_file": list(self.discovered_file) if self.discovered_file else None,
            "grid": {
                "visited": [list(c) for c in sorted(self.visited)],
                "proven_safe": [list(c) for c in sorted(self.prop_kb.confirmed_safe)],
                "proven_mines": [list(c) for c in sorted(self.prop_kb.proven_mines)],
                "candidate_file_cells": [list(c) for c in sorted(self.prop_kb.candidate_file_cells)],
                "planned_path": self._get_planned_coordinates(),
                "frontier": [list(c) for c in sorted(frontier)],
                "estimated_file_pos": list(self.estimated_file_pos),
            },
            "ml": self.ml_telemetry,
            "recent_deductions": self.recent_deductions[-8:],
            "recent_proofs": self.recent_proofs[-5:],
            "summary": self.sim.summary() if self.percept["mission_over"] else None,
        }

    def run_to_completion(self) -> Dict[str, Any]:
        """Runs the agent through the complete mission loop until mission_over."""
        while not self.percept["mission_over"]:
            self.step()

        summary = self.sim.summary()
        self.proof_engine.log_mission_summary(summary)
        self.proof_engine.write_to_file("reports/trace.log")
        self.proof_engine.write_to_file("trace.log")
        return summary


def run(sim):
    """Entry point invoked by tournament evaluation runner."""
    agent = AutonomousAgent(sim)
    return agent.run_to_completion()
