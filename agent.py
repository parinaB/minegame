"""Autonomous Minefield Navigation Agent for Operation Dead Drop.

Adheres strictly to the organisers' simulator interface:
    run(sim)
Coordinates pre-mission ML intelligence, Level 1 Propositional reasoning,
Level 2 First-Order Logic proof generation, and safe BFS tactical planning.
"""

import os
from typing import Optional, Set, Tuple

from sim import MP, SIZE, neighbours, manhattan
from ml.intel_classifier import IntelClassifier
from ml.multilateration import MultilaterationEstimator
from ml.ping_clustering import PingClusterer
from core.kb import PropositionalKB
from core.fol import FOLKnowledgeBase, Predicate
from core.planner import PathPlanner
from core.proof import ProofEngine


def run(sim):
    """Entry point invoked by the tournament/practice evaluation runner."""
    proof_engine = ProofEngine()
    proof_engine.log_header(getattr(sim, "name", "Battlefield"))

    # 1. Pre-Mission Intelligence & Geolocation Suite
    intel_clf = IntelClassifier().fit(sim.data_path("intel_history.csv"))
    multi_est = MultilaterationEstimator().fit(sim.data_path("ping_calibration.csv"))
    ping_clust = PingClusterer()

    # Default file target estimate: center of grid
    estimated_file_pos: Tuple[int, int] = (SIZE, SIZE)

    # Multi-modal sensing: Listening Posts
    lp_path = sim.map_path("listening_posts.csv")
    if os.path.exists(lp_path):
        lp_cell, lp_sse, lp_conf, _ = multi_est.multilaterate(lp_path)
        estimated_file_pos = lp_cell
        proof_engine.log_ml_inference(
            "MULTILATERATION",
            f"Estimated file at {lp_cell} with RSSI residual SSE={lp_sse:.3f} (confidence={lp_conf*100:.1f}%)"
        )

    # Multi-modal sensing: SIGINT Pings
    pings_path = sim.map_path("sigint_pings.csv")
    if os.path.exists(pings_path):
        ping_cell, centroid, conf, _ = ping_clust.cluster_pings(pings_path)
        proof_engine.log_ml_inference(
            "PING_CLUSTERING",
            f"DBSCAN isolated primary cluster at {ping_cell} (centroid={centroid}) with {conf*100:.1f}% confidence"
        )
        # If multilateration was missing, use ping cluster
        if not os.path.exists(lp_path):
            estimated_file_pos = ping_cell

    # Multi-modal sensing: Live Intel
    live_intel_path = sim.map_path("intel_live.csv")
    intel_reliable_clear: Set[Tuple[int, int]] = set()
    intel_suspected_mines: Set[Tuple[int, int]] = set()

    if os.path.exists(live_intel_path):
        import pandas as pd
        df_live = pd.read_csv(live_intel_path)
        df_evaluated = intel_clf.evaluate_live_reports(df_live, use_cost_threshold=True)
        for _, row in df_evaluated.iterrows():
            cell = (int(row["row"]), int(row["col"]))
            if row["is_reliable"]:
                if row["claim"] == "CLEAR":
                    intel_reliable_clear.add(cell)
                elif row["claim"] == "MINE":
                    intel_suspected_mines.add(cell)
                proof_engine.log_ml_inference(
                    "INTEL_CLASSIFIER",
                    f"Report {row['report_id']} ({row['claim']} at {cell}): Trusted (P={row['prob_accurate']:.3f})"
                )

    # 2. Reasoning & Planning Engine Initialization
    prop_kb = PropositionalKB(size=SIZE)
    fol_kb = FOLKnowledgeBase(size=SIZE)
    planner = PathPlanner(size=SIZE)

    # 3. Execution Simulation Loop
    percept = sim.reset()
    visited: Set[Tuple[int, int]] = {percept["pos"]}
    planned_actions = []
    step_count = 0

    while not percept["mission_over"]:
        step_count += 1
        cur_pos = percept["pos"]
        visited.add(cur_pos)

        # Log incoming percept
        proof_engine.log_percept(
            step_count, cur_pos, percept["tremor"], percept["signal"], percept["actions_left"]
        )

        # A. Deductive Logic Knowledge Updates
        prev_safe_count = len(prop_kb.confirmed_safe)
        prop_kb.tell_percept(cur_pos, percept["tremor"], percept["signal"])

        # Update FOL Engine
        if not percept["tremor"]:
            fol_kb.tell(Predicate("NoTremor", cur_pos))
            proof_engine.log_proof(
                cur_pos,
                "SAFETY_ORIGIN",
                "NoTremorSafetyRule",
                [f"Observed Tremor=False at {cur_pos}", f"All cardinal neighbours {neighbours(cur_pos)} confirmed safe"]
            )
        if percept["signal"] == "STRONG":
            fol_kb.tell(Predicate("StrongSignal", cur_pos))
            proof_engine.log_proof(
                cur_pos,
                "SIGNAL_PROXIMITY",
                "StrongSignalRule",
                [f"Observed STRONG signal at {cur_pos}", "File is at Manhattan distance 1"]
            )

        # Discard any intel contradictory to sensor truth
        for nbr in neighbours(cur_pos):
            if not percept["tremor"] and nbr in intel_suspected_mines:
                intel_suspected_mines.remove(nbr)
                proof_engine.log_proof(
                    nbr,
                    "SAFE (INTEL OVERRIDDEN)",
                    "SensorTruthOverride",
                    [f"Sensor Tremor=False at {cur_pos} directly refutes prior intel claiming mine at {nbr}"]
                )

        # Check if new safe cells were derived
        if len(prop_kb.confirmed_safe) > prev_safe_count:
            # Candidate file position refinement from signal constraints
            if prop_kb.candidate_file_cells:
                # If candidate file cells are narrowed, update target
                if len(prop_kb.candidate_file_cells) == 1:
                    estimated_file_pos = next(iter(prop_kb.candidate_file_cells))
                elif estimated_file_pos not in prop_kb.candidate_file_cells:
                    # Pick candidate closest to ML estimate
                    estimated_file_pos = min(
                        prop_kb.candidate_file_cells,
                        key=lambda c: manhattan(c, estimated_file_pos)
                    )

        # B. Strategic Tactical Decision Policy
        # -------------------------------------------------------------
        # Case 1: Carrying the file!
        # -------------------------------------------------------------
        if percept["has_file"]:
            if cur_pos == MP:
                action = ("EXTRACT",)
                rationale = "At Mission Point with classified file. Executing mission extraction."
                proof_engine.log_action(action, "EXTRACTED", cur_pos, rationale)
                percept = sim.step(action)
                continue
            else:
                # Return immediately to MP via shortest proven safe path
                planned_actions = planner.bfs_path(cur_pos, MP, prop_kb.confirmed_safe)
                if not planned_actions:
                    # Fallback through visited cells (guaranteed safe)
                    planned_actions = planner.bfs_path(cur_pos, MP, visited)

                action = planned_actions.pop(0) if planned_actions else ("MOVE", "S")
                rationale = f"Returning to MP {MP} via proven safe path. Remaining path length: {len(planned_actions)}"
                percept = sim.step(action)
                proof_engine.log_action(action, percept["last_result"], percept["pos"], rationale)
                continue

        # -------------------------------------------------------------
        # Case 2: In search of the file
        # -------------------------------------------------------------
        # If current position is adjacent to candidate file and candidate file is safe, step directly onto it
        if estimated_file_pos in neighbours(cur_pos) and prop_kb.is_safe(*estimated_file_pos):
            action = planner.step_to_action(cur_pos, estimated_file_pos)
            planned_actions.clear()
            rationale = f"Classified file identified at adjacent cell {estimated_file_pos}. Retrieving file."
            percept = sim.step(action)
            proof_engine.log_action(action, percept["last_result"], percept["pos"], rationale)
            continue

        # If a pre-planned route through safe cells is in progress, check if next step is still valid
        if planned_actions:
            next_action = planned_actions[0]
            # Verify planned move is safe
            dr, dc = {"N": (1, 0), "S": (-1, 0), "E": (0, 1), "W": (0, -1)}[next_action[1]]
            nxt_pos = (cur_pos[0] + dr, cur_pos[1] + dc)
            if prop_kb.is_safe(*nxt_pos) or nxt_pos == estimated_file_pos:
                action = planned_actions.pop(0)
                rationale = f"Following BFS safe exploration corridor toward {estimated_file_pos}"
                percept = sim.step(action)
                proof_engine.log_action(action, percept["last_result"], percept["pos"], rationale)
                continue
            else:
                planned_actions.clear()

        # Find safe unvisited frontier
        frontier = planner.find_safe_frontier(visited, prop_kb.confirmed_safe)

        if frontier:
            best_frontier_cell = planner.select_next_frontier_target(
                cur_pos, frontier, estimated_file_pos, prop_kb.confirmed_safe
            )
            if best_frontier_cell is not None:
                planned_actions = planner.bfs_path(cur_pos, best_frontier_cell, prop_kb.confirmed_safe)
                if planned_actions:
                    action = planned_actions.pop(0)
                    rationale = f"Navigating to proven safe frontier cell {best_frontier_cell} targeting {estimated_file_pos}"
                    percept = sim.step(action)
                    proof_engine.log_action(action, percept["last_result"], percept["pos"], rationale)
                    continue

        # -------------------------------------------------------------
        # Case 3: Fail-Safe Impasse Resolution (Dead-End)
        # -------------------------------------------------------------
        # If no proven safe frontier exists, evaluate unvisited neighbours
        unvisited_nbrs = [n for n in neighbours(cur_pos) if n not in visited and not prop_kb.is_mine(*n)]
        if not unvisited_nbrs:
            # Backtrack to any visited cell with unvisited neighbours
            for v_cell in visited:
                cand_nbrs = [n for n in neighbours(v_cell) if n not in visited and not prop_kb.is_mine(*n)]
                if cand_nbrs:
                    planned_actions = planner.bfs_path(cur_pos, v_cell, prop_kb.confirmed_safe)
                    if planned_actions:
                        action = planned_actions.pop(0)
                        rationale = f"Backtracking through safe territory to explore frontier at {v_cell}"
                        percept = sim.step(action)
                        proof_engine.log_action(action, percept["last_result"], percept["pos"], rationale)
                        break
            else:
                # Complete grid impasse: take lowest risk available move
                action = ("MOVE", "N")
                percept = sim.step(action)
        else:
            # Rank candidates: prioritize ML-endorsed clear cells or target direction
            unvisited_nbrs.sort(key=lambda c: (
                c in intel_suspected_mines,
                c not in intel_reliable_clear,
                manhattan(c, estimated_file_pos)
            ))
            chosen = unvisited_nbrs[0]
            action = planner.step_to_action(cur_pos, chosen)
            rationale = f"Impasse probe: Stepping into candidate {chosen} based on minimum risk ranking."
            percept = sim.step(action)
            proof_engine.log_action(action, percept["last_result"], percept["pos"], rationale)

    # Post-mission summary and trace persistence
    summary = sim.summary()
    proof_engine.log_mission_summary(summary)
    proof_engine.write_to_file("reports/trace.log")
    proof_engine.write_to_file("trace.log")
