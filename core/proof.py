"""Proof and Execution Trace Engine for Operation Dead Drop.

Records every percept observation, logical deduction, ML probability assessment,
and movement decision into a structured, human-readable trace.log.
"""

from typing import Any, Dict, List, Optional, Tuple


class ProofEngine:
    def __init__(self):
        self.entries: List[str] = []
        self.action_counter = 0

    def log_header(self, mission_name: str):
        self.entries.append("=" * 80)
        self.entries.append(f"OPERATION DEAD DROP — EXECUTION & PROOF TRACE: {mission_name}")
        self.entries.append("=" * 80)

    def log_percept(self, step_idx: int, pos: Tuple[int, int], tremor: bool, signal: str, actions_left: int):
        line = (
            f"\n[STEP {step_idx:03d} - PERCEPT] Position: {pos} | Tremor: {tremor} | "
            f"Signal: {signal} | Actions Remaining: {actions_left}"
        )
        self.entries.append(line)

    def log_proof(self, target_cell: Tuple[int, int], status: str, rule: str, premises: List[str], theta: Optional[Dict] = None):
        subst_str = f" with substitutions {theta}" if theta else ""
        premise_str = "; ".join(premises)
        entry = (
            f"  |-- [LOGIC PROOF] Cell {target_cell} is proven {status.upper()}.\n"
            f"  |   Applied Rule: '{rule}'{subst_str}\n"
            f"  |   Justifying Premises: {premise_str}"
        )
        self.entries.append(entry)

    def log_fol_proof(self, proof_step: Any):
        """Logs a hierarchical First-Order Logic proof step into the execution trace."""
        if hasattr(proof_step, "format_proof"):
            self.entries.append(proof_step.format_proof(indent=1))
        else:
            self.entries.append(f"  |-- [FOL PROOF] {proof_step}")

    def log_ml_inference(self, component: str, details: str):
        self.entries.append(f"  |-- [ML INFERENCE - {component}] {details}")

    def log_action(self, action: Tuple[str, ...], result: str, pos: Tuple[int, int], rationale: str):
        self.action_counter += 1
        entry = (
            f"  |-- [ACTION {self.action_counter:03d}] {action} -> Result: {result} at {pos}\n"
            f"  |   Decision Rationale: {rationale}"
        )
        self.entries.append(entry)

    def log_mission_summary(self, summary: Dict[str, Any]):
        self.entries.append("\n" + "=" * 80)
        self.entries.append("MISSION SUMMARY:")
        for k, v in summary.items():
            self.entries.append(f"  {k}: {v}")
        self.entries.append("=" * 80)

    def write_to_file(self, filepath: str = "reports/trace.log"):
        with open(filepath, "w") as f:
            f.write("\n".join(self.entries) + "\n")
