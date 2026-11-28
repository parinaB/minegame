# Operation DEAD DROP: Autonomous Minefield Navigation Agent

Autonomous Python agent for an $8 \times 8$ battlefield containing hidden mines and a classified file. The agent leverages machine learning, first-principles logical reasoning, and optimal path planning to retrieve the file and return safely to Mission Point (MP) within 100 actions.

Includes a futuristic **Mission Control Dashboard** web interface for interactive step-by-step and automated visualization.

---

## 1. Quick Start & Execution

### Launch Mission Control Dashboard (Web UI)
```bash
python server.py --port 8000
```
Open **http://127.0.0.1:8000** in your browser to interactively control the agent, step through actions, view live FOL proofs, and monitor the 8×8 radar grid.

### Run Practice Missions (CLI)
```bash
# Run Map A
python run_practice.py map_A

# Run Map B with full action trace
python run_practice.py map_B --trace
```

### Run Comprehensive Automated Test Suite
```bash
python -m unittest discover tests
```
Runs all 49 automated unit and integration tests across Propositional logic, FOL, Machine Learning, Path Planning, End-to-End simulations, and the Frontend API.

---

## 2. Project Architecture & Components

```
minegame/
├── agent.py                      # AutonomousAgent class & tournament entry point (run(sim))
├── sim.py                        # Battlefield simulator (unmodified)
├── server.py                     # FastAPI REST API & static web server
├── run_practice.py               # Practice runner and map renderer
├── PLAN.md                       # Comprehensive reconnaissance & architecture plan
├── README.md                     # Project documentation
│
├── frontend/                     # Mission Control Dashboard web interface
│   ├── index.html                # Semantic tactical HUD layout
│   ├── style.css                 # Dark cyberpunk command center styling
│   └── app.js                    # Interactive radar grid renderer & controller
│
├── core/                         # Logical reasoning & planning engines
│   ├── kb.py                     # Level 1: Propositional KB with DPLL & Unit Propagation
│   ├── fol.py                    # Level 2: First-Order Logic (Unification, Chaining)
│   ├── proof.py                  # Step-by-step proof justification & trace recorder
│   └── planner.py                # Safe BFS pathfinding & frontier exploration
│
├── ml/                           # Machine learning suite
│   ├── intel_classifier.py       # Cost-sensitive reliability classifier for live intel
│   ├── multilateration.py        # Path loss calibration & listening post multilateration
│   ├── ping_clustering.py        # DBSCAN clustering for SIGINT ping geolocation
│   └── ml_suite.py               # Unified ML integration and sensor fusion
│
├── data/                         # Historical calibration & intelligence data
│   ├── intel_history.csv
│   └── ping_calibration.csv
│
├── maps/                         # Map definitions and tactical observation data
│   ├── map_A.json / map_A/
│   └── map_B.json / map_B/
│
├── reports/                      # Evaluation reports & generated logs
│   ├── ml_report.md              # Technical ML report (3-way split, ROC, confusion matrix)
│   └── trace.log                 # Human-readable execution & proof trace
│
└── tests/                        # Automated unit & integration test suite (49 tests)
    ├── test_kb.py                # Propositional logic & DPLL verification (12 tests)
    ├── test_fol.py               # First-order logic unification & chaining (10 tests)
    ├── test_ml.py                # ML classification, multilateration & clustering (9 tests)
    ├── test_planner.py           # Path planning, return routing & budget checks (8 tests)
    ├── test_agent.py             # End-to-end integration tests on Map A and B (2 tests)
    └── test_frontend_api.py      # Frontend FastAPI REST integration tests (8 tests)
```

---

## 3. Subsystem Overview

### Level 1: Propositional Logic (`core/kb.py`)
- Built completely from scratch without external solvers.
- Models atomic propositions $M_{r,c}$ (mine), $T_{r,c}$ (tremor), $S_{r,c}$ (signals), and safe cells.
- Implements Unit Propagation and recursive DPLL refutation for $KB \models \alpha$.
- Guaranteed base clearance at MP $(1, 1)$, $(1, 2)$, $(2, 1)$ initialized as axioms.
- Fast-path sensor inference: $\neg \text{Tremor} \implies$ all cardinal neighbours proven safe immediately.

### Level 2: First-Order Logic (`core/fol.py`)
- First-order term representation: Variables (`?x`), Constants, and Predicates.
- Unification algorithm with occurs-check.
- Forward Chaining (`FOL-FC-Ask`) propagates new sensor percepts to derive new safe cells.
- Backward Chaining (`FOL-BC-Ask`) verifies safety goals and derives human-readable proof trees.

### Machine Learning Suite (`ml/`)
- **Intel Reliability Classifier:** 3-way train/validation/test split ($70/15/15$) with an asymmetric cost-sensitive threshold ($\tau^* = 0.93$) optimizing $J(\tau) = 50 \cdot FP + 1 \cdot FN$. Achieves $100\%$ precision on untouched test data ($0$ false positives, $94.3\%$ risk reduction).
- **Calibrated RF Multilateration:** Inverse path-loss model ($R^2 = 0.982$) combined with discrete least-squares multilateration localizes the classified file with 100% accuracy on practice maps. Gracefully handles $< 3$ posts.
- **SIGINT Density Clustering:** DBSCAN filters out decoy pings and calculates robust cluster medians matching the exact file position.
- **Multi-Modal Fusion:** Combines sensor hypotheses and enforces distance-conflict penalties when estimates diverge.

### Tactical Navigation (`core/planner.py`)
- Optimal BFS pathfinder restricted strictly to provably safe cells ($0\%$ mine detonation risk).
- Heuristic frontier explorer balances traversal distance with proximity to the ML-predicted target.
- Round-trip budget check (`can_explore_safely`) and emergency return trigger ensure the agent preserves enough actions to safely extract.
- Immediate extraction protocol backtracks along cleared territory to MP $(1, 1)$ upon file acquisition.

---

## 4. Benchmark Performance

| Evaluation Metric | Map A | Map B | Budget Limit |
| :--- | :--- | :--- | :--- |
| **Mission Outcome** | **EXTRACTED** | **EXTRACTED** | Mandatory |
| **Agent Survival** | **ALIVE** | **ALIVE** | Mandatory |
| **Casualties** | **0** | **0** | Mandatory |
| **Actions Expended** | **15 actions** | **33 actions** | $\le 100$ actions |
| **Execution Duration** | **$< 0.15$ s** | **$< 0.20$ s** | $\le 30.0$ s |
| **Automated Test Suite** | 49/49 Passed | 49/49 Passed | $100\%$ pass |
