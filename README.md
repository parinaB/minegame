# Operation DEAD DROP: Autonomous Minefield Navigation Agent

Autonomous Python agent for an $8 \times 8$ battlefield containing hidden mines and a classified file. The agent leverages machine learning, first-principles logical reasoning, and optimal path planning to retrieve the file and return safely to Mission Point (MP) within 100 actions.

---

## 1. Quick Start & Execution

### Run Practice Missions
```bash
# Run Map A
python run_practice.py map_A

# Run Map B with full action trace
python run_practice.py map_B --trace
```

### Run Comprehensive Test Suite
```bash
python -m unittest discover tests
```

---

## 2. Project Architecture & Components

```
minegame/
├── agent.py                      # Main agent entry point (run(sim))
├── sim.py                        # Battlefield simulator (unmodified)
├── run_practice.py               # Practice runner and map renderer
├── PLAN.md                       # Comprehensive reconnaissance & architecture plan
├── README.md                     # Project documentation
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
│   └── ping_clustering.py        # DBSCAN clustering for SIGINT ping geolocation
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
│   ├── ml_report.md              # One-page ML technical report
│   └── trace.log                 # Human-readable execution & proof trace
│
└── tests/                        # Automated unit & integration test suite
    ├── test_kb.py                # Propositional logic & DPLL verification
    ├── test_fol.py               # First-order logic unification & chaining tests
    ├── test_ml.py                # ML classification, multilateration & clustering tests
    └── test_agent.py             # End-to-end integration tests on Map A and B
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
- **Intel Reliability Classifier:** Trained on `intel_history.csv` with an asymmetric cost-sensitive threshold ($\tau^* = 0.82$) to protect against catastrophic false positive "CLEAR" predictions.
- **Calibrated RF Multilateration:** Inverse path-loss model ($R^2 = 0.974$) combined with grid least-squares multilateration localizes the classified file with 100% accuracy on practice maps.
- **SIGINT Density Clustering:** DBSCAN filters out decoy pings and calculates robust cluster medians matching the exact file position.

### Tactical Navigation (`core/planner.py`)
- Optimal BFS pathfinder restricted strictly to provably safe cells ($0\%$ mine detonation risk).
- Heuristic frontier explorer balances traversal distance with proximity to the ML-predicted target.
- Immediate extraction protocol backtracks along cleared territory to MP $(1, 1)$ upon file acquisition.

---

## 4. Benchmark Performance

| Evaluation Metric | Map A | Map B | Budget Limit |
| :--- | :--- | :--- | :--- |
| **Mission Outcome** | **EXTRACTED** | **EXTRACTED** | Mandatory |
| **Agent Survival** | **ALIVE** | **ALIVE** | Mandatory |
| **Actions Expended** | **15 actions** | **33 actions** | $\le 100$ actions |
| **Execution Duration** | **$< 0.15$ s** | **$< 0.20$ s** | $\le 30.0$ s |
| **Unit Test Suite** | 16/16 Passed | 16/16 Passed | $100\%$ pass |
