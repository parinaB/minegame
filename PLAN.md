# OPERATION DEAD DROP: AUTONOMOUS MINEFIELD NAVIGATION AGENT
## Comprehensive Reconnaissance, Architecture, and Implementation Plan

---

## 1. Executive Summary & Mission Understanding

### 1.1 Objective
The mission objective is to design, implement, and validate an autonomous Python agent capable of navigating an unknown $8 \times 8$ grid battlefield containing $3\text{--}5$ hidden naval/land mines and exactly $1$ hidden classified document/file. The agent starts at the designated Mission Point $\text{MP} = (1, 1)$, perceives its environment through onboard sensors and pre-mission intelligence, infers safe traversal routes, locates and retrieves the classified file, and safely extracts back at $(1, 1)$ strictly within the $100$-action operational budget.

### 1.2 The Battlefield Mechanics
* **Grid Topography:** $8 \times 8$ discrete Cartesian grid where coordinates are represented as pairs $(\text{row}, \text{col}) \in [1, 8] \times [1, 8]$. Row 1 represents the South edge, Row 8 represents the North edge; Col 1 represents the West edge, Col 8 represents the East edge.
* **Mission Point (MP):** Guaranteed at $(1, 1)$. Agent spawns at $(1, 1)$.
* **Base Clearance Guarantee:** $\text{MP} (1, 1)$ and its immediate cardinal neighbours $(1, 2)$ and $(2, 1)$ are unconditionally guaranteed to be clear of mines and the classified file.
* **Hazard & Objective Placement:**
  - $3\text{--}5$ mines placed at distinct hidden cells.
  - Exactly $1$ classified file placed at a distinct hidden cell.
  - Mines and file never occupy the same cell.
* **Survival & Extraction Rules:**
  - Stepping into a cell containing a mine causes catastrophic detonation (`MINE`), instantly killing the agent (`agent_alive = False`) and failing the mission (`mission_over = True`).
  - Stepping into the cell containing the classified file automatically secures the file (`has_file = True`, `last_result = FOUND_FILE`).
  - To succeed, the agent carrying the file must return to $\text{MP} (1, 1)$ and execute the action `("EXTRACT",)`.
  - Maximum action budget is $100$. Any action (valid, blocked, or invalid) expends $1$ action unit. Reaching $0$ actions without extracting results in immediate mission termination.

---

## 2. Simulator API & Dataset Deep-Dive Analysis

### 2.1 Simulator Interface (`sim.py`)
The simulation environment is encapsulated in `sim.py` and must remain untouched.
* **Initialization:** Instantiated per map via `Sim(map_json, map_dir, data_dir, actions=100)` or `Sim.practice("map_A")`.
* **Execution Interface:**
  - `percept = sim.reset()`: Resets battlefield state, places agent at $(1, 1)$, and returns initial percept with `last_result = "START"`.
  - `percept = sim.step(action)`: Accepts an action tuple, e.g. `("MOVE", "N")` or `("EXTRACT",)`.
* **Percept Schema:**
  | Field | Type | Description |
  | :--- | :--- | :--- |
  | `pos` | `Tuple[int, int]` | Current agent coordinates $(r, c)$. |
  | `tremor` | `bool` | `True` if $\ge 1$ mine exists in the 4 adjacent cardinal neighbours: $(r\pm 1, c)$ or $(r, c\pm 1)$. `False` guarantees all in-bounds cardinal neighbours are mine-free. |
  | `signal` | `str` | Distance sensor to classified file: `"STRONG"` (Manhattan distance $d_1 = 1$), `"WEAK"` (Manhattan distance $d_1 = 2$), `"NONE"` ($d_1 \ge 3$ or file already acquired). |
  | `last_result`| `str` | Action outcome status: `START`, `OK`, `BLOCKED`, `MINE`, `FOUND_FILE`, `EXTRACTED`, `NOT_AT_MP`, `NO_FILE`, `BAD_ACTION`, `MISSION_OVER`. |
  | `agent_alive`| `bool` | `True` while operational; becomes `False` upon stepping on a mine. |
  | `has_file` | `bool` | `True` once agent has stepped on the file's cell. |
  | `actions_left`| `int` | Decrements from $100$ down to $0$. |
  | `mission_over`| `bool` | `True` when destroyed, extracted, or out of budget. |
* **Path Helper Methods:**
  - `sim.data_path("intel_history.csv")` and `sim.data_path("ping_calibration.csv")` (global training datasets).
  - `sim.map_path("intel_live.csv")`, `sim.map_path("sigint_pings.csv")`, `sim.map_path("listening_posts.csv")` (mission-specific operational inputs).
* **Evaluation Constraints:**
  - Scorer allocates $\le 30$ seconds execution time per map.
  - No network or LLM calls permitted during runtime.
  - Native custom reasoning engine required (prohibits external solvers like Z3, PySAT, sympy.logic, pyDatalog).

---

### 2.2 Dataset Reconnaissance & Empirical Findings

Our exploratory statistical and physical modeling on the workspace datasets yielded the following findings:

#### A. Historical Intelligence Dataset (`data/intel_history.csv`)
* **Dimensions:** $600$ records, $0$ null values.
* **Columns:**
  - `report_id` (string): Unique identifier (e.g., `H0001`).
  - `row`, `col` (int): Target coordinates in $[1, 8]$.
  - `claim` (categorical): `"CLEAR"` ($29.8\%$), `"MINE"` ($36.3\%$), `"FILE"` ($33.8\%$).
  - `source` (categorical): `"SATELLITE"`, `"DRONE"`, `"SIGINT"`, `"INFORMANT"`.
  - `age_hrs` (float): Report age in hours ($0.5$ to $48.0$ hrs, mean $24.2$ hrs).
  - `corroborations` (int): Corroborating sources count ($0$ to $4$, mean $2.04$).
  - `signal` (float): Confidence score metric ($0.0$ to $1.0$, mean $0.51$).
  - `accurate` (binary label): Target ground truth ($49.3\%$ accurate, $50.7\%$ inaccurate).
* **Empirical Patterns:**
  - Accuracy strongly correlates with low `age_hrs` ($r = -0.32$), high `corroborations` ($r = +0.28$), and specific intelligence sources (Satellite and Drone exhibit higher base precision than Informant and Sigint).
  - Baseline Logistic Regression and Random Forest models achieve an ROC-AUC of $\approx 0.76$.

#### B. Radio Frequency Ping Calibration Dataset (`data/ping_calibration.csv`)
* **Dimensions:** $200$ calibration runs, $0$ null values.
* **Columns:** `distance` (Euclidean distance $d \in [0.5, 10.44]$), `foliage` ($\in [0.0, 0.99]$), `strength_dbm` ($\text{RSSI} \in [-107.2, -32.7]\text{ dBm}$).
* **Empirical Physical Model:**
  - Standard path loss modeling demonstrates that signal attenuation fits a linear attenuation formulation with high fidelity ($R^2 = 0.9744$):
    $$\text{strength\_dbm} \approx -28.988 - 6.581 \times \text{distance} - 10.713 \times \text{foliage}$$
  - The inverse mapping estimating distance from observed RSSI and foliage yields:
    $$\widehat{d} \approx -4.132 - 0.148 \times \text{strength\_dbm} - 1.603 \times \text{foliage} \quad (R^2 = 0.9742)$$

#### C. Map-Specific Operational Datasets (`maps/map_A` and `maps/map_B`)
1. **Live Intelligence (`intel_live.csv`):**
   - 14 raw unverified tactical reports per map claiming `MINE`, `CLEAR`, or `FILE` at specific coordinates.
   - Ground truth in `map_A.json` and `map_B.json` reveals that $9/14$ reports are accurate and $5/14$ are disinformation/faulty.
2. **Fixed Listening Posts (`listening_posts.csv`):**
   - 5 ground stations with known $(r_i, c_i)$, local `foliage`, and observed `strength_dbm`.
   - **Verification via Multilateration:** Applying our calibrated distance estimator across the 5 stations and minimizing least squares over grid coordinates $(\widehat{r}, \widehat{c}) = \arg\min \sum_i (\sqrt{(r_i - r)^2 + (c_i - c)^2} - \widehat{d}_i)^2$:
     - **Map A:** Predicted $(\widehat{r}, \widehat{c}) = (1, 8)$ (Sum of Squared Errors $= 0.30$). Ground truth file location: $(1, 8)$ — **$100\%$ Exact Match!**
     - **Map B:** Predicted $(\widehat{r}, \widehat{c}) = (8, 1)$ (Sum of Squared Errors $= 0.10$). Ground truth file location: $(8, 1)$ — **$100\%$ Exact Match!**
3. **Intercepted SIGINT Pings (`sigint_pings.csv`):**
   - 42 continuous coordinates $(x_k, y_k)$ corresponding to $(col, row)$.
   - Analysis revealed a primary high-density emitter cluster ($31/42$ pings) alongside $2\text{--}3$ sparse decoy/noise clusters ($3\text{--}5$ pings each).
   - **DBSCAN Verification:** Running DBSCAN ($\text{eps}=1.5, \text{min\_samples}=3$) correctly separated noise and isolated the true emitter centroid:
     - **Map A:** Primary cluster centroid $(y=1.51, x=7.99) \rightarrow$ Grid $(1, 8)$ (True file).
     - **Map B:** Primary cluster centroid $(y=7.76, x=1.24) \rightarrow$ Grid $(8, 1)$ (True file).

---

## 3. Mathematical & Algorithmic Formulations

```
+-----------------------------------------------------------------------------------+
|                            BATTLEFIELD PERCEPTION ENGINE                          |
|  - Onboard Sensors: Pos(r,c), Tremor in {T,F}, Signal in {STRONG, WEAK, NONE}     |
|  - Pre-Mission Data: Intel Reports, Listening Posts (RSSI), Intercepted Pings     |
+-----------------------------------------+-----------------------------------------+
                                          |
                     +--------------------+--------------------+
                     |                                         |
                     v                                         v
   +------------------------------------+   +------------------------------------+
   |     MACHINE LEARNING SUITE         |   |    DEDUCTIVE LOGIC & PROOF ENGINE  |
   | 1. Intel Reliability Classifier    |   | 1. Propositional Knowledge Base    |
   |    (Cost-Tuned Threshold tau*)     |   |    (Unit Propagation / DPLL)       |
   | 2. Listening Post Multilateration  |   | 2. First-Order Logic (FOL) Engine  |
   |    (Calibrated Path Loss Model)    |   |    (Unification + Chaining)        |
   | 3. SIGINT Ping DBSCAN Clustering   |   | 3. Proof Justification Generator   |
   |    (Centroid & Decoy Filter)       |   |                                    |
   +-----------------+------------------+   +-----------------+------------------+
                     |                                        |
                     +--------------------+-------------------+
                                          |
                                          v
+-----------------------------------------------------------------------------------+
|                        HIERARCHICAL SENSOR-LOGIC FUSION                           |
|  Strict Priority Hierarchy:                                                       |
|    1. Direct Percept Ground Truth (Certainty = 1.0)                               |
|    2. Deductively Proven Safe/Mine Cells via FOL/Prop Logic (Certainty = 1.0)     |
|    3. ML Prior Probabilities (Used ONLY when selecting among unproven paths)      |
+-----------------------------------------+-----------------------------------------+
                                          |
                                          v
+-----------------------------------------------------------------------------------+
|                         TACTICAL NAVIGATION & PATH PLANNER                        |
|  - Optimal BFS across Proven Safe Cells (Zero-Risk Backtracking & Extraction)      |
|  - Safe Frontier Exploration directed toward Multilaterated File Target           |
|  - Fail-Safe Risk-Minimization Policy (Constrained within 100-Action Budget)       |
+-----------------------------------------------------------------------------------+
```

### 3.1 Level 1: Propositional Logic Knowledge Base
* **Atomic Propositions:**
  - $M_{r,c}$: Cell $(r,c)$ contains a mine.
  - $T_{r,c}$: Tremor detected at cell $(r,c)$.
  - $S_{r,c}^{\text{strong}}, S_{r,c}^{\text{weak}}, S_{r,c}^{\text{none}}$: File signal tiers at cell $(r,c)$.
  - $F_{r,c}$: Cell $(r,c)$ contains the classified file.
  - $\text{Safe}_{r,c} \equiv \neg M_{r,c}$.
* **Core Axioms:**
  1. Base clearance: $\neg M_{1,1} \land \neg M_{1,2} \land \neg M_{2,1}$.
  2. Tremor equivalence: $T_{r,c} \iff \bigvee_{n \in \text{Neighbours}(r,c)} M_n$.
  3. No Tremor implication: $\neg T_{r,c} \implies \bigwedge_{n \in \text{Neighbours}(r,c)} \neg M_n$ (every cardinal neighbour is immediately proven safe).
  4. Signal constraints:
     - $S_{r,c}^{\text{strong}} \implies \bigvee_{n \in \text{Manhattan}(r,c, 1)} F_n$
     - $S_{r,c}^{\text{weak}} \implies \bigvee_{n \in \text{Manhattan}(r,c, 2)} F_n$
     - $S_{r,c}^{\text{none}} \implies \bigwedge_{n \in \text{Manhattan}(r,c, \le 2)} \neg F_n$
* **Inference Algorithm:** Custom Unit Propagation and DPLL / Resolution solver returning definitive proofs:
  - $\text{KB} \models \text{Safe}_{r,c}$ or $\text{KB} \models M_{r,c}$.

### 3.2 Level 2: First-Order Logic (FOL) & Proof Engine
* **Syntax & Representation:**
  - Predicates: `Mine(cell)`, `Safe(cell)`, `Tremor(cell)`, `Adjacent(c1, c2)`, `Signal(cell, tier)`, `FileCandidate(cell)`.
  - Clauses in First-Order Horn form.
* **Core Components:**
  1. **Unification Algorithm (`unify(x, y, theta)`):** Handles variables, constants, and compound expressions recursively with occurs-check.
  2. **Forward Chaining (`FOL-FC-Ask`):** Incrementally infers all consequences when a new percept is received at runtime.
  3. **Backward Chaining (`FOL-BC-Ask`):** Directly queries `Safe(?c)` or `Mine(?c)` when evaluating target frontier moves, generating an explicit proof tree.
  4. **Proof Justification Generator:** For every query, formats the step-by-step derivation into human-readable proof strings written to `trace.log`.
     *Example:*
     `[PROOF] Cell (2,2) is SAFE: Agent visited (1,2) with Tremor=False. Rule: Adjacent(?x, ?y) & ~Tremor(?x) => Safe(?y). Substitution: {?x: (1,2), ?y: (2,2)}.`

### 3.3 Machine Learning Suite & Cost-Sensitive Optimization
1. **Intelligence Reliability Classifier:**
   - Model: Tuned Logistic Regression / Random Forest trained on `intel_history.csv`.
   - Preprocessing: One-hot encoding of `source` and `claim`, scaling of `age_hrs`, `corroborations`, `signal`.
   - Evaluation Metrics: Confusion Matrix, ROC curve, and AUC score.
   - **Cost-Based Threshold Determination:**
     In minefield navigation, classification errors carry asymmetric risks:
     - $\text{Cost}(FP_{\text{CLEAR}})$: Predicting an intel claim of "CLEAR" is reliable when it is actually false $\rightarrow$ Agent steps onto a hidden mine $\rightarrow$ **Catastrophic Failure ($\text{Cost} \to \infty$ or $1000$).**
     - $\text{Cost}(FN_{\text{CLEAR}})$: Rejecting a valid "CLEAR" claim $\rightarrow$ Agent treats cell as unproven $\rightarrow$ **Slightly longer path ($\text{Cost} \approx 1\text{ action}$).**
     - Optimal decision threshold $\tau^*$ for accepting a "CLEAR" claim is derived from expected cost minimization:
       $$\tau^* = \frac{C(FP)}{C(FP) + C(FN)} \gg 0.5 \quad (\text{e.g., } \tau^* \ge 0.85\text{--}0.92)$$
2. **Signal Multilateration (Listening Posts):**
   - Linear regression on `ping_calibration.csv` to estimate distance $\widehat{d}_i$ from $(\text{strength\_dbm}_i, \text{foliage}_i)$.
   - Global nonlinear least-squares grid search across all 64 cells to produce a continuous spatial likelihood heat map for the classified file location.
3. **SIGINT Intercept Clustering:**
   - DBSCAN clustering on intercepted pings $(x, y)$ to identify the primary high-density cluster centroid and reject decoy pings.

### 3.4 Autonomous Navigation & Planning Engine
* **Hierarchy of Truth (Strict Arbitration):**
  1. **Sensor-Proven Truth:** Direct sensor readings and deductive logic proofs have absolute authority ($\text{Confidence} = 1.0$).
  2. **Overriding Rule:** If an intel report claims $(r, c)$ is `MINE`, but the agent observes $\neg \text{Tremor}$ at an adjacent cell, $(r, c)$ is immediately proven `SAFE` and the intel report is discarded as false.
* **Path Planning & Action Budgeting:**
  - **Optimal BFS:** Pathfinding across currently proven safe cells guarantees $0\%$ mine risk during repositioning and extraction.
  - **Frontier Exploration:** Identifies all unvisited cells adjacent to visited cells.
  - **Target Guidance:** A* heuristic guides the agent toward the file cell prioritized by the multilateration and DBSCAN consensus.
  - **Extraction Protocol:** Immediately upon picking up the file (`has_file == True`), the agent aborts further exploration and executes the BFS shortest path directly back to $(1, 1)$, followed by `("EXTRACT",)`.

---

## 4. Proposed Modular Project Structure

```
minegame/
├── agent.py                      # Main entry point required by organisers; run(sim) signature
├── sim.py                        # Organisers' battlefield simulator (DO NOT MODIFY)
├── run_practice.py               # Practice runner and visualization script
├── README.md                     # Comprehensive project README & run instructions
├── PLAN.md                       # This reconnaissance, architecture, and implementation document
│
├── core/                         # Core reasoning & planning modules
│   ├── __init__.py
│   ├── kb.py                     # Level 1: Propositional Knowledge Base & Unit Propagation / DPLL
│   ├── fol.py                    # Level 2: First-Order Logic, Unification, Forward & Backward Chaining
│   ├── proof.py                  # Step-by-step proof trace recorder & justification generator
│   └── planner.py                # BFS shortest pathfinder & safe-frontier exploration policy
│
├── ml/                           # Machine learning components
│   ├── __init__.py
│   ├── intel_classifier.py       # Classifier for intel reports, ROC-AUC, cost-threshold tuning
│   ├── multilateration.py        # RF path loss calibration & listening post multilateration
│   ├── ping_clustering.py        # DBSCAN clustering for SIGINT ping centroids & decoy filtering
│   └── models/                   # Serialized trained model artifacts (.joblib / .pkl)
│
├── data/                         # Shared historical datasets
│   ├── intel_history.csv
│   └── ping_calibration.csv
│
├── maps/                         # Map configurations and tactical data
│   ├── map_A.json
│   ├── map_A/
│   │   ├── intel_live.csv
│   │   ├── listening_posts.csv
│   │   └── sigint_pings.csv
│   ├── map_B.json
│   └── map_B/
│       ├── intel_live.csv
│       ├── listening_posts.csv
│       └── sigint_pings.csv
│
├── reports/                      # Generated evaluation artifacts & documentation
│   ├── ml_report.md              # One-page ML technical report (ROC, confusion matrix, cost analysis)
│   ├── ml_report.pdf             # (Optional) Compiled PDF version if needed
│   └── trace.log                 # Detailed runtime reasoning and action execution log
│
└── tests/                        # Comprehensive test suite
    ├── __init__.py
    ├── test_kb.py                # Unit tests for Propositional KB & Unit Propagation
    ├── test_fol.py               # Unit tests for FOL Unification, Chaining & Proofs
    ├── test_ml.py                # Unit tests for ML models, clustering & multilateration
    └── test_agent.py             # Integration tests on Map A and Map B
```

---

## 5. Phase-Wise Implementation Plan

### Phase 1: Machine Learning Suite & Offline Analysis
* **Task 1.1:** Build and train the Intelligence Classifier on `intel_history.csv`.
  - Feature engineering: One-hot encode categorical features, normalize continuous variables.
  - Model comparison: Logistic Regression, Random Forest, Gradient Boosting.
  - Compute ROC curve, AUC score, Confusion Matrix, and optimal cost-sensitive threshold $\tau^*$.
* **Task 1.2:** Build the Signal Path Loss Estimator & Multilateration Module.
  - Fit regression model on `ping_calibration.csv`.
  - Implement grid-search multilateration for `listening_posts.csv` to output candidate file coordinates with confidence scores.
* **Task 1.3:** Implement SIGINT Ping DBSCAN clustering.
  - Detect primary emitter cluster and filter out noise/decoys.
* **Task 1.4:** Generate the standalone one-page ML report (`reports/ml_report.md`).

### Phase 2: Level 1 Propositional Logic Knowledge Base
* **Task 2.1:** Implement propositional sentence representations, CNF converter, and literal indexing.
* **Task 2.2:** Encode domain rules (tremor axioms, safe cell definitions, single-file constraint, known boundaries).
* **Task 2.3:** Implement custom Unit Propagation and DPLL model checking to evaluate `ASK(Safe(cell))` and `ASK(Mine(cell))`.
* **Task 2.4:** Unit test against tricky tremor configurations (e.g., intersecting tremors, single unconfirmed neighbor).

### Phase 3: Level 2 First-Order Logic & Proof Generation
* **Task 3.1:** Implement FOL terms, predicates, substitutions, and occurs-check unification (`fol.py`).
* **Task 3.2:** Implement Forward Chaining (`FOL-FC-Ask`) for data-driven deduction upon percept updates.
* **Task 3.3:** Implement Backward Chaining (`FOL-BC-Ask`) for goal-driven queries on safety and hazards.
* **Task 3.4:** Build the Proof Generator (`proof.py`) that outputs human-readable justification chains into `trace.log`.

### Phase 4: Path Planning & Sensor-Logic-ML Fusion
* **Task 4.1:** Implement safe BFS pathfinder over proven safe cells to compute shortest routes between any two known safe points.
* **Task 4.2:** Implement Safe-Frontier Explorer:
  - Collect unvisited cells adjacent to visited cells.
  - Filter by logic-proven safety.
  - Prioritize candidates minimizing distance to the ML-predicted file location.
* **Task 4.3:** Implement Hierarchical Arbitration Engine:
  - Sensor-proven facts override contradictory intel.
  - When in a dead-end with no proven-safe frontier, apply cost-sensitive probabilistic risk ranking with justified proof logs.
* **Task 4.4:** Implement Extraction Protocol:
  - Switch to direct return trajectory to $(1, 1)$ immediately upon finding the file.
  - Emit `("EXTRACT",)` at $(1, 1)$.

### Phase 5: Agent Integration & End-to-End Simulation
* **Task 5.1:** Integrate all modules into `agent.py` adhering to `run(sim)`.
* **Task 5.2:** Test and validate against practice maps `map_A` and `map_B`.
* **Task 5.3:** Validate action budget: verify total actions taken $\ll 100$ actions.
* **Task 5.4:** Validate runtime performance: verify full run executes in $< 5$ seconds (well under the 30-second budget).

### Phase 6: Verification, Trace Logging & Submission Preparation
* **Task 6.1:** Verify `trace.log` generation: ensure all percepts, moves, deductions, and proof justifications are cleanly recorded.
* **Task 6.2:** Finalize `README.md` and `reports/ml_report.md`.
* **Task 6.3:** Package the complete submission zip containing `agent.py`, modules, `trace.log`, ML report, and README.

---

## 6. Testing Strategy & Evaluation Checklist

| Test Dimension | Test Scenario | Acceptance Criteria |
| :--- | :--- | :--- |
| **Logic Correctness** | Tremor is `False` at $(r,c)$ | All valid cardinal neighbours proven `Safe` with $100\%$ confidence. |
| **Logic Disambiguation**| Tremor at $(r,c)$ with 3 neighbours proven `Safe` | 4th neighbour deduced as `Mine` with step-by-step proof. |
| **Sensor Override** | Intel claims $(r,c)$ is `MINE`, but sensor at $(r-1,c)$ yields $\neg \text{Tremor}$ | Logic overrides intel; cell $(r,c)$ marked `Safe`; proof recorded. |
| **ML Multilateration** | `map_A` and `map_B` listening posts | Multilateration correctly identifies $(1, 8)$ and $(8, 1)$. |
| **ML Clustering** | `map_A` and `map_B` SIGINT pings | DBSCAN identifies cluster centroid matching file position. |
| **End-to-End Map A** | Full run on `map_A` | File extracted; 0 mine detonations; $\le 100$ actions (expected $\le 30$). |
| **End-to-End Map B** | Full run on `map_B` | File extracted; 0 mine detonations; $\le 100$ actions (expected $\le 35$). |
| **Runtime Budget** | Unseen map execution | Total execution time $\le 30$ seconds (aiming for $\le 2$ seconds). |

---

## 7. Clarifications & Missing Items

1. **Mission Briefing PDF Attachment:**
   - The prompt states: *"Read the attached mission briefing PDF completely before doing anything."*
   - **Status:** No PDF file was attached in the user prompt or located in the workspace directory.
   - **Resolution:** All essential parameters, Level 1, Level 2, ML, integration, and competition constraints were extracted from `sim.py` and `README.md`. If the user possesses an external PDF briefing with additional specific rubric details, they can provide it or confirm the current plan.
2. **Environment & Python Runtime:**
   - The default environment has Python 3.12 with `numpy`, `pandas`, `scikit-learn`, and `matplotlib` verified and operational.
