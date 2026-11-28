/**
 * Operation Dead Drop — Simplified Visual Simulation Controller
 */

class SimpleMissionApp {
  constructor() {
    this.currentMap = null;
    this.mapsMeta = [];
    this.isRunning = false;
    this.intervalId = null;
    this.stepDelay = 500; // ms per step
    this.state = null;

    this.initDOMElements();
    this.buildGrid();
    this.bindEvents();
    this.loadMaps();
  }

  initDOMElements() {
    this.gridBoard = document.getElementById("simulation-grid");
    this.mapSelect = document.getElementById("map-select");
    this.btnStart = document.getElementById("btn-start");
    this.btnStep = document.getElementById("btn-step");
    this.btnReset = document.getElementById("btn-reset");

    // Map Metadata Elements
    this.mapDifficulty = document.getElementById("map-difficulty");
    this.mapDescription = document.getElementById("map-description");

    // Status Panel Elements
    this.statusPosition = document.getElementById("status-position");
    this.statusActions = document.getElementById("status-actions");
    this.statusAgent = document.getElementById("status-agent");
    this.statusLastAction = document.getElementById("status-last-action");
    this.statusObservation = document.getElementById("status-observation");
    this.statusFile = document.getElementById("status-file");

    // Event Log Box
    this.eventLogBox = document.getElementById("event-log");
  }

  buildGrid() {
    this.gridBoard.innerHTML = "";
    // Build 8x8 grid: Rows 8 down to 1 (North to South), Cols 1 to 8 (West to East)
    for (let r = 8; r >= 1; r--) {
      for (let c = 1; c <= 8; c++) {
        const cell = document.createElement("div");
        cell.id = `cell-${r}-${c}`;
        cell.className = "grid-cell cell-undiscovered";

        const coord = document.createElement("span");
        coord.className = "cell-coord";
        coord.textContent = `${r},${c}`;
        cell.appendChild(coord);

        const label = document.createElement("span");
        label.className = "cell-label";
        cell.appendChild(label);

        this.gridBoard.appendChild(cell);
      }
    }
  }

  bindEvents() {
    this.mapSelect.addEventListener("change", (e) => {
      this.pauseSimulation();
      this.currentMap = e.target.value;
      this.updateDifficultyBadge();
      this.initSimulation(this.currentMap);
    });

    this.btnStart.addEventListener("click", () => {
      if (this.isRunning) {
        this.pauseSimulation();
      } else {
        this.startSimulation();
      }
    });

    this.btnStep.addEventListener("click", () => {
      this.stepSimulation();
    });

    this.btnReset.addEventListener("click", () => {
      this.pauseSimulation();
      if (this.currentMap) {
        this.initSimulation(this.currentMap);
      }
    });
  }

  async loadMaps() {
    try {
      const res = await fetch("/api/maps");
      if (res.ok) {
        const data = await res.json();
        this.mapsMeta = data.maps_meta || [];
        const availableMaps = data.maps || [];

        if (availableMaps.length > 0) {
          this.mapSelect.innerHTML = "";
          this.currentMap = data.current_map || availableMaps[0];

          availableMaps.forEach((mid) => {
            const meta = this.mapsMeta.find((x) => x.id === mid);
            const opt = document.createElement("option");
            opt.value = mid;
            const displayName = meta ? meta.name : mid.replace("_", " ").toUpperCase();
            const difficulty = meta ? ` [${meta.difficulty}]` : "";
            opt.textContent = `${displayName}${difficulty}`;
            if (mid === this.currentMap) {
              opt.selected = true;
            }
            this.mapSelect.appendChild(opt);
          });

          this.updateDifficultyBadge();
          await this.initSimulation(this.currentMap);
        } else {
          this.mapSelect.innerHTML = '<option value="" disabled>No sectors found</option>';
        }
      }
    } catch (err) {
      console.warn("Could not fetch maps from backend:", err);
    }
  }

  updateDifficultyBadge() {
    const meta = (this.mapsMeta || []).find((x) => x.id === this.currentMap) || (this.state && this.state.map_meta);
    if (!meta || !this.mapDifficulty) return;

    this.mapDifficulty.textContent = meta.difficulty || "Custom";
    this.mapDifficulty.className = "badge-difficulty";
    const diffLower = (meta.difficulty || "").toLowerCase();

    if (diffLower === "easy") this.mapDifficulty.classList.add("diff-easy");
    else if (diffLower === "moderate") this.mapDifficulty.classList.add("diff-moderate");
    else if (diffLower === "hard") this.mapDifficulty.classList.add("diff-hard");
    else if (diffLower === "challenging") this.mapDifficulty.classList.add("diff-challenging");
    else if (diffLower === "expert") this.mapDifficulty.classList.add("diff-expert");
    else this.mapDifficulty.classList.add("diff-moderate");

    if (this.mapDescription && meta.description) {
      this.mapDescription.textContent = meta.description;
    }
  }

  async initSimulation(mapName) {
    if (!mapName) return;
    try {
      const res = await fetch("/api/init", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ map: mapName }),
      });
      if (res.ok) {
        this.state = await res.json();
        this.currentMap = this.state.map_name || mapName;
        this.resetControlButtons();
        this.updateDifficultyBadge();
        this.render();
      }
    } catch (err) {
      console.error("Failed to initialize simulation:", err);
    }
  }

  async stepSimulation() {
    if (this.state && this.state.mission_over) {
      this.pauseSimulation();
      return;
    }

    try {
      const res = await fetch("/api/step", { method: "POST" });
      if (res.ok) {
        this.state = await res.json();
        this.render();
        if (this.state.mission_over) {
          this.pauseSimulation();
          this.btnStart.disabled = true;
          this.btnStart.textContent = "Simulation Finished";
          this.btnStep.disabled = true;
        }
      }
    } catch (err) {
      console.error("Step failed:", err);
      this.pauseSimulation();
    }
  }

  startSimulation() {
    if (this.state && this.state.mission_over) return;
    this.isRunning = true;
    this.btnStart.textContent = "⏸ Pause Simulation";
    this.btnStart.classList.add("btn-pause");
    this.btnStep.disabled = true;

    this.intervalId = setInterval(async () => {
      await this.stepSimulation();
      if (!this.isRunning || (this.state && this.state.mission_over)) {
        this.pauseSimulation();
      }
    }, this.stepDelay);
  }

  pauseSimulation() {
    this.isRunning = false;
    if (this.intervalId) {
      clearInterval(this.intervalId);
      this.intervalId = null;
    }
    if (!this.state || !this.state.mission_over) {
      this.btnStart.textContent = "▶ Start Simulation";
      this.btnStart.classList.remove("btn-pause");
      this.btnStart.disabled = false;
      this.btnStep.disabled = false;
    }
  }

  resetControlButtons() {
    this.btnStart.disabled = false;
    this.btnStart.textContent = "▶ Start Simulation";
    this.btnStart.classList.remove("btn-pause");
    this.btnStep.disabled = false;
  }

  render() {
    if (!this.state) return;

    const { simple_status, simple_events, discovered_mines, discovered_file, grid, pos, has_file } = this.state;

    // 1. Update Simple Status Panel
    if (simple_status) {
      this.statusPosition.textContent = simple_status.position;
      this.statusActions.textContent = simple_status.actions;

      // Agent Status Badge
      this.statusAgent.textContent = simple_status.agent_status;
      this.statusAgent.className = "status-badge";
      const aStat = simple_status.agent_status.toLowerCase();
      if (aStat === "exploring") this.statusAgent.classList.add("badge-exploring");
      else if (aStat === "returning") this.statusAgent.classList.add("badge-returning");
      else if (aStat === "extracted") this.statusAgent.classList.add("badge-extracted");
      else if (aStat === "dead") this.statusAgent.classList.add("badge-dead");

      this.statusLastAction.textContent = simple_status.last_action;
      this.statusObservation.textContent = simple_status.latest_observation;

      // File Status Badge
      this.statusFile.textContent = simple_status.file_status;
      this.statusFile.className = "status-badge";
      const fStat = simple_status.file_status.toLowerCase();
      if (fStat === "collected") this.statusFile.classList.add("badge-collected");
      else if (fStat === "found") this.statusFile.classList.add("badge-found");
      else this.statusFile.classList.add("badge-not-found");
    }

    // 2. Update Simple Event Log
    if (simple_events) {
      this.eventLogBox.innerHTML = "";
      simple_events.forEach((evText) => {
        const item = document.createElement("div");
        item.className = "event-entry";
        const lower = evText.toLowerCase();

        if (lower.includes("mine") || lower.includes("detonated") || lower.includes("destroyed")) {
          item.classList.add("event-danger");
        } else if (lower.includes("file found") || lower.includes("file collected")) {
          item.classList.add("event-gold");
        } else if (lower.includes("extracted") || lower.includes("confirmed safe") || lower.includes("secured")) {
          item.classList.add("event-success");
        } else if (lower.includes("tremor detected")) {
          item.classList.add("event-tremor");
        }

        item.textContent = evText;
        this.eventLogBox.appendChild(item);
      });
      // Auto-scroll to bottom of events
      this.eventLogBox.scrollTop = this.eventLogBox.scrollHeight;
    }

    // 3. Update Grid Board (Strictly adheres to discovery rules)
    const agentR = pos[0];
    const agentC = pos[1];
    const visitedSet = new Set((grid.visited || []).map((c) => `${c[0]},${c[1]}`));
    const mineSet = new Set((discovered_mines || []).map((c) => `${c[0]},${c[1]}`));
    const fileCoord = discovered_file ? `${discovered_file[0]},${discovered_file[1]}` : null;

    for (let r = 8; r >= 1; r--) {
      for (let c = 1; c <= 8; c++) {
        const cell = document.getElementById(`cell-${r}-${c}`);
        if (!cell) continue;

        const label = cell.querySelector(".cell-label");
        const key = `${r},${c}`;

        // Reset base classes
        cell.className = "grid-cell";

        if (r === agentR && c === agentC) {
          // Agent current position
          cell.classList.add("cell-agent");
          label.textContent = has_file ? "AGENT 📁" : "AGENT";
        } else if (key === fileCoord) {
          // Legitimately discovered file location
          cell.classList.add("cell-file");
          label.textContent = "FILE FOUND";
        } else if (mineSet.has(key)) {
          // Proven mine location
          cell.classList.add("cell-mine");
          label.textContent = "MINE FOUND";
        } else if (visitedSet.has(key)) {
          // Visited safe territory
          cell.classList.add("cell-visited");
          label.textContent = "VISITED";
        } else if (r === 1 && c === 1) {
          // Mission Point (Start)
          cell.classList.add("cell-start");
          label.textContent = "START";
        } else {
          // Undiscovered cell: completely identical clean tile
          cell.classList.add("cell-undiscovered");
          label.textContent = "";
        }
      }
    }
  }
}

// Initialize on page load
window.addEventListener("DOMContentLoaded", () => {
  new SimpleMissionApp();
});
