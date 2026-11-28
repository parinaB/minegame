"""FastAPI Backend Server for Operation Dead Drop Mission Control Dashboard.

Provides REST API endpoints for:
- Initializing battlefield simulations on Map A or Map B.
- Stepping through tactical actions one by one.
- Running autonomous missions with complete telemetry generation.
- Serving the Mission Control frontend interface.
"""

import os
import argparse
from typing import Any, Dict, List, Optional
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel

from sim import Sim
from agent import AutonomousAgent

app = FastAPI(title="Operation Dead Drop — Mission Control API", version="1.0.0")

# Enable CORS for local development flexibility
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global simulation session state
current_session = {
    "map_name": "map_A",
    "sim": None,
    "agent": None,
}


class InitRequest(BaseModel):
    map: Optional[str] = "map_A"


class RunRequest(BaseModel):
    max_steps: Optional[int] = 100


MAP_METADATA = {
    "map_A": {"name": "Sector Alpha", "difficulty": "Easy", "description": "Baseline clear South corridor."},
    "map_B": {"name": "Sector Bravo", "difficulty": "Moderate", "description": "Mine at (5, 2) blocks direct North route."},
    "map_C": {"name": "Sector Charlie (The Chokepoint)", "difficulty": "Moderate", "description": "Diagonal center blocked; requires perimeter corridor flank."},
    "map_D": {"name": "Sector Delta (The Horseshoe)", "difficulty": "Hard", "description": "U-shaped mine barrier protects the file at (5, 4)."},
    "map_E": {"name": "Sector Echo (The False Trail)", "difficulty": "Challenging", "description": "Misleading intel claims file at (2, 7); true file at (8, 3)."},
    "map_F": {"name": "Sector Foxtrot (The Corridor Wall)", "difficulty": "Expert", "description": "Vertical barrier across col 4 forces a long northern detour."},
    "map_G": {"name": "Sector Golf (The Western Flank)", "difficulty": "Moderate", "description": "Mines along col 2 force cautious exploration up col 1."},
    "map_H": {"name": "Sector Hotel (Iron Curtain)", "difficulty": "Expert", "description": "Serpentine minefield across rows 5–7 guarding (8, 8)."},
}


def get_available_maps() -> List[str]:
    """Dynamically discovers all map JSON files present in the maps directory."""
    maps_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "maps")
    valid_maps = []
    if os.path.isdir(maps_dir):
        for item in sorted(os.listdir(maps_dir)):
            if item.endswith(".json") and not item.startswith("."):
                name = item[:-5]
                valid_maps.append(name)
    return valid_maps


def get_map_metadata(map_id: str) -> Dict[str, Any]:
    """Extracts map metadata without exposing any hidden mine or file coordinates."""
    maps_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "maps")
    json_path = os.path.join(maps_dir, f"{map_id}.json")

    meta = MAP_METADATA.get(map_id, {}).copy()

    if os.path.exists(json_path):
        try:
            with open(json_path, "r", encoding="utf-8") as f:
                data = json.load(f)
                if isinstance(data, dict):
                    if "name" in data and isinstance(data["name"], str):
                        meta["name"] = data["name"]
                    if "difficulty" in data and isinstance(data["difficulty"], str):
                        meta["difficulty"] = data["difficulty"]
                    if "description" in data and isinstance(data["description"], str):
                        meta["description"] = data["description"]
        except Exception:
            pass

    # Dynamic defaults for any newly added map
    if "name" not in meta:
        meta["name"] = map_id.replace("_", " ").title()
    if "difficulty" not in meta:
        meta["difficulty"] = "Standard"
    if "description" not in meta:
        meta["description"] = f"Tactical reconnaissance sector {map_id}."

    return {
        "id": map_id,
        "name": meta["name"],
        "difficulty": meta["difficulty"],
        "description": meta["description"],
    }


@app.get("/api/maps")
def list_maps():
    """Lists all dynamically discovered practice maps with metadata."""
    map_ids = get_available_maps()
    current_map = current_session["map_name"]
    if (not current_map or current_map not in map_ids) and map_ids:
        current_map = map_ids[0]
        current_session["map_name"] = current_map

    maps_meta = [get_map_metadata(mid) for mid in map_ids]
    return {"maps": map_ids, "maps_meta": maps_meta, "current_map": current_map}


@app.post("/api/init")
def init_simulation(req: Optional[InitRequest] = None):
    """Initializes or resets a simulation session for the chosen map."""
    available = get_available_maps()
    if not available:
        raise HTTPException(status_code=500, detail="No maps found in maps/ directory.")

    req_map = req.map if req and req.map else None
    map_name = req_map or current_session["map_name"]
    if map_name not in available:
        map_name = available[0]

    sim = Sim.practice(map_name)
    agent = AutonomousAgent(sim)

    current_session["map_name"] = map_name
    current_session["sim"] = sim
    current_session["agent"] = agent

    telemetry = agent.get_telemetry()
    telemetry["map_name"] = map_name
    telemetry["map_meta"] = get_map_metadata(map_name)
    return telemetry


@app.get("/api/state")
def get_current_state():
    """Returns the current state and telemetry of the active simulation."""
    if current_session["agent"] is None:
        return init_simulation()
    telemetry = current_session["agent"].get_telemetry()
    telemetry["map_name"] = current_session["map_name"]
    telemetry["map_meta"] = get_map_metadata(current_session["map_name"])
    return telemetry


@app.post("/api/step")
def step_simulation():
    """Advances the simulation by exactly one action."""
    if current_session["agent"] is None:
        init_simulation()

    agent = current_session["agent"]
    telemetry = agent.step()
    telemetry["map_name"] = current_session["map_name"]
    telemetry["map_meta"] = get_map_metadata(current_session["map_name"])
    return telemetry


@app.post("/api/run")
def run_simulation(req: Optional[RunRequest] = None):
    """Executes the simulation to completion or up to max_steps."""
    if current_session["agent"] is None:
        init_simulation()

    agent = current_session["agent"]
    max_steps = req.max_steps if req and req.max_steps else 100
    steps_history = []

    # Record initial state
    steps_history.append(agent.get_telemetry())

    while not agent.percept["mission_over"] and len(steps_history) <= max_steps:
        telemetry = agent.step()
        telemetry["map_name"] = current_session["map_name"]
        steps_history.append(telemetry)

    return {
        "map_name": current_session["map_name"],
        "steps": steps_history,
        "total_steps": len(steps_history) - 1,
        "final_summary": agent.sim.summary(),
    }


# Static Frontend Mounting
FRONTEND_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "frontend")
if os.path.isdir(FRONTEND_DIR):
    app.mount("/static", StaticFiles(directory=FRONTEND_DIR), name="static")

    @app.get("/")
    def serve_frontend_root():
        index_path = os.path.join(FRONTEND_DIR, "index.html")
        if os.path.exists(index_path):
            return FileResponse(index_path)
        return {"message": "Frontend index.html not found"}


if __name__ == "__main__":
    import uvicorn
    parser = argparse.ArgumentParser(description="Operation Dead Drop Mission Control Server")
    parser.add_argument("--host", default="127.0.0.1", help="Host address to bind to")
    parser.add_argument("--port", type=int, default=8000, help="Port to bind to")
    args = parser.parse_args()

    print(f"[*] Starting Operation Dead Drop Mission Control Server on http://{args.host}:{args.port}")
    uvicorn.run("server:app", host=args.host, port=args.port, reload=False)
