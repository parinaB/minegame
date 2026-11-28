"""Generator script for Operation Dead Drop practice maps (map_C through map_H).

Creates valid map definitions and calibrated CSV sensor data:
- maps/<map_id>.json
- maps/<map_id>/listening_posts.csv
- maps/<map_id>/sigint_pings.csv
- maps/<map_id>/intel_live.csv
"""

import json
import os
import numpy as np
import pandas as pd
from ml.multilateration import MultilaterationEstimator

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MAPS_DIR = os.path.join(BASE_DIR, "maps")

# Fit multilateration model to match exact physics calibration
me = MultilaterationEstimator().fit(os.path.join(BASE_DIR, "data", "ping_calibration.csv"))
c0, c1 = me.regressor.coef_
inter = me.regressor.intercept_

MAP_DEFINITIONS = [
    {
        "id": "map_C",
        "name": "Sector Charlie",
        "difficulty": "Moderate",
        "description": "The Chokepoint: Diagonal center blocked; requires perimeter corridor flank.",
        "file": [8, 8],
        "mines": [[4, 4], [5, 5], [3, 6], [6, 3]],
        "posts": [
            ("L1", 1, 8, 0.25),
            ("L2", 8, 1, 0.35),
            ("L3", 4, 3, 0.20),
            ("L4", 7, 5, 0.45),
            ("L5", 2, 7, 0.30),
        ],
        "decoy": None,
    },
    {
        "id": "map_D",
        "name": "Sector Delta",
        "difficulty": "Hard",
        "description": "The Horseshoe: U-shaped mine barrier protects the file at (5, 4).",
        "file": [5, 4],
        "mines": [[4, 3], [4, 4], [4, 5], [5, 3], [6, 3]],
        "posts": [
            ("L1", 1, 4, 0.30),
            ("L2", 8, 4, 0.40),
            ("L3", 5, 1, 0.25),
            ("L4", 5, 8, 0.35),
            ("L5", 3, 6, 0.20),
        ],
        "decoy": None,
    },
    {
        "id": "map_E",
        "name": "Sector Echo",
        "difficulty": "Challenging",
        "description": "The False Trail: Misleading intel claims file at (2, 7); true file at (8, 3).",
        "file": [8, 3],
        "mines": [[1, 6], [2, 5], [3, 7], [7, 4]],
        "posts": [
            ("L1", 8, 1, 0.20),
            ("L2", 8, 8, 0.50),
            ("L3", 4, 3, 0.30),
            ("L4", 1, 3, 0.45),
            ("L5", 6, 6, 0.35),
        ],
        "decoy": [2, 7],
    },
    {
        "id": "map_F",
        "name": "Sector Foxtrot",
        "difficulty": "Expert",
        "description": "The Corridor Wall: Vertical barrier across col 4 forces a long northern detour.",
        "file": [2, 8],
        "mines": [[1, 4], [2, 4], [3, 4], [6, 7]],
        "posts": [
            ("L1", 1, 1, 0.40),
            ("L2", 8, 8, 0.35),
            ("L3", 2, 5, 0.20),
            ("L4", 5, 7, 0.30),
            ("L5", 7, 2, 0.50),
        ],
        "decoy": None,
    },
    {
        "id": "map_G",
        "name": "Sector Golf",
        "difficulty": "Moderate",
        "description": "The Western Flank: Mines along col 2 force cautious exploration up col 1.",
        "file": [7, 2],
        "mines": [[3, 2], [3, 3], [5, 2], [6, 4]],
        "posts": [
            ("L1", 1, 2, 0.35),
            ("L2", 8, 2, 0.20),
            ("L3", 7, 8, 0.55),
            ("L4", 4, 5, 0.40),
            ("L5", 5, 1, 0.25),
        ],
        "decoy": None,
    },
    {
        "id": "map_H",
        "name": "Sector Hotel",
        "difficulty": "Expert",
        "description": "Iron Curtain: Serpentine minefield across rows 5–7 guarding (8, 8).",
        "file": [8, 8],
        "mines": [[5, 3], [6, 5], [7, 6], [5, 7], [7, 4]],
        "posts": [
            ("L1", 2, 8, 0.30),
            ("L2", 8, 2, 0.40),
            ("L3", 4, 4, 0.45),
            ("L4", 7, 7, 0.20),
            ("L5", 1, 4, 0.50),
        ],
        "decoy": None,
    },
]


def generate_map(mdef):
    map_id = mdef["id"]
    file_pos = mdef["file"]
    mines = mdef["mines"]
    decoy_pos = mdef.get("decoy")
    target_dir = os.path.join(MAPS_DIR, map_id)
    os.makedirs(target_dir, exist_ok=True)

    # 1. Generate JSON map config
    json_path = os.path.join(MAPS_DIR, f"{map_id}.json")
    json_data = {
        "size": 8,
        "mp": [1, 1],
        "file": file_pos,
        "mines": mines,
        "actions": 100,
        "intel_truth": [],  # Populated after intel generation
    }

    # 2. Generate listening_posts.csv
    lp_rows = []
    for pid, r, c, fol in mdef["posts"]:
        d = float(np.hypot(r - file_pos[0], c - file_pos[1]))
        s = float((d - inter - c1 * fol) / c0 + np.random.normal(0, 0.15))
        lp_rows.append({
            "post_id": pid,
            "row": r,
            "col": c,
            "foliage": round(fol, 2),
            "strength_dbm": round(s, 1),
        })
    df_lp = pd.DataFrame(lp_rows)
    df_lp.to_csv(os.path.join(target_dir, "listening_posts.csv"), index=False)

    # 3. Generate sigint_pings.csv (x is col, y is row)
    pings = []
    np.random.seed(42 + hash(map_id) % 1000)
    # Primary cluster around true file
    n_primary = 28 if decoy_pos is None else 20
    for i in range(n_primary):
        px = float(np.clip(np.random.normal(file_pos[1], 0.35), 0.5, 8.5))
        py = float(np.clip(np.random.normal(file_pos[0], 0.35), 0.5, 8.5))
        pings.append({"ping_id": f"P{len(pings)+1:02d}", "x": round(px, 2), "y": round(py, 2)})

    # If decoy exists, add secondary cluster around decoy
    if decoy_pos is not None:
        for i in range(12):
            px = float(np.clip(np.random.normal(decoy_pos[1], 0.45), 0.5, 8.5))
            py = float(np.clip(np.random.normal(decoy_pos[0], 0.45), 0.5, 8.5))
            pings.append({"ping_id": f"P{len(pings)+1:02d}", "x": round(px, 2), "y": round(py, 2)})

    # Random noise pings across grid
    for i in range(6):
        px = round(float(np.random.uniform(1.0, 8.0)), 2)
        py = round(float(np.random.uniform(1.0, 8.0)), 2)
        pings.append({"ping_id": f"P{len(pings)+1:02d}", "x": px, "y": py})

    df_pings = pd.DataFrame(pings)
    df_pings.to_csv(os.path.join(target_dir, "sigint_pings.csv"), index=False)

    # 4. Generate intel_live.csv
    intel_reports = []
    intel_truth = []
    rep_idx = 1

    # Report on file
    intel_reports.append({
        "report_id": f"R{rep_idx:02d}",
        "row": file_pos[0],
        "col": file_pos[1],
        "claim": "FILE",
        "source": "DRONE",
        "age_hrs": 8.5,
        "corroborations": 3,
        "signal": 0.85,
    })
    intel_truth.append(True)
    rep_idx += 1

    # If decoy, add false file report
    if decoy_pos is not None:
        intel_reports.append({
            "report_id": f"R{rep_idx:02d}",
            "row": decoy_pos[0],
            "col": decoy_pos[1],
            "claim": "FILE",
            "source": "INFORMANT",
            "age_hrs": 38.0,
            "corroborations": 0,
            "signal": 0.25,
        })
        intel_truth.append(False)
        rep_idx += 1

    # Reports on mines
    mine_set = {tuple(m) for m in mines}
    for m in mines:
        # True mine report
        intel_reports.append({
            "report_id": f"R{rep_idx:02d}",
            "row": m[0],
            "col": m[1],
            "claim": "MINE",
            "source": "SATELLITE",
            "age_hrs": round(float(np.random.uniform(4.0, 22.0)), 1),
            "corroborations": int(np.random.choice([1, 2, 3])),
            "signal": round(float(np.random.uniform(0.6, 0.9)), 2),
        })
        intel_truth.append(True)
        rep_idx += 1

    # A few false alarms (claiming MINE on clear cell)
    clear_cands = [(r, c) for r in range(1, 9) for c in range(1, 9) if (r, c) not in mine_set and (r, c) != tuple(file_pos)]
    np.random.shuffle(clear_cands)
    for c_cell in clear_cands[:3]:
        intel_reports.append({
            "report_id": f"R{rep_idx:02d}",
            "row": c_cell[0],
            "col": c_cell[1],
            "claim": "MINE",
            "source": "SIGINT",
            "age_hrs": round(float(np.random.uniform(28.0, 45.0)), 1),
            "corroborations": 0,
            "signal": round(float(np.random.uniform(0.1, 0.4)), 2),
        })
        intel_truth.append(False)
        rep_idx += 1

    # A few CLEAR claims on safe cells
    for c_cell in clear_cands[3:6]:
        intel_reports.append({
            "report_id": f"R{rep_idx:02d}",
            "row": c_cell[0],
            "col": c_cell[1],
            "claim": "CLEAR",
            "source": "DRONE",
            "age_hrs": round(float(np.random.uniform(10.0, 25.0)), 1),
            "corroborations": 2,
            "signal": round(float(np.random.uniform(0.7, 0.95)), 2),
        })
        intel_truth.append(True)
        rep_idx += 1

    df_intel = pd.DataFrame(intel_reports)
    df_intel.to_csv(os.path.join(target_dir, "intel_live.csv"), index=False)

    json_data["intel_truth"] = intel_truth
    with open(json_path, "w") as f:
        json.dump(json_data, f)

    print(f"[+] Generated {map_id}: {mdef['name']} ({mdef['difficulty']}) at file {file_pos} with {len(mines)} mines.")


def main():
    print("Generating 6 new practice maps...")
    for mdef in MAP_DEFINITIONS:
        generate_map(mdef)
    print("Map generation complete.")


if __name__ == "__main__":
    main()
