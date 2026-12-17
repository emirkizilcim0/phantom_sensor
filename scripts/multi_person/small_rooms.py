"""Small-room missions with the EXISTING mission generator (12 Dec 2026). No simulator code is changed.

Picks ~7 x 7 m windows (a room and its neighbours) in the six S3DIS buildings, each with walls inside (so people
can be hidden) and 15-40 m2 of space the robot can drive, puts the laptop (Tx) at a random free spot in the
window, and runs simulation/s3dis_robot_mission.py with its normal options. Missions go to datasets/robot_rx
(on the D: drive) as small_NN.npz; the list is slam_out/small_rooms.json.

    python scripts/multi_person/small_rooms.py --count 30 --procs 2
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from simulation import s3dis_robot_mission as sim  # noqa: E402

SIDE = 7.0


def candidates(area, rng, want):
    d = np.load(sim.AREA_DIR / f"{area}.npz")
    lo = np.asarray(d["origin"], float)
    hi = lo + np.array(d["occ"].shape[::-1]) * float(d["res"])
    out, tries = [], 0
    while len(out) < want and tries < 400:
        tries += 1
        c = rng.uniform(lo + SIDE / 2, hi - SIDE / 2)
        win_box = (c[0] - SIDE / 2, c[1] - SIDE / 2, c[0] + SIDE / 2, c[1] + SIDE / 2)
        if any(np.linalg.norm(c - np.asarray(o["centre"])) < 6.0 for o in out):
            continue
        win = sim.load_window(area, win_box)
        try:
            free = sim.largest_component(sim.plan_grid(win, 0.20))
        except ValueError:                                  # a window outside the building's floor
            continue
        free_m2 = free.sum() * sim.PLAN_RES ** 2
        wall_share = float(win.wall[1:-1, 1:-1].mean())
        if not (15 <= free_m2 <= 40 and 0.04 <= wall_share <= 0.30):
            continue
        txf = sim.largest_component(sim.plan_grid(win, 0.15))
        cells = sim.cell_xy(win, np.argwhere(txf))
        tx = cells[rng.integers(len(cells))]
        out.append(dict(area=area, window=[round(float(v), 2) for v in win_box], centre=c.tolist(),
                        tx=[round(float(v), 2) for v in tx], free_m2=round(float(free_m2), 1)))
    return out


def run(job):
    out = ROOT / "datasets/robot_rx" / f"{job['name']}.npz"
    if out.is_file():
        return job["name"], "exists"
    log = ROOT / "datasets/robot_rx" / f"{job['name']}.log"
    cmd = [sys.executable, "-m", "simulation.s3dis_robot_mission", "--area", job["area"], "--window", *map(str, job["window"]),
           "--tx", *map(str, job["tx"]), "--stops", "6", "--people", str(job["people"]), "--seed", str(job["seed"]),
           "--out", str(out)]
    with open(log, "w") as f:
        p = subprocess.run(cmd, cwd=ROOT, stdout=f, stderr=subprocess.STDOUT)
    return job["name"], "ok" if p.returncode == 0 and out.is_file() else f"FAILED ({log})"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--count", type=int, default=30)
    ap.add_argument("--procs", type=int, default=2)
    args = ap.parse_args()
    rng = np.random.default_rng(1212)
    jobs, per = [], int(np.ceil(args.count / 6))
    for a in ("Area_1", "Area_2", "Area_3", "Area_4", "Area_5", "Area_6"):
        for c in candidates(a, rng, per):
            k = len(jobs)
            jobs.append(dict(c, name=f"small_{k:02d}", people=1 if k % 2 == 0 else 2, seed=7000 + k,
                             role="test" if a == "Area_6" else "train"))
    jobs = jobs[:args.count]
    Path(ROOT / "slam_out/small_rooms.json").write_text(json.dumps(jobs, indent=1) + "\n")
    print(f"{len(jobs)} windows: " + ", ".join(f"{j['name']} {j['area']} {j['free_m2']} m2" for j in jobs), flush=True)
    with ThreadPoolExecutor(args.procs) as pool:
        for name, status in pool.map(run, jobs):
            print(name, status, flush=True)
    print("SMALL_ROOMS_DONE", flush=True)


if __name__ == "__main__":
    main()
