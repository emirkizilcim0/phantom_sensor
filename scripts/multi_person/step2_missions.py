"""Step 2 missions (12 Dec 2026): more realistic Wi-Fi training data for presence and localization.

Small (7 x 7 m) and medium (10 x 10 m) areas in the six S3DIS buildings, generated with
simulation/s3dis_robot_mission.py and its new options:
  --micro-motion   paused people breathe and shift (a few cm) instead of freezing
  --walk-out       people leave / come back by walking through an exit instead of vanishing
  --pause-s 1 25   people stay at a spot 1-25 s (sitting, standing, talking)
Half the missions put the laptop (Tx) BEHIND WALLS: of 60 random free spots, the one with the fewest free places
in direct line of sight; the other half a random free spot. 1-3 people.
Roles: Area_6 = test (never trained on); the first area of each other building = validation; the rest = train.
Missions: datasets/robot_rx/step2_NNN.npz (on D:); list: slam_out/step2_missions.json.

    python scripts/multi_person/step2_missions.py --procs 2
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

SIZES = {"small": (7.0, 12, 40, 14), "medium": (10.0, 30, 90, 10)}      # side, free m2 range, windows per building


def los_share(win, p, targets):
    """Share of target points in direct line of sight of p (walls and furniture block)."""
    seen = 0
    for q in targets:
        d = np.linalg.norm(q - p)
        ok = True
        for s in np.arange(0.3, d - 0.3, 0.1):
            x = p + (q - p) * s / d
            c = int((x[0] - win.origin[0]) / win.res)
            r = int((x[1] - win.origin[1]) / win.res)
            if 0 <= r < win.occ.shape[0] and 0 <= c < win.occ.shape[1] and win.occ[r, c]:
                ok = False
                break
        seen += ok
    return seen / max(1, len(targets))


def windows(area, rng, kind):
    side, lo_m2, hi_m2, want = SIZES[kind]
    d = np.load(sim.AREA_DIR / f"{area}.npz")
    lo = np.asarray(d["origin"], float)
    hi = lo + np.array(d["occ"].shape[::-1]) * float(d["res"])
    out, tries = [], 0
    while len(out) < want and tries < 2500:
        tries += 1
        c = rng.uniform(lo + side / 2, hi - side / 2)
        if any(np.linalg.norm(c - np.asarray(o["centre"])) < side * 0.5 for o in out):
            continue
        box = (c[0] - side / 2, c[1] - side / 2, c[0] + side / 2, c[1] + side / 2)
        win = sim.load_window(area, box)
        try:
            free = sim.largest_component(sim.plan_grid(win, 0.20))
        except ValueError:
            continue
        m2 = free.sum() * sim.PLAN_RES ** 2
        if not (lo_m2 <= m2 <= hi_m2 and 0.03 <= float(win.wall[1:-1, 1:-1].mean()) <= 0.35):
            continue
        txf = sim.largest_component(sim.plan_grid(win, 0.15))
        cand = sim.cell_xy(win, np.argwhere(txf))
        behind = len(out) % 2 == 1
        if behind:                                          # laptop behind walls: least line of sight
            pts = sim.cell_xy(win, np.argwhere(free))
            targets = pts[rng.choice(len(pts), min(150, len(pts)), replace=False)]
            opts = cand[rng.choice(len(cand), min(60, len(cand)), replace=False)]
            shares = [los_share(win, o, targets) for o in opts]
            tx, share = opts[int(np.argmin(shares))], float(min(shares))
        else:
            tx = cand[rng.integers(len(cand))]
            pts = sim.cell_xy(win, np.argwhere(free))
            share = los_share(win, tx, pts[rng.choice(len(pts), min(150, len(pts)), replace=False)])
        out.append(dict(area=area, kind=kind, window=[round(float(v), 2) for v in box], centre=c.tolist(),
                        tx=[round(float(v), 2) for v in tx], free_m2=round(float(m2), 1), tx_behind_walls=behind,
                        tx_line_of_sight=round(share, 2)))
    return out


def run(job):
    out = ROOT / "datasets/robot_rx" / f"{job['name']}.npz"
    if out.is_file():
        return job["name"], "exists"
    log = ROOT / "datasets/robot_rx" / f"{job['name']}.log"
    cmd = [sys.executable, "-m", "simulation.s3dis_robot_mission", "--area", job["area"], "--window", *map(str, job["window"]),
           "--tx", *map(str, job["tx"]), "--stops", str(job["stops"]), "--people", str(job["people"]),
           "--seed", str(job["seed"]), "--micro-motion", "--walk-out", "--pause-s", "1", "25", "--out", str(out)]
    with open(log, "w") as f:
        p = subprocess.run(cmd, cwd=ROOT, stdout=f, stderr=subprocess.STDOUT)
    return job["name"], "ok" if p.returncode == 0 and out.is_file() else f"FAILED ({log})"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--procs", type=int, default=2)
    ap.add_argument("--plan-only", action="store_true")
    args = ap.parse_args()
    rng = np.random.default_rng(20261212)
    jobs = []
    for a in ("Area_1", "Area_2", "Area_3", "Area_4", "Area_5", "Area_6"):
        first = True
        for kind in ("small", "medium"):
            for w in windows(a, rng, kind):
                k = len(jobs)
                role = "test" if a == "Area_6" else ("validation" if first else "train")
                first = False
                jobs.append(dict(w, name=f"step2_{k:03d}", people=1 + k % 3, seed=9100 + k, role=role,
                                 stops=6 if kind == "small" else 8))
    Path(ROOT / "slam_out/step2_missions.json").write_text(json.dumps(jobs, indent=1) + "\n")
    roles = {r: sum(j["role"] == r for j in jobs) for r in ("train", "validation", "test")}
    print(f"{len(jobs)} missions {roles}; laptop behind walls: {sum(j['tx_behind_walls'] for j in jobs)}; "
          f"median line of sight behind walls {np.median([j['tx_line_of_sight'] for j in jobs if j['tx_behind_walls']]):.0%}, "
          f"otherwise {np.median([j['tx_line_of_sight'] for j in jobs if not j['tx_behind_walls']]):.0%}", flush=True)
    if args.plan_only:
        return
    with ThreadPoolExecutor(args.procs) as pool:
        for name, status in pool.map(run, jobs):
            print(name, status, flush=True)
    print("STEP2_MISSIONS_DONE", flush=True)


if __name__ == "__main__":
    main()
