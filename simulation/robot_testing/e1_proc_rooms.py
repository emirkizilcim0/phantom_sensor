"""E1 extension (13 Dec 2026, Phase 3.5 power analysis): one development room per NON-sealed procedural building
(Proc_01-48), planned exactly like slam_out/spatial/plan.json (spatial_feasibility.plan_room: three-stop route, matched
mirror pair hidden from the route, robot-side / human-side transmitters, realistic hidden positions). Sealed
buildings (Area_6, Proc_49-56) and Area_3 (the spatial plan's test rooms) are never read.

    python simulation/robot_testing/e1_proc_rooms.py   -> slam_out/v6/e1/plan_proc.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "simulation/robot_testing")]
from simulation import s3dis_robot_mission as sim  # noqa: E402

SEALED = {"Area_6", "Area_3"} | {f"Proc_{i}" for i in range(49, 57)}


def plan_building(i):
    import spatial_feasibility as sf
    area = f"Proc_{i:02d}"
    assert area not in SEALED
    rng = np.random.default_rng([20261213, i])
    d = np.load(sim.AREA_DIR / f"{area}.npz")
    lo = np.asarray(d["origin"], float)
    hi = lo + np.array(d["occ"].shape[::-1]) * float(d["res"])
    for _ in range(60):
        side = 7.0 if rng.random() < 0.5 else 10.0
        if np.any(hi - lo < side):
            side = float(min(hi - lo)) - 0.1
        cc = rng.uniform(lo + side / 2, hi - side / 2)
        box = [round(float(v), 2) for v in (cc[0] - side / 2, cc[1] - side / 2, cc[0] + side / 2, cc[1] + side / 2)]
        win = sim.load_window(area, box)
        try:
            if not 0.03 <= float(win.wall[1:-1, 1:-1].mean()) <= 0.35:
                continue
            p = sf.plan_room(win, rng, tries=1500)
        except ValueError:
            continue
        if p is None:
            continue
        return dict(name=f"proc_{i:02d}", area=area, window=box, wall_material=str(rng.choice(sf.MATERIALS)),
                    seed=int(rng.integers(1 << 30)), **p)
    return None


def main():
    from multiprocessing import Pool
    with Pool(8) as pool:
        res = pool.map(plan_building, range(1, 49))
    rooms = [r for r in res if r is not None]
    out = ROOT / "slam_out/v6/e1/plan_proc.json"
    out.write_text(json.dumps(dict(dev=rooms, note="one room per non-sealed procedural building Proc_01-48; "
                                                   "planned with spatial_feasibility.plan_room"), indent=1) + "\n")
    print("planned", len(rooms), "of 48 buildings; missing:", [f"Proc_{i:02d}" for i, r in zip(range(1, 49), res) if r is None])


if __name__ == "__main__":
    main()
