"""GPU-B-lite room planning (CPU): run the GPU-A planner (rules R1, orthonormal route frame, every-scan LiDAR audit over
all design timelines, swept-body clearance, navigable legs) on every development room; never reads sealed sets.
    python simulation/v6next/gpub_plan.py -> slam_out/v6_next/04_dataset_design/gpub_all_rooms.json"""
import json, sys
from multiprocessing import Pool
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "simulation/robot_testing"), str(ROOT / "simulation/v6next")]
import gpua_plan as GP  # noqa: E402

if __name__ == "__main__":
    plan = GP.load_rooms()
    names = sorted(plan)
    for n in names:
        a = plan[n]["area"]
        assert a != "Area_6" and not (a.startswith("Proc_") and int(a[5:]) >= 49), n
    with Pool(7) as pool:
        res = pool.starmap(GP.plan_room, [(n, plan[n]) for n in names])
    out = {r["room"]: r for r in res}
    (ROOT / "slam_out/v6_next/04_dataset_design/gpub_all_rooms.json").write_text(json.dumps(out))
    for r in res:
        print(r["room"], r["area"], r["n_positions"], "".join(d for d, v in r["designs"].items() if v["available"]))
