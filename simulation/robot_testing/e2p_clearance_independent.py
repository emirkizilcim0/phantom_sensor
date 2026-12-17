"""Independent re-implementation (Claude, 15 Dec) of the E-box clearance audit for the 96 E2 pilot missions.
Own code: Liang-Barsky segment clipping against the axis-aligned 0.45 x 0.24 m box footprint (Scene6 places the box
unrotated at person + micro-motion), and rectangle overlap for furniture. Same geometry SOURCE as the renderer
(centre-line wall segments + sim.scene_boxes furniture); trace starts every 10 packets in the three windows."""
import json, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "simulation/robot_testing")]
from simulation import s3dis_robot_mission as sim
from e1_missions import motion_track
from v6_geometry_audit import centreline_walls

HALF = np.asarray(sim.HUMAN[2][:2], float) / 2
EPS = 1e-6


def seg_hits_box(p, q, lo, hi):
    t0, t1 = 0.0, 1.0
    d = q - p
    for k in range(2):
        if abs(d[k]) < 1e-15:
            if p[k] <= lo[k] + EPS or p[k] >= hi[k] - EPS:
                return False
        else:
            a, b = (lo[k] + EPS - p[k]) / d[k], (hi[k] - EPS - p[k]) / d[k]
            t0, t1 = max(t0, min(a, b)), min(t1, max(a, b))
            if t0 > t1:
                return False
    return True


def main():
    M = json.loads((ROOT / "slam_out/v6/e2_pilots/POSITION_MANIFEST.json").read_text())
    plans = {r["name"]: r for f in ("slam_out/spatial/plan.json", "slam_out/v6/e1/plan_proc.json") for r in json.loads((ROOT / f).read_text())["dev"]}
    out, total = {}, 0
    for ro in M["rooms"]:
        r = plans[ro["room"]]
        win = sim.load_window(r["area"], r["window"])
        _walls, furn = sim.scene_boxes(win)
        segs = [(np.asarray(a, float), np.asarray(b, float)) for a, b, _ in centreline_walls(win)]
        fr = [(np.asarray(c) - np.asarray(s) / 2, np.asarray(c) + np.asarray(s) / 2) for c, s in furn]
        starts = np.concatenate([np.arange(*w["packets"], 10) for w in ro["windows"]])
        n = max(w["packets"][1] for w in ro["windows"]) + 20
        for p in ro["positions"]:
            pts = motion_track(p["motion"], n, p["seed"])[starts] + np.asarray(p["world"])
            wall = np.array([any(seg_hits_box(a, b, c - HALF, c + HALF) for a, b in segs) for c in pts])
            fur = np.array([any(((c + HALF) > lo + EPS).all() and ((c - HALF) < hi - EPS).all() for lo, hi in fr) for c in pts])
            total += len(pts)
            if (wall | fur).any():
                out[p["pid"]] = dict(origin=p["origin"], wall=int(wall.sum()), furniture=int(fur.sum()), either=int((wall | fur).sum()),
                                     trace_starts=len(pts))
    res = dict(method=__doc__.strip(), trace_starts_total=total, flagged=out,
               flagged_trace_starts=int(sum(v["either"] for v in out.values())))
    (ROOT / "slam_out/v6/e2_pilots/clearance_independent.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res["flagged"], indent=0), res["flagged_trace_starts"], "of", total)


if __name__ == "__main__":
    main()
