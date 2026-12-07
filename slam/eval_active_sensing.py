"""Does active sensing find hidden people better? The same scenarios, three robot behaviours:

    stay     the robot parks after a first look around and keeps sensing there (today's behaviour)
    random   whenever a hidden person is reported with a spread-out heatmap, drive to a random reachable stop
    active   same trigger, but drive to the stop chosen by information gain (slam/active_sensing.py)

Each scenario is a held-out window (never used for training) with a person walking on their own; the
person's walk depends only on the seed, so all three behaviours face the same person. The robot runs the
full live system (SLAM, the four models, live Sionna ray tracing of the Wi-Fi), headless.

Scored on every scan where the person is hidden (simulator truth: no LiDAR beam hits them), after the
first look around:
    found              a person reported at all
    error_m            median position error when reported
    inside_80          the true position lies in the area holding 80% of the heatmap
    area_80_m2         size of that area

    python slam/eval_active_sensing.py            -> slam_out/active_sensing.json
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "slam"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

SCENARIOS = [  # (area, window, tx, seed): the two held-out test windows
    ("Area_1", (-21.6, 27, -8, 41), (-14.6, 34.5), 101),
    ("Area_1", (-21.6, 27, -8, 41), (-18.2, 30.5), 102),
    ("Area_5", (-11, -10, 2.6, 4), (-4.2, -3.0), 103),
    ("Area_5", (-11, -10, 2.6, 4), (-0.8, 0.5), 104),
    ("Area_1", (-21.6, 27, -8, 41), (-14.6, 34.5), 105),
    ("Area_1", (-21.6, 27, -8, 41), (-18.2, 30.5), 106),
    ("Area_5", (-11, -10, 2.6, 4), (-4.2, -3.0), 107),
    ("Area_5", (-11, -10, 2.6, 4), (-0.8, 0.5), 108),
    ("Area_1", (-21.6, 27, -8, 41), (-14.6, 34.5), 109),
    ("Area_1", (-21.6, 27, -8, 41), (-18.2, 30.5), 110),
    ("Area_5", (-11, -10, 2.6, 4), (-4.2, -3.0), 111),
    ("Area_5", (-11, -10, 2.6, 4), (-0.8, 0.5), 112),
    ("Area_1", (-21.6, 27, -8, 41), (-14.6, 34.5), 113),
    ("Area_1", (-21.6, 27, -8, 41), (-18.2, 30.5), 114),
    ("Area_5", (-11, -10, 2.6, 4), (-4.2, -3.0), 115),
    ("Area_5", (-11, -10, 2.6, 4), (-0.8, 0.5), 116),
]
# Tuning the behaviour uses other windows (the validation windows), never the test ones above.
TUNE_SCENARIOS = [
    ("Area_1", (-21.6, 3, -8, 17), (-14.6, 10.2), 301),
    ("Area_1", (-21.6, 3, -8, 17), (-14.6, 10.2), 302),
    ("Area_5", (8.5, -10, 22.1, 4), (15.3, -1.2), 303),
    ("Area_5", (8.5, -10, 22.1, 4), (15.3, -1.2), 304),
]
POLICIES = ("stay", "random", "active")
WARMUP_S, SENSE_S = 12.0, 8.0          # first look around; sensing before deciding to move


def spread_m2(belief, cell):
    """Size of the area holding 80% of the heatmap."""
    order = np.sort(np.asarray(belief).ravel())[::-1]
    return float((np.argmax(np.cumsum(order) >= 0.8 * order.sum()) + 1) * cell * cell)


def episode(area, window, tx, seed, policy, sim_seconds, sense_s=SENSE_S, min_area=0.0, drive_cost=None):
    import robot_rx_interactive as ri
    import active_sensing
    from active_sensing import MAX_PATH, drivable, reachable, should_look
    if drive_cost is not None:
        active_sensing.DRIVE_COST = drive_cost
    from models.tracking_common import CELL

    args = argparse.Namespace(area=area, window=window, tx=tx, checkpoints=ROOT / "slam_out", view=8.0,
                              rays=200000, depth=5, seed=seed)
    S = ri.Simulator(args, status=lambda *a: None)
    while S.csi["state"] == "starting":
        S._poll_worker()
        time.sleep(0.2)
    rng = np.random.default_rng(seed + 7)
    rows, still_since, moves = [], None, 0
    while S.t < sim_seconds:
        S.keys = {"a"} if S.t < WARMUP_S else set()              # first look around: turn in place
        t_end = time.perf_counter() + ri.SCAN_DT
        out = S.step(ri.SCAN_DT)
        while time.perf_counter() < t_end:
            S._poll_worker()
            time.sleep(0.01)
        moving = out["driving"]
        still_since = None if moving else (S.t if still_since is None else still_since)
        if S.t >= WARMUP_S and not S.route and still_since is not None and S.t - still_since >= sense_s \
                and policy != "stay" and should_look(out) and spread_m2(S.fusion.belief, CELL) >= min_area:
            if policy == "active":
                info = S.look()
            else:                                                  # random reachable stop, same rules
                f = S.fusion
                drive = drivable(f, out["robot"])
                info = None
                cand = []
                if drive is not None:
                    ok, stops, start = drive
                    dist, parent = reachable(ok, start, MAX_PATH / CELL)
                    cand = np.argwhere(np.isfinite(dist) & stops & (dist * CELL >= 1.0))
                if len(cand):
                    cell = tuple(cand[rng.integers(len(cand))])
                    path, cur = [], cell
                    while cur != start and cur[0] >= 0:
                        path.append(f.grid.centres[cur])
                        cur = tuple(parent[cur])
                    S.route = path[::-1][::3] + [f.grid.centres[cell]]
                    info = dict(stop=f.grid.centres[cell])
            moves += info is not None
            still_since = None
        if S.t >= WARMUP_S and out["truth"] == "NLoS":
            belief = np.asarray(S.fusion.belief)
            order = np.argsort(-belief)
            cum = np.cumsum(belief[order])
            n80 = int(np.argmax(cum >= 0.8)) + 1
            r, c, ok = S.fusion.grid.index(np.asarray(out["person"])[None])
            idx = int(r[0]) * S.fusion.grid.shape[1] + int(c[0])
            inside = bool(ok[0]) and idx in set(order[:n80].tolist())
            err = float(np.linalg.norm(out["est"] - out["person"])) if out["est"] is not None else np.nan
            rows.append((out["status"] != "none", err, inside, n80 * CELL * CELL))
    S.close()
    a = np.array(rows, float) if rows else np.zeros((0, 4))
    return dict(hidden_scans=len(a), moves=int(moves),
                found=float(a[:, 0].mean()) if len(a) else None,
                error_m=float(np.nanmedian(a[:, 1])) if len(a) and np.isfinite(a[:, 1]).any() else None,
                inside_80=float(a[:, 2].mean()) if len(a) else None,
                area_80_m2=float(np.median(a[:, 3])) if len(a) else None)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seconds", type=float, default=150.0, help="simulated seconds per episode")
    ap.add_argument("--scenarios", type=int, default=None)
    ap.add_argument("--set", choices=("test", "tune"), default="test")
    ap.add_argument("--policies", nargs="+", default=list(POLICIES))
    ap.add_argument("--sense", type=float, default=SENSE_S, help="seconds of sensing before deciding to move")
    ap.add_argument("--min-area", type=float, default=0.0, help="move only if the 80%% heatmap area is at least this (m2)")
    ap.add_argument("--drive-cost", type=float, default=None, help="bits per metre (default: slam/active_sensing.py)")
    ap.add_argument("--out", type=Path, default=ROOT / "slam_out" / "active_sensing.json")
    args = ap.parse_args()
    scen = SCENARIOS if args.set == "test" else TUNE_SCENARIOS
    out = args.out
    report = json.loads(out.read_text()) if out.is_file() else {}
    for area, window, tx, seed in scen[:args.scenarios]:
        for policy in args.policies:
            key = f"{area}_seed{seed}_{policy}"
            if key in report:
                continue
            t0 = time.time()
            report[key] = episode(area, window, tx, seed, policy, args.seconds, args.sense, args.min_area, args.drive_cost)
            print(key, json.dumps(report[key]), f"({time.time() - t0:.0f} s)", flush=True)
            out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    summary = {}
    report.pop("summary", None)
    report["settings"] = dict(sense_s=args.sense, min_area_m2=args.min_area, drive_cost=args.drive_cost, set=args.set)
    for policy in args.policies:
        rows = [v for k, v in report.items() if k.endswith(policy) and isinstance(v, dict) and v.get("hidden_scans")]
        if rows:
            w = np.array([r["hidden_scans"] for r in rows], float)
            summary[policy] = {m: round(float(np.average([r[m] if r[m] is not None else np.nan for r in rows], weights=w)), 3)
                               for m in ("found", "error_m", "inside_80", "area_80_m2")}
            summary[policy]["moves"] = int(sum(r["moves"] for r in rows))
    report["summary"] = summary
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
