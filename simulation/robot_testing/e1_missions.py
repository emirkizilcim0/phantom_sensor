"""E1 mission planner + full-rate LiDAR visibility audit (v6 Phase 3.5, 13 Dec 2026). CPU only; renders nothing.

Development rooms only (slam_out/spatial/plan.json "dev": 24 rooms in Area_1/2/4/5). The sealed confirmation buildings
(Area_6, Proc_49-56) and plan["test"] are never read.

Each scenario is ONE physically sequential mission:
  approach (robot drives APPROACH_M along the route to s1) -> listen LISTEN_S at s1 -> drive to c -> listen at c ->
  drive to s3 -> listen at s3.
Travel time = distance / SPEED_MPS + TURN_OVERHEAD_S per leg. The hidden person follows ONE continuous trajectory
for the whole mission (base position + micro-motion parts from micro_parts: S stationary, B breathing only,
L breathing + shifts + occasional lean). The stationary-receiver control is its own mission: the same approach
line, then 3 x LISTEN_S at c, with the same person trajectory seed.

Visibility audit: EVERY LiDAR scan at 5.5 Hz from the first approach pose to the end of the mission, with the person
at the exact position of that instant (body circle 0.2 m). A scenario is accepted only with ZERO person returns; the
base position is re-drawn (+-0.15 m jitter, at most 30 tries) otherwise, and failures are recorded, never kept.

    python simulation/robot_testing/e1_missions.py   -> slam_out/v6/e1/manifest.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "simulation/robot_testing")]
from simulation import s3dis_robot_mission as sim  # noqa: E402

OUT = ROOT / "slam_out/v6/e1"
FS = 100
LISTEN_S = 10.0
SPEED_MPS = 0.4
TURN_OVERHEAD_S = 1.0
APPROACH_M = 1.5
SCAN_HZ = 5.5
MOTIONS = ("S", "B", "L")             # stationary / breathing only / breathing + shifts + lean


def motion_track(kind, n, seed):
    from v6_geometry_audit import micro_parts
    p = micro_parts(n, np.random.default_rng(seed))
    return {"S": np.zeros((n, 2)), "B": p["breathing"], "L": p["breathing"] + p["shifts"] + p["lean"]}[kind]


def timeline(room, win, stationary_control=False):
    """Robot poses over time [t, x, y, heading] at FS and the listening windows [(stop, packet_start, packet_end)]."""
    s1, c, s3 = (np.asarray(x, float) for x in room["stops"])
    u = np.asarray(room["u"], float)
    head = float(np.arctan2(u[1], u[0]))
    free = sim.largest_component(sim.plan_grid(win, 0.25))
    start = s1 - APPROACH_M * u
    if not (win_free(free, win, start) and sim.line_free(free, sim.xy_cell(win, start), sim.xy_cell(win, s1))):   # bounds first (13 Dec fix)
        start = s1                                                     # no room to approach along the line
    legs, windows = [], []

    def drive(a, b):
        d = float(np.linalg.norm(b - a))
        if d < 1e-6:
            return
        n = max(2, int(round((d / SPEED_MPS + TURN_OVERHEAD_S) * FS)))
        for k in range(n):
            legs.append(a + (b - a) * min(1.0, k / max(1, n - 1 - int(TURN_OVERHEAD_S * FS / 2))))

    def listen(p, stop):
        k0 = len(legs)
        for _ in range(int(LISTEN_S * FS)):
            legs.append(p.copy())
        windows.append((stop, k0, len(legs)))
    if stationary_control:
        drive(start, c)
        for _ in range(3):
            listen(c, 1)
    else:
        drive(start, s1)
        listen(s1, 0)
        drive(s1, c)
        listen(c, 1)
        drive(c, s3)
        listen(s3, 2)
    xy = np.array(legs)
    return xy, head, windows


def win_free(free, win, xy):
    r, c = sim.xy_cell(win, xy)
    return bool(0 <= r < free.shape[0] and 0 <= c < free.shape[1] and free[r, c])


def audit(win, xy, head, person_xy):
    """Every 5.5 Hz scan over the whole mission: number of person returns (must be 0)."""
    step = FS / SCAN_HZ
    hits, scans = 0, 0
    for i, k in enumerate(np.arange(0, len(xy), step).astype(int)):
        _a, _r, lab = sim.lidar_scan(win, (xy[k, 0], xy[k, 1], head), bodies=[(person_xy[k], sim.HUMAN_LIDAR_RADIUS, 0)],
                                     rng=np.random.default_rng(i), return_hits=True)
        hits += int((lab == 0).sum())
        scans += 1
    return scans, hits


def positions(room, tk):
    """(kind, label, base) for the matched mirror pair and the two realistic positions of this transmitter."""
    import spatial_feasibility as sf
    to = sf.frame(np.array(room["c"]), np.array(room["u"]))
    out = [("matched", int(to(p)[0] > 0), p) for p in (room["pL"], room["pR"])]
    k0 = 0 if tk == "robot_side" else sf.REALISTIC
    out += [("realistic", int(to(room["realistic"][k0 + j])[0] > 0), room["realistic"][k0 + j]) for j in range(sf.REALISTIC)]
    return out


def plan():
    import spatial_feasibility as sf
    from complex_csi_study import fold_units
    import os
    plan_file = os.environ.get("E1_PLAN", str(ROOT / "slam_out/spatial/plan.json"))
    rooms = json.loads(Path(plan_file).read_text())["dev"]
    if os.environ.get("E1_PLAN"):                         # procedural extension: one room per building = its own group
        groups = {r["name"]: r["area"] for r in rooms}
    else:
        groups = fold_units([r["name"] for r in rooms], "group")
    if os.environ.get("E1_ROOMS"):                       # timing / debugging subsets only
        rooms = [r for r in rooms if r["name"] in os.environ["E1_ROOMS"].split(",")]
    from multiprocessing import Pool
    jobs = [(room, groups[room["name"]]) for room in rooms]
    with Pool(int(os.environ.get("E1_PROCS", "6"))) as pool:
        parts = pool.starmap(plan_one_room, jobs)
    scen, rejected = [], []
    for sc, rj in parts:                                   # room order kept (deterministic)
        scen += sc
        rejected += rj
    return scen, rejected


def plan_one_room(room, group):
    import os
    scen, rejected = [], []
    groups = {room["name"]: group}
    for _once in (0,):
        win = sim.load_window(room["area"], room["window"])
        stops = [np.asarray(s, float) for s in room["stops"]]
        for ti, tk in enumerate(("robot_side", "human_side")):
            for pi, (kind, label, base0) in enumerate(positions(room, tk)):
                motions = ("S", "B", "L") if kind == "matched" else ("L",)
                if os.environ.get("E1_PRIMARY_ONLY"):        # extension rooms: only the primary missions
                    if kind != "matched":
                        continue
                    motions = ("B", "L")
                for m in motions:
                    for mode, stat in (("moving", False), ("stationary_receiver", True)):
                        if stat and (os.environ.get("E1_PRIMARY_ONLY") or not (kind == "matched" and m in ("B", "L"))):
                            continue
                        xy, head, windows = timeline(room, win, stat)
                        seed = [int(room["seed"]), ti, pi, MOTIONS.index(m), 71]
                        track = motion_track(m, len(xy) + 20, seed)
                        rng = np.random.default_rng(seed + [1])
                        ok = None
                        for attempt in range(30):
                            base = np.asarray(base0, float) + (rng.uniform(-0.15, 0.15, 2) if attempt else 0.0)
                            if win.occupied(base[None])[0] or any(sim.line_of_sight(win, q, base) for q in stops):
                                continue
                            n_scans, hits = audit(win, xy, head, base[None] + track[:len(xy)])
                            if hits == 0:
                                ok = (base, n_scans, attempt)
                                break
                        rec = dict(room=room["name"], area=room["area"], group=groups[room["name"]], wall_material=room["wall_material"],
                                   tx_key=tk, kind=kind, label=label, motion=m, mode=mode, seed=seed,
                                   mission_s=round(len(xy) / FS, 2), windows=[dict(stop=s, packets=[a, b]) for s, a, b in windows])
                        if ok is None:
                            rejected.append(rec)
                            continue
                        rec.update(person_base=[round(float(v), 3) for v in ok[0]], jitter_attempt=ok[2], lidar_scans_audited=ok[1],
                                   lidar_person_returns=0)
                        scen.append(rec)
            # one empty mission per transmitter (static scene; ESP32 noise is drawn offline)
            xy, head, windows = timeline(room, win, False)
            scen.append(dict(room=room["name"], area=room["area"], group=groups[room["name"]], wall_material=room["wall_material"],
                             tx_key=tk, kind="empty", label=None, motion=None, mode="moving", seed=[int(room["seed"]), ti, 99, 0, 71],
                             mission_s=round(len(xy) / FS, 2), windows=[dict(stop=s, packets=[a, b]) for s, a, b in windows]))
        print(room["name"], "accepted", len(scen), "rejected", len(rejected), flush=True)
    return scen, rejected


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    scen, rejected = plan()
    n_win = lambda S: sum(len(s["windows"]) for s in S)
    counts = {}
    for s in scen:
        k = f"{s['kind']}/{s['motion']}/{s['mode']}"
        counts[k] = counts.get(k, 0) + 1
    man = dict(created="13 Dec 2026", design=__doc__, listen_s=LISTEN_S, speed_mps=SPEED_MPS, turn_overhead_s=TURN_OVERHEAD_S,
               approach_m=APPROACH_M, scan_hz=SCAN_HZ, rooms=len({s["room"] for s in scen}),
               groups=sorted({s["group"] for s in scen}), areas=sorted({s["area"] for s in scen}),
               scenarios=len(scen), rejected=len(rejected), counts=counts, windows_10s=n_win(scen),
               mission_s_median=float(np.median([s["mission_s"] for s in scen if s["mode"] == "moving"])),
               scenario_list=scen, rejected_list=rejected)
    import os
    (OUT / os.environ.get("E1_MANIFEST", "manifest.json")).write_text(json.dumps(man, indent=1) + "\n")
    print(json.dumps({k: v for k, v in man.items() if k not in ("scenario_list", "rejected_list", "design")}, indent=1))


if __name__ == "__main__":
    main()
