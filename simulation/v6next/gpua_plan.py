"""GPU-A plan (CPU only): rooms, navigable stops for every listening design, hidden positions, audits, manifest.

Rooms (frozen before any GPU-A result): 6 S3DIS development rooms from 6 distinct E1 clusters in 4 areas and 6
procedural development buildings; pre-declared reserves (first from an area not yet represented, else in listed order) replace a room that cannot host >= 16 positions.
Sealed sets (Area_6, Proc_49-56, plan["test"]) are never read: rooms come from the "dev" lists only.

Per room (world frame; route frame = origin c, x along u, y along n = toward the hidden side):
  stops   s1, c, s3 (E1 straight route); L = c + d*m (m = -n or +n, whichever leg is free; non-collinear);
          nwC / nwS3 = the farthest navigable point from c / s3 along +n (near the shared wall, >= 0.4 m move);
          e0 = s1 - d*u, e4 = s3 + d*u (extended route) when navigable. Navigable = in the largest free component
          of the 0.25 m-radius planning grid and every leg in free space (straight legs only).
  designs A: s1,c,s3 x10 s | B: s1,c,L x10 s | C: s1,c,s3,nwC,nwS3 x10 s | D: s1,c,s3 x30 s |
          E1: s1,c,s3 x16.7 s (= C's 50 s listening) | E2: c,nwC,nwS3 x10 s (= A's 30 s) | X: e0,s1,c,s3,e4 x10 s
          (a design is dropped for a room if any of its stops is not navigable; recorded)
  timelines: approach 1.5 m along u when free, travel 0.4 m/s + 1 s per leg, 100 Hz (E1 conventions).
  REVISION R1 (16 Dec, before any GPU run; planner feasibility): positions 1.0-6.0 m from c; L leg 0.75 m..d;
          room accepted with >= 16 positions (S3DIS buildings have few never-visible spots); more reserves;
          the extended design X is audited separately (its stops see further) and analysed on its unseen subset.
  positions: 32 continuous, Poisson-disk >= 0.4 m, 1.0-6.0 m from c, not in line of sight of c (behind a wall or
          obstacle), swept-body clearance (0.30 m body half-width + 0.05 m motion) from every occupied cell, and an
          every-scan 5.5 Hz LiDAR audit (body circle 0.35 m) over the timelines of ALL designs: zero returns.

    python simulation/v6next/gpua_plan.py   -> slam_out/v6_next/04_dataset_design/gpua_manifest.json
"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "simulation/robot_testing")]
from simulation import s3dis_robot_mission as sim  # noqa: E402

OUT = ROOT / "slam_out/v6_next/04_dataset_design/gpua_manifest.json"
ROOMS_S3DIS = ["dev_01", "dev_03", "dev_16", "dev_13", "dev_02", "dev_11"]
RESERVE_S3DIS = ["dev_21", "dev_22", "dev_12", "dev_17", "dev_09", "dev_06", "dev_00", "dev_04"]
ROOMS_PROC = ["proc_01", "proc_05", "proc_10", "proc_15", "proc_20", "proc_25"]
RESERVE_PROC = ["proc_30", "proc_35", "proc_40"]
FS, SPEED, TURN, APPROACH, SCAN_HZ = 100, 0.4, 1.0, 1.5, 5.5
BODY_HALF, MOTION_MARGIN, N_POS, MIN_SEP = 0.30, 0.05, 32, 0.4
DESIGNS = {"A": (["s1", "c", "s3"], 10.0), "B": (["s1", "c", "L"], 10.0), "C": (["s1", "c", "s3", "nwC", "nwS3"], 10.0),
           "D": (["s1", "c", "s3"], 30.0), "E1": (["s1", "c", "s3"], 50.0 / 3), "E2": (["c", "nwC", "nwS3"], 10.0),
           "X": (["e0", "s1", "c", "s3", "e4"], 10.0)}


def load_rooms():
    plan = {}
    for f in ("slam_out/spatial/plan.json", "slam_out/v6/e1/plan_proc.json"):
        for r in json.loads((ROOT / f).read_text())["dev"]:
            plan[r["name"]] = r
    return plan


def route_frame(room):
    """Orthonormal route frame: u_hat = u / |u|, n_hat = u_hat rotated by +-90 deg with the sign of the plan's n.
    The plan's u and n are rounded to 3 decimals (|u| deviates by up to 5e-4): never use them for route coordinates.
    (Stops L / nw / e were placed in WORLD coordinates with the plan vectors; they are recorded as world points.)"""
    u, n = np.asarray(room["u"], float), np.asarray(room["n"], float)
    uh = u / np.linalg.norm(u)
    nh = np.array([-uh[1], uh[0]])
    nh = nh * np.sign(nh @ n)
    return uh, nh


def free_grid(win):
    return sim.largest_component(sim.plan_grid(win, 0.25))


def nav(free, win, p):
    r, c = sim.xy_cell(win, p)
    return bool(0 <= r < free.shape[0] and 0 <= c < free.shape[1] and free[r, c])


def leg_ok(free, win, a, b):
    return nav(free, win, a) and nav(free, win, b) and sim.line_free(free, sim.xy_cell(win, a), sim.xy_cell(win, b))


def make_stops(room, win, free):
    s1, c, s3 = (np.asarray(x, float) for x in room["stops"])
    u, n = np.asarray(room["u"], float), np.asarray(room["n"], float)
    d = float(room["spacing"])
    st = {"s1": s1, "c": c, "s3": s3}
    for leg in np.arange(d, 0.749, -0.05):                     # longest free perpendicular leg in [0.75 m, d]
        p = next((c + leg * m for m in (-n, n) if leg_ok(free, win, c, c + leg * m)), None)
        if p is not None:
            st["L"] = p
            break

    def toward_wall(p0):
        last = None
        for t in np.arange(0.05, 4.0, 0.05):
            q = p0 + t * n
            if not leg_ok(free, win, p0, q):
                break
            last = q
        return last if last is not None and np.linalg.norm(last - p0) >= 0.4 else None
    for k, p0 in (("nwC", c), ("nwS3", s3)):
        q = toward_wall(p0)
        if q is not None:
            st[k] = q
    if leg_ok(free, win, s1, s1 - d * u):
        st["e0"] = s1 - d * u
    if leg_ok(free, win, s3, s3 + d * u):
        st["e4"] = s3 + d * u
    return st


def timeline(stops_xy, listen_s, u, win, free):
    """Robot xy at FS over: approach -> (listen, drive)* ; windows [(stop_index, k0, k1)]. Legs must be free."""
    start = stops_xy[0] - APPROACH * u
    if not leg_ok(free, win, start, stops_xy[0]):
        start = stops_xy[0]
    pts, wins = [], []

    def drive(a, b):
        dist = float(np.linalg.norm(b - a))
        if dist < 1e-6:
            return
        k = max(2, int(round((dist / SPEED + TURN) * FS)))
        for i in range(k):
            pts.append(a + (b - a) * min(1.0, i / max(1, k - 1 - int(TURN * FS / 2))))
    drive(start, stops_xy[0])
    for i, p in enumerate(stops_xy):
        if i:
            if not leg_ok(free, win, stops_xy[i - 1], p):
                return None, None
            drive(stops_xy[i - 1], p)
        k0 = len(pts)
        pts.extend([p.copy()] * int(round(listen_s * FS)))
        wins.append((i, k0, len(pts)))
    return np.array(pts), wins


def static_ranges(win, pose_xy):
    """Static-map LiDAR ranges (360 beams) for a pose (no bodies, no noise)."""
    a, r = sim.lidar_scan(win, (pose_xy[0], pose_xy[1], 0.0), noise=0.0, rng=np.random.default_rng(0))[:2]
    th = np.radians((360.0 - a) % 360.0)                     # back to counter-clockwise angles
    return th, r / 1000.0


def visible(win, poses, cand, radius):
    """[n_cand] bool: any beam of any pose hits a circle (radius) at the candidate before the static map."""
    vis = np.zeros(len(cand), bool)
    for p in poses:
        th, rng_m = static_ranges(win, p)
        d = np.stack([np.cos(th), np.sin(th)], 1)
        f = p[None] - cand                                    # [C, 2]
        b = f @ d.T                                           # [C, 360]
        disc = b ** 2 - ((f ** 2).sum(1)[:, None] - radius ** 2)
        t = -b - np.sqrt(np.maximum(disc, 0))
        vis |= ((disc > 0) & (t > 0.12) & (t < rng_m[None])).any(1)
    return vis


def sample_positions(room, win, poses, rng):
    c, n, u = (np.asarray(room[k], float) for k in ("c", "n", "u"))
    body_free = sim.erode(win.floor, int(np.ceil((BODY_HALF + MOTION_MARGIN) / win.res)))
    rr, cc = np.nonzero(body_free)
    xy = win.origin + (np.stack([cc, rr], 1) + 0.5) * win.res
    dist = np.linalg.norm(xy - c, axis=1)
    keep = (dist >= 1.0) & (dist <= 6.0)
    xy = xy[keep]
    xy = xy[[not sim.line_of_sight(win, c, p) for p in xy]]
    if len(xy) == 0:
        return np.zeros((0, 2)), dict(candidates=0)
    xy = xy[rng.permutation(len(xy))][:1500] + rng.uniform(-win.res / 2, win.res / 2, (min(len(xy), 1500), 2))
    vis = visible(win, poses, xy, BODY_HALF + MOTION_MARGIN)
    ok = xy[~vis]
    chosen = []
    for p in ok:                                              # Poisson-disk in random order
        if all(np.linalg.norm(p - q) >= MIN_SEP for q in chosen):
            chosen.append(p)
        if len(chosen) == N_POS:
            break
    return np.array(chosen), dict(candidates=int(len(xy)), not_visible=int(len(ok)))


def plan_room(name, room):
    win = sim.load_window(room["area"], room["window"])
    free = free_grid(win)
    st = make_stops(room, win, free)
    u = np.asarray(room["u"], float)
    designs, poses = {}, []
    for dn, (names, listen) in DESIGNS.items():
        if not all(k in st for k in names):
            designs[dn] = dict(available=False, missing=[k for k in names if k not in st])
            continue
        xy, wins = timeline([st[k] for k in names], listen, u, win, free)
        if xy is None:
            designs[dn] = dict(available=False, missing=["leg blocked"])
            continue
        designs[dn] = dict(available=True, stops=names, listen_s=listen, mission_s=len(xy) / FS,
                           windows=[dict(stop=names[i], k0=k0, k1=k1) for i, k0, k1 in wins])
        if dn != "X":                                         # X (extended) is audited separately on the chosen set
            poses.append(xy[:: int(round(FS / SCAN_HZ))])
        else:
            poses_x = xy[:: int(round(FS / SCAN_HZ))]
    poses = np.concatenate(poses)
    seed = int(hashlib.sha256(f"gpua|{name}|2026-12-16".encode()).hexdigest()[:8], 16)
    pos, info = sample_positions(room, win, poses, np.random.default_rng(seed))
    if designs.get("X", {}).get("available") and len(pos):
        designs["X"]["unseen_position_mask"] = (~visible(win, poses_x, pos, BODY_HALF + MOTION_MARGIN)).tolist()
    uh, nh = route_frame(room)
    to_route = lambda p: [float((p - np.asarray(room["c"])) @ uh), float((p - np.asarray(room["c"])) @ nh)]
    for p in pos:                                             # round trip must be exact (review item 3)
        r = to_route(p)
        assert np.linalg.norm(np.asarray(room["c"]) + r[0] * uh + r[1] * nh - p) <= 1e-9
    return dict(room=name, area=room["area"], wall_material=room["wall_material"], c=room["c"], u=room["u"], n=room["n"],
                u_hat=uh.tolist(), n_hat=nh.tolist(),
                spacing=room["spacing"], tx=room["tx"], stops={k: v.tolist() for k, v in st.items()}, designs=designs,
                positions_world=pos.tolist(), positions_route=[to_route(p) for p in pos], n_positions=int(len(pos)),
                audit=dict(scan_poses=int(len(poses)), body_circle_m=BODY_HALF + MOTION_MARGIN, **info), position_seed=seed)


def main():
    plan = load_rooms()
    for r in ROOMS_S3DIS + RESERVE_S3DIS + ROOMS_PROC + RESERVE_PROC:
        assert r in plan, r
        assert plan[r]["area"] not in ("Area_6",) and not (plan[r]["area"].startswith("Proc_") and int(plan[r]["area"][5:]) >= 49), r
    from multiprocessing import Pool
    names = ROOMS_S3DIS + RESERVE_S3DIS + ROOMS_PROC + RESERVE_PROC
    with Pool(6) as pool:
        res = pool.starmap(plan_room, [(n, plan[n]) for n in names])
    by = {r["room"]: r for r in res}
    chosen = []
    for main_list, reserve in ((ROOMS_S3DIS, RESERVE_S3DIS), (ROOMS_PROC, RESERVE_PROC)):
        pool_ = list(reserve)
        for n in main_list:
            if by[n]["n_positions"] >= 16:
                chosen.append(n)
            else:
                ok = [a for a in pool_ if by[a]["n_positions"] >= 16 and a not in chosen]
                areas = {by[x]["area"] for x in chosen}
                pick = next((a for a in ok if by[a]["area"] not in areas), ok[0] if ok else None)   # prefer new areas
                if pick:
                    chosen.append(pick)
                    pool_.remove(pick)
    man = dict(created="16 Dec 2026", rule=__doc__.split("\n\n")[1], rooms=[by[n] for n in chosen],
               all_planned={n: dict(n_positions=by[n]["n_positions"], designs={d: v["available"] for d, v in by[n]["designs"].items()})
                            for n in names})
    man["manifest_sha256"] = hashlib.sha256(json.dumps(man["rooms"], sort_keys=True).encode()).hexdigest()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(man, indent=1))
    for n in names:
        r = by[n]
        print(n, r["area"], "pos", r["n_positions"], "designs", "".join(d for d, v in r["designs"].items() if v["available"]),
              "stops", ",".join(r["stops"]), "chosen" if n in chosen else "")


if __name__ == "__main__":
    main()
