"""transfer_02 planning (CPU). Frozen design: slam_out/v6_next/transfer_02/TRANSFER_02_PROTOCOL.md.

1. New procedural test buildings ProcT2_01..10 (procedural_building.build(7000 + i), v2=False = the generator of the
   development pool); duplicate / mirror / rotation check of the occupancy grid against every existing Proc_* area.
2. Rooms: validation = transfer_01 val rooms; training = all other transfer_01 rooms (train, fresh, repeat, region; TRAINING
   only); test = one room per new building (never used anywhere).
3. Stops per room (world): s1, c, s3 (room plan), m1, m2 (leg midpoints), z1, z3 (perpendicular offsets of s1 / s3) and
   L (perpendicular offset of c). The offset side is chosen from free space (navigation constraint), never from targets.
   Routes (10 s per listen; travel 0.4 m/s + 1 s per leg; all start at s1 heading toward c):
     COL3 s1,c,s3 | TRI3 s1,c,L | REP3 c,c,c | COL5 s1,m1,c,m2,s3 | DIV5 s1,z1,c,z3,s3
4. Frame (all routes): origin = s1, x = initial heading (unit s1 -> c), y = +90 deg (left). Constant for the mission.
5. Positions: <= 32 per room, hidden from EVERY scan of EVERY route (union audit), swept-body clearance; common to all
   routes. 6. Causal LiDAR maps at the end of every listen, 96 x 96 cells of 0.15 m over x in [-5.2, 9.2], y in
   [-7.2, 7.2] (frame above); every target and stop asserted inside.
    python simulation/v6next/t2_plan.py
"""
import hashlib
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "simulation"), str(ROOT / "simulation/robot_testing"), str(ROOT / "simulation/v6next")]
from simulation import s3dis_robot_mission as sim  # noqa: E402
import gpua_plan as GP  # noqa: E402

OUT = ROOT / "slam_out/v6_next/transfer_02"
CACHE = Path("D:/kiroshi_cache/v6_next/transfer_02")
ROUTES = {"COL3": ["s1", "c", "s3"], "TRI3": ["s1", "c", "L"], "REP3": ["c", "c", "c"],
          "COL5": ["s1", "m1", "c", "m2", "s3"], "DIV5": ["s1", "z1", "c", "z3", "s3"]}
GX0, GY0, CELL, G = -5.2, -7.2, 0.15, 96
NEW = [f"ProcT2_{i:02d}" for i in range(1, 21)]


def gen_building(i):
    import procedural_building as P
    maps, meta = P.build(7000 + i, v2=False)
    name = f"ProcT2_{i:02d}"
    np.savez_compressed(sim.AREA_DIR / f"{name}.npz", **maps)
    return name, maps["occ"]


def dup_check(new_occ):
    """Exact match of the new grid (or any 90-degree rotation / mirror) against every existing Proc area."""
    hashes = {}
    for f in sorted(sim.AREA_DIR.glob("Proc_*.npz")):
        o = np.load(f)["occ"]
        hashes[hashlib.sha256(np.ascontiguousarray(o).tobytes()).hexdigest()] = f.stem
    hits = {}
    for name, o in new_occ.items():
        for k in range(4):
            for m in (o, o[:, ::-1]):
                h = hashlib.sha256(np.ascontiguousarray(np.rot90(m, k)).tobytes()).hexdigest()
                if h in hashes:
                    hits[name] = hashes[h]
    return hits


def plan_new_room(name):
    import spatial_feasibility as sf
    i = int(name[-2:])
    rng = np.random.default_rng([20261216, i])
    d = np.load(sim.AREA_DIR / f"{name}.npz")
    lo = np.asarray(d["origin"], float); hi = lo + np.array(d["occ"].shape[::-1]) * float(d["res"])
    for _ in range(80):
        side = 7.0 if rng.random() < 0.5 else 10.0
        if np.any(hi - lo < side):
            side = float(min(hi - lo)) - 0.1
        cc = rng.uniform(lo + side / 2, hi - side / 2)
        box = [round(float(v), 2) for v in (cc[0] - side / 2, cc[1] - side / 2, cc[0] + side / 2, cc[1] + side / 2)]
        win = sim.load_window(name, box)
        if not 0.03 <= float(win.wall[1:-1, 1:-1].mean()) <= 0.35:
            continue
        try:
            p = sf.plan_room(win, rng, tries=1500)
        except ValueError:
            continue
        if p is not None:
            return dict(name=name.lower(), area=name, window=box, wall_material=str(rng.choice(sf.MATERIALS)), seed=int(rng.integers(1 << 30)), **p)
    return None


def frame(room):
    s1, c = np.asarray(room["stops"][0], float), np.asarray(room["stops"][1], float)
    u = (c - s1) / np.linalg.norm(c - s1)
    return s1, u, np.array([-u[1], u[0]])


def plan_routes(room):
    win = sim.load_window(room["area"], room["window"])
    free = GP.free_grid(win)
    s1, c, s3 = (np.asarray(x, float) for x in room["stops"])
    o, u, v = frame(room)
    st = dict(s1=s1, c=c, s3=s3, m1=(s1 + c) / 2, m2=(c + s3) / 2)
    side = {}
    for k, b in (("z1", "s1"), ("z3", "s3"), ("L", "c")):     # each offset: free side and largest free width
        for w in (1.0, 0.8, 0.6, 0.45, 0.3):
            pick = next((sg for sg in (1.0, -1.0) if GP.leg_ok(free, win, st[b], st[b] + sg * w * v)), None)
            if pick is not None:
                st[k] = st[b] + pick * w * v; side[k] = (pick, w); break
    if len(side) < 3:
        return None, "no free perpendicular offset"
    routes, poses = {}, []
    for rn, names in ROUTES.items():
        xy, wins = GP.timeline([st[k] for k in names], 10.0, u, win, free)
        if xy is None:
            return None, f"route {rn} blocked"
        routes[rn] = dict(stops=names, windows=[dict(stop=names[i], k0=k0, k1=k1) for i, k0, k1 in wins], mission_s=len(xy) / 100.0)
        poses.append((rn, xy))
    allp = np.concatenate([xy[:: int(round(100 / 5.5))] for _, xy in poses])
    seed = int(hashlib.sha256(f"t2|{room['name']}".encode()).hexdigest()[:8], 16)
    room2 = dict(room, c=c.tolist())
    pos, info = GP.sample_positions(room2, win, allp, np.random.default_rng(seed))
    to = lambda q: np.stack([(np.asarray(q) - o) @ u, (np.asarray(q) - o) @ v], -1)
    P = to(pos) if len(pos) else np.zeros((0, 2))
    ok = (P[:, 0] > GX0 + 0.3) & (P[:, 0] < GX0 + G * CELL - 0.3) & (np.abs(P[:, 1]) < 7.2 - 0.3)
    pos, P = pos[ok], P[ok]
    # causal maps per route
    maps = {}
    for rn, xy in poses:
        maps[rn] = causal_maps(win, xy, routes[rn]["windows"], o, u, v, room["name"])
    S = {k: to(x).tolist() for k, x in st.items()}
    for k, x in S.items():
        assert GX0 < x[0] < GX0 + G * CELL and abs(x[1]) < 7.2, (room["name"], k)
    tx = to(np.asarray(room["tx"]["robot_side"], float)).tolist()
    return dict(room=room["name"], area=room["area"], stops_world={k: x.tolist() for k, x in st.items()}, stops=S, tx=tx,
                frame=dict(origin=o.tolist(), u=u.tolist(), v=v.tolist()), offset_side=side, routes=routes,
                positions_world=pos.tolist(), positions=P.tolist(), audit=dict(scans=int(len(allp)), **info), maps=maps), None


def causal_maps(win, xy, wins, o, u, v, name):
    steps = np.arange(0.12, 12.0, CELL * 0.5)
    free = np.zeros((G, G), np.int32); hit = np.zeros((G, G), np.int32)

    def idx(p):
        q = np.stack([(p - o) @ u, (p - o) @ v], -1)
        i = np.floor((q[:, 1] - GY0) / CELL).astype(int); j = np.floor((q[:, 0] - GX0) / CELL).astype(int)
        k = (i >= 0) & (i < G) & (j >= 0) & (j < G)
        return i[k], j[k]
    scan_k = np.arange(0, len(xy), 100 / 5.5).astype(int)
    out, done = [], 0
    seed = int(hashlib.sha256(name.encode()).hexdigest()[:8], 16)
    for w in wins:
        for s_i, k in enumerate(scan_k):
            if k < done or k >= w["k1"]:
                continue
            ang, dist = sim.lidar_scan(win, (xy[k, 0], xy[k, 1], 0.0), rng=np.random.default_rng([seed, s_i]))[:2]
            rays = np.radians(360.0 - ang); r = dist / 1000.0
            m = steps[:, None] < r[None]
            np.add.at(free, idx(np.c_[(xy[k, 0] + steps[:, None] * np.cos(rays)[None])[m], (xy[k, 1] + steps[:, None] * np.sin(rays)[None])[m]]), 1)
            e = r < 11.9
            np.add.at(hit, idx(np.c_[xy[k, 0] + r[e] * np.cos(rays[e]), xy[k, 1] + r[e] * np.sin(rays[e])]), 1)
        done = w["k1"]
        occ = (hit >= 1) & (hit * 3 >= free); fr = (free > 0) & ~occ
        out.append(np.stack([occ, fr, ~(occ | fr)]).astype(np.uint8))
    return np.stack(out)


def job(room):
    r, why = plan_routes(room)
    if r is None:
        return room["name"], None, why
    maps = r.pop("maps")
    np.savez_compressed(CACHE / f"maps_{r['room']}.npz", **maps)
    return room["name"], r, None


def main():
    OUT.mkdir(parents=True, exist_ok=True); CACHE.mkdir(parents=True, exist_ok=True)
    with Pool(5) as pool:
        built = dict(pool.map(gen_building, range(1, 21)))
    dups = dup_check(built)
    assert not dups, dups
    with Pool(5) as pool:
        new_rooms = pool.map(plan_new_room, NEW)
    s01 = json.loads((ROOT / "slam_out/v6_next/transfer_01/split.json").read_text())["parts"]
    plan = GP.load_rooms()
    reg = list(json.loads((ROOT / "slam_out/v6_next/transfer_01/region/split.json").read_text())["rooms"])
    trainset = s01["train"] + s01["fresh"] + s01["repeat"] + reg             # transfer_01 rooms reused for TRAINING only
    rooms = [plan[n] for n in trainset + s01["val"]] + [r for r in new_rooms if r is not None]
    part = {**{n: "train" for n in trainset}, **{n: "val" for n in s01["val"]}, **{r["name"]: "test" for r in new_rooms if r}}
    with Pool(6) as pool:
        res = pool.map(job, rooms)
    man = dict(created="16 Dec 2026", routes=ROUTES, grid=dict(x0=GX0, y0=GY0, cell=CELL, n=G), duplicates_checked=len(built),
               rooms={}, rejected={})
    for name, r, why in res:
        if r is None:
            man["rejected"][name] = why
        else:
            man["rooms"][name] = dict(r, part=part[name], n=len(r["positions"]))
    man["new_buildings_unplannable"] = [n for n, r in zip(NEW, new_rooms) if r is None]
    man["sha256"] = hashlib.sha256(json.dumps(man["rooms"], sort_keys=True).encode()).hexdigest()
    (OUT / "manifest.json").write_text(json.dumps(man, indent=1))
    for p in ("train", "val", "test"):
        rr = [v for v in man["rooms"].values() if v["part"] == p]
        print(p, len(rr), "rooms", sum(v["n"] for v in rr), "positions", "left", sum(int((np.array(v["positions"])[:, 1] > 0).sum()) for v in rr if v["n"]))
    print("rejected", man["rejected"], "unplannable", man["new_buildings_unplannable"])


if __name__ == "__main__":
    main()
