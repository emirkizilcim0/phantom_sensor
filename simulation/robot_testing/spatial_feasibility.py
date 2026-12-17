"""Controlled three-stop spatial feasibility (Task 1, 13 Dec 2026). Rule: slam_out/spatial/rule.txt.

Can ONE mobile Wi-Fi receiver tell where an unseen, roughly stationary person behind a wall is, by combining
observations from several robot positions? Matched scenarios: the same room, route, Tx and walls, with the person
at a position or at its mirror image along the robot's direction of travel.

    python simulation/robot_testing/spatial_feasibility.py plan                 -> slam_out/spatial/plan.json
    python simulation/robot_testing/spatial_feasibility.py render --rooms dev:0-11 [--procs 2]
                                                                                -> D:/kiroshi_cache/spatial/<room>.npz
    python simulation/robot_testing/spatial_feasibility.py features             -> D:/kiroshi_cache/spatial/features.pkl
    python simulation/robot_testing/spatial_feasibility.py evaluate [--final]   -> slam_out/spatial/{dev,final}.json
    python simulation/robot_testing/spatial_feasibility.py smoke                (tiny: checks the whole chain)

Separate from the installed system: reads only the S3DIS maps, the simulator and the frozen v4 Wi-Fi network.
"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from simulation import s3dis_robot_mission as sim  # noqa: E402

OUT_DIR = Path("D:/kiroshi_cache/spatial")
PLAN = ROOT / "slam_out/spatial/plan.json"
DEV_AREAS, TEST_AREAS = ("Area_1", "Area_2", "Area_4", "Area_5"), ("Area_3", "Area_6")
FS, OBS_N = 100, 1000                                   # 10 s per observation
OBS_T0 = (0, 12, 24, 36, 46)                            # seconds: s1, c, s3, c, c (2 s driving between stops)
OBS_STOP = (0, 1, 2, 1, 1)
REPS, EMPTY_REPS, REALISTIC = 3, 2, 2
MATERIALS = ("plasterboard", "plasterboard", "brick", "concrete")


# =========================================================================== geometry / plan
def at(grid, win, xy):
    r, c = sim.xy_cell(win, xy)
    return bool(0 <= r < grid.shape[0] and 0 <= c < grid.shape[1] and grid[r, c])


def wall_between(win, a, b, margin=0.2):
    """A wall cell (not furniture) on the segment a -> b, ignoring `margin` metres at both ends."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = float(np.linalg.norm(b - a))
    if d <= 2 * margin:
        return False
    t = np.linspace(margin / d, 1 - margin / d, int(d / (win.res * 0.5)) + 2)
    pts = a[None] + (b - a)[None] * t[:, None]
    r, c = win.to_cell(pts)
    ok = (r >= 0) & (r < win.wall.shape[0]) & (c >= 0) & (c < win.wall.shape[1])
    return bool(win.wall[r[ok], c[ok]].any())


RING = 0.40                                              # body radius 0.2 m + jitter 0.15 m + margin


def body_hidden(win, route, p):
    """A wall separates every route point from the person's centre AND from 8 points on a 0.4 m ring around it
    (the LiDAR sees a 0.2 m body circle, and the position is jittered by up to 0.15 m)."""
    pts = [np.asarray(p, float)] + [np.asarray(p, float) + RING * np.array([np.cos(t), np.sin(t)])
                                    for t in np.linspace(0, 2 * np.pi, 8, endpoint=False)]
    return all(wall_between(win, q, x, 0.1) and not sim.line_of_sight(win, q, x) for q in route for x in pts)


def frame(c, u):
    """Route frame: origin c, x along the travel direction u, y to its left."""
    u = np.asarray(u, float) / np.linalg.norm(u)
    R = np.array([u, [-u[1], u[0]]])
    return lambda q: (np.asarray(q, float) - c) @ R.T


def plan_room(win, rng, tries=4000):
    rf = sim.largest_component(sim.plan_grid(win, 0.25))
    pf = sim.plan_grid(win, 0.25)
    tf = sim.largest_component(sim.plan_grid(win, 0.15))
    rcells = sim.cell_xy(win, np.argwhere(rf))
    tcells = sim.cell_xy(win, np.argwhere(tf))
    pcells = sim.cell_xy(win, np.argwhere(pf))
    for _ in range(tries):
        c = rcells[rng.integers(len(rcells))]
        ang = rng.uniform(0, 2 * np.pi)
        u = np.array([np.cos(ang), np.sin(ang)])
        s = rng.uniform(1.0, 2.0)
        s1, s3 = c - s * u, c + s * u
        if not (at(rf, win, s1) and at(rf, win, s3) and sim.line_free(rf, sim.xy_cell(win, s1), sim.xy_cell(win, s3))):
            continue
        route = s1[None] + (s3 - s1)[None] * np.linspace(0, 1, int(2 * s / 0.2) + 1)[:, None]
        hidden = lambda p: body_hidden(win, route, p)
        n = np.array([-u[1], u[0]]) * rng.choice([-1, 1])
        pair = None
        for _k in range(25):
            a, b = rng.uniform(0.8, 2.0), rng.uniform(1.0, 4.0)
            pL, pR = c + a * u + b * n, c - a * u + b * n
            if at(pf, win, pL) and at(pf, win, pR) and hidden(pL) and hidden(pR):
                pair = (pL, pR, a, b)
                break
        if pair is None:
            continue
        pL, pR = pair[0], pair[1]
        d_c = np.linalg.norm(tcells - c, axis=1)
        far = (np.linalg.norm(tcells - s1, axis=1) > 1.0) & (np.linalg.norm(tcells - s3, axis=1) > 1.0) & \
              (np.linalg.norm(tcells - pL, axis=1) > 1.0) & (np.linalg.norm(tcells - pR, axis=1) > 1.0)
        idx = rng.permutation(np.flatnonzero(far & (d_c > 1.5) & (d_c < 6.0)))[:200]
        robot_side = [tcells[i] for i in idx if not wall_between(win, tcells[i], c)]
        human_side = [tcells[i] for i in idx if wall_between(win, tcells[i], c)
                      and not wall_between(win, tcells[i], pL) and not wall_between(win, tcells[i], pR)]
        if not robot_side or not human_side:
            continue
        to = frame(c, u)
        near = pcells[np.linalg.norm(pcells - c, axis=1) < 5.0]
        real = []
        for i in rng.permutation(len(near))[:300]:
            p = near[i]
            if abs(to(p)[0]) >= 0.3 and hidden(p):
                real.append(p)
            if len(real) == 2 * REALISTIC:
                break
        if len(real) < 2 * REALISTIC:
            continue
        r = lambda v: [round(float(x), 3) for x in v]
        return dict(c=r(c), u=r(u), spacing=round(float(s), 3), stops=[r(s1), r(c), r(s3)], n=r(n),
                    pL=r(pL), pR=r(pR), a=round(float(pair[2]), 3), b=round(float(pair[3]), 3),
                    tx={"robot_side": r(robot_side[0]), "human_side": r(human_side[0])},
                    realistic=[r(p) for p in real])
    return None


def plan(args):
    rng = np.random.default_rng(20261213)
    rooms = {"dev": [], "test": []}
    want = {"dev": 24, "test": 12}
    for role, areas in (("dev", DEV_AREAS), ("test", TEST_AREAS)):
        k = 0
        while len(rooms[role]) < want[role] and k < 4000:
            area = areas[k % len(areas)]
            k += 1
            side = 7.0 if rng.random() < 0.5 else 10.0
            d = np.load(sim.AREA_DIR / f"{area}.npz")
            lo = np.asarray(d["origin"], float)
            hi = lo + np.array(d["occ"].shape[::-1]) * float(d["res"])
            cc = rng.uniform(lo + side / 2, hi - side / 2)
            box = [round(float(v), 2) for v in (cc[0] - side / 2, cc[1] - side / 2, cc[0] + side / 2, cc[1] + side / 2)]
            if any(r["area"] == area and np.hypot(r["window"][0] - box[0], r["window"][1] - box[1]) < side * 0.6
                   for r in rooms[role]):
                continue
            win = sim.load_window(area, box)
            try:
                if not 0.03 <= float(win.wall[1:-1, 1:-1].mean()) <= 0.35:
                    continue
                p = plan_room(win, rng)
            except ValueError:
                continue
            if p is None:
                continue
            name = f"{role}_{len(rooms[role]):02d}"
            rooms[role].append(dict(name=name, area=area, window=box, wall_material=str(rng.choice(MATERIALS)),
                                    seed=int(rng.integers(1 << 30)), **p))
            print(name, area, box, "spacing", p["spacing"], "a", p["a"], "b", p["b"], flush=True)
    PLAN.parent.mkdir(parents=True, exist_ok=True)
    PLAN.write_text(json.dumps(rooms, indent=1) + "\n")
    print("saved", PLAN, {k: len(v) for k, v in rooms.items()})


def scenarios(room):
    """Every scenario of a room: (kind, tx_key, person xy or None, label or None, rep)."""
    c, u = np.array(room["c"]), np.array(room["u"])
    to = frame(c, u)
    out = []
    for tk in ("robot_side", "human_side"):
        for rep in range(REPS):
            for p in (room["pR"], room["pL"]):
                out.append(dict(kind="matched", tx_key=tk, person=p, label=int(to(p)[0] > 0), rep=rep))
        for j in range(REALISTIC):
            p = room["realistic"][(0 if tk == "robot_side" else REALISTIC) + j]
            out.append(dict(kind="realistic", tx_key=tk, person=p, label=int(to(p)[0] > 0), rep=j))
        for rep in range(EMPTY_REPS):
            out.append(dict(kind="empty", tx_key=tk, person=None, label=None, rep=rep))
    return out


# =========================================================================== rendering
def route_scans(win, room, rng):
    """LiDAR scans along s1 -> c -> s3 (heading = travel direction), with the stop each one belongs to."""
    s1, c, s3 = (np.array(x) for x in room["stops"])
    u = np.array(room["u"])
    heading = float(np.arctan2(u[1], u[0]))
    poses, stop_of = [], []
    for k, (a, b) in enumerate(((s1, s1), (s1, c), (c, c), (c, s3), (s3, s3))):
        n = 6 if np.allclose(a, b) else max(2, int(np.linalg.norm(b - a) / 0.2))
        for t in np.linspace(0, 1, n):
            poses.append([*(a + (b - a) * t), heading])
            stop_of.append(k // 2 + (k % 2))           # scans up to and including stop index 0, 1, 2
    poses = np.array(poses)
    scans = [sim.lidar_scan(win, p, rng=rng) for p in poses]
    return poses, np.array([s[0] for s in scans]), np.array([s[1] for s in scans]), np.array(stop_of)


def person_seen(win, poses, p):
    """Did any route scan hit the person (0.2 m body at LiDAR height)?"""
    for pose in poses:
        _a, _r, lab = sim.lidar_scan(win, pose, bodies=[(np.asarray(p, float), sim.HUMAN_LIDAR_RADIUS, 0)],
                                     rng=np.random.default_rng(0), return_hits=True)
        if (lab == 0).any():
            return True
    return False


def render_room(room, rays=200000, only=None):
    from simulation.robot_testing import sionna_robot_experiment as rt
    out = OUT_DIR / f"{room['name']}.npz"
    if out.is_file() and only is None:
        return room["name"], "exists"
    t0 = perf_counter()
    win = sim.load_window(room["area"], room["window"])
    walls, furniture = sim.scene_boxes(win)
    rng = np.random.default_rng(room["seed"])
    poses, ang, dist, stop_of = route_scans(win, room, rng)
    scen = scenarios(room)
    if only is not None:
        scen = scen[:only]
    csi = np.zeros((len(scen), len(OBS_T0), OBS_N, sim.SUBCARRIERS), np.float32)
    solver = rt.PathSolver(deterministic=True)
    freqs = rt.subcarrier_frequencies(sim.SUBCARRIERS, sim.SPACING_HZ)
    stops = [np.array(s) for s in room["stops"]]
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="spatial_", dir=OUT_DIR) as mesh_dir:
        scene, movers = sim.build_scene(rt, Path(mesh_dir), win, walls, furniture, with_human=1,
                                        wall_material=room["wall_material"])
        tx = rt.Transmitter(name="tx", position=[0.0, 0.0, sim.TX_HEIGHT])
        rx = rt.Receiver(name="rx", position=[float(stops[1][0]), float(stops[1][1]), sim.RX_HEIGHT])
        scene.add(tx)
        scene.add(rx)
        body, zb = movers[sim.human_names(1)[0]]
        robot, zr = movers["robot"]
        far = win.origin + win.size / 2 + np.array([sim.AWAY, 0.0])
        for i, sc in enumerate(scen):
            srng = np.random.default_rng([room["seed"], i])
            txy = room["tx"][sc["tx_key"]]
            tx.position = [float(txy[0]), float(txy[1]), sim.TX_HEIGHT]
            base = None
            if sc["person"] is not None:
                base = np.array(sc["person"], float)
                for _ in range(20):                              # +-0.15 m jitter that keeps the person hidden
                    cand = base + srng.uniform(-0.15, 0.15, 2)
                    if all(not sim.line_of_sight(win, q, cand) for q in stops) and not win.occupied(cand[None])[0]:
                        base = cand
                        break
                sc["person_used"] = [float(v) for v in base]
                sc["lidar_saw_person"] = person_seen(win, poses, base)
                micro = sim.micro_motion(60 * FS, srng, 1.0 / FS)
            for o, (t_start, st) in enumerate(zip(OBS_T0, OBS_STOP)):
                p = stops[st]
                robot.position = [float(p[0]), float(p[1]), zr]
                rx.position = [float(p[0]), float(p[1]), sim.RX_HEIGHT]
                for j in range(0, OBS_N, 50):
                    if base is None:
                        body.position = [float(far[0]), float(far[1]), zb]
                        body.velocity = [0.0, 0.0, 0.0]
                    else:
                        k = t_start * FS + j
                        h = base + micro[k]
                        v = (micro[k + 10] - micro[k]) / 0.1    # as the mission generator (same CSI method)
                        body.position = [float(h[0]), float(h[1]), zb]
                        body.velocity = [float(v[0]), float(v[1]), 0.0]
                    paths = solver(scene=scene, max_depth=5, samples_per_src=rays, los=True, specular_reflection=True,
                                   diffuse_reflection=False, refraction=True, seed=1)
                    cfr = paths.cfr(frequencies=freqs, sampling_frequency=FS, num_time_steps=50, out_type="numpy")
                    csi[i, o, j:j + 50] = np.abs(cfr[0, 0, 0, 0])
                amp = csi[i, o]
                csi[i, o] = np.abs(amp + srng.normal(0, 0.02 * float(amp.mean()), amp.shape))
            print(f"  {room['name']} scenario {i + 1}/{len(scen)} ({perf_counter() - t0:.0f}s)", flush=True)
    target = out if only is None else OUT_DIR / f"smoke_{room['name']}.npz"
    np.savez_compressed(target, csi=csi, meta=json.dumps(dict(room=room, scenarios=scen)), poses=poses,
                        angles=ang, dists=dist, stop_of=stop_of)
    return room["name"], f"ok ({perf_counter() - t0:.0f}s)"


def render(args):
    rooms = json.loads(PLAN.read_text())
    role, rng_s = args.rooms.split(":")
    a, b = (int(x) for x in rng_s.split("-"))
    todo = [r for r in rooms[role][a:b + 1] if not (OUT_DIR / f"{r['name']}.npz").is_file()]
    if args.procs > 1:                                       # one subprocess per room, `procs` at a time
        from concurrent.futures import ThreadPoolExecutor

        def one(r):
            log = OUT_DIR / f"{r['name']}.log"
            with open(log, "w") as f:
                p = subprocess.run([sys.executable, __file__, "render", "--rooms", f"{role}:{rooms[role].index(r)}-"
                                    f"{rooms[role].index(r)}", "--procs", "1"], cwd=ROOT, stdout=f, stderr=subprocess.STDOUT)
            return r["name"], "ok" if p.returncode == 0 else f"FAILED ({log})"
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        with ThreadPoolExecutor(args.procs) as ex:
            for name, st in ex.map(one, todo):
                print(name, st, flush=True)
    else:
        for r in todo:
            print(*render_room(r), flush=True)
    print("RENDER_DONE", flush=True)


# =========================================================================== features
def obs_features(amp):
    """Handcrafted reference-free features of one 10 s observation [1000, 52]: shape, variation, three bands
    (models/side_feasibility.csi_features) + subcarrier-correlation structure."""
    from models.side_feasibility import csi_features
    f = csi_features(amp, FS)
    x = amp / (amp.mean(0) + 1e-6) - 1.0
    cc = np.corrcoef(x.T)
    cc = np.nan_to_num(cc)
    ev = np.sort(np.linalg.eigvalsh(cc))[::-1]
    ev = ev / max(ev.sum(), 1e-9)
    off = np.abs(cc[~np.eye(len(cc), dtype=bool)])
    return np.r_[f, ev[:5], off.mean()].astype(np.float32)


def online_map_features(room, ang, dist, poses, stop_of, upto=2):
    """Online LiDAR map from the route scans (no prior map): free / occupied / unknown area per quadrant of the
    route frame, within 3 m and 6 m of c."""
    res = 0.1
    c, u = np.array(room["c"]), np.array(room["u"])
    to = frame(c, u)
    n = int(14 / res)
    free = np.zeros((n, n), np.int32)
    hit = np.zeros((n, n), np.int32)
    steps = np.arange(0.12, 12.0, res * 0.8)

    def idx(pts):
        q = to(pts)
        i, j = ((q[:, 1] + 7) / res).astype(int), ((q[:, 0] + 7) / res).astype(int)
        ok = (i >= 0) & (i < n) & (j >= 0) & (j < n)
        return i[ok], j[ok]
    for k in np.flatnonzero(stop_of <= upto):
        x, y, hd = poses[k]
        rays = hd + np.radians(360.0 - ang[k])
        r = dist[k] / 1000.0
        m = steps[:, None] < r[None]
        px = (x + steps[:, None] * np.cos(rays)[None])[m]
        py = (y + steps[:, None] * np.sin(rays)[None])[m]
        np.add.at(free, idx(np.c_[px, py]), 1)
        e = r < 11.9
        np.add.at(hit, idx(np.c_[x + r[e] * np.cos(rays[e]), y + r[e] * np.sin(rays[e])]), 1)
    occ = (hit >= 2) & (hit * 3 >= free)
    fr = (free > 0) & ~occ
    unk = ~fr & ~occ
    X, Y = np.meshgrid((np.arange(n) + 0.5) * res - 7, (np.arange(n) + 0.5) * res - 7)
    rr = np.hypot(X, Y)
    out = []
    for rad in (3.0, 6.0):
        for qx in (X > 0, X < 0):
            for qy in (Y > 0, Y < 0):
                m = (rr <= rad) & qx & qy
                out += [(fr & m).sum(), (occ & m).sum(), (unk & m).sum()]
    out = np.asarray(out, np.float32) * res * res
    half = len(out) // 2
    return np.r_[out, out[:6] - out[6:12], out[half:half + 6] - out[half + 6:half + 12]].astype(np.float32)


def features(args):
    import torch  # noqa: F401  (frozen v4 embeddings)

    from models.csi_presence_free import ReferenceFreeCSI
    net = ReferenceFreeCSI(ROOT / "slam_out/csi_presence_free_v4.pt")
    rows = []
    files = sorted(OUT_DIR.glob("dev_*.npz")) + sorted(OUT_DIR.glob("test_*.npz"))
    for f in files:
        d = np.load(f, allow_pickle=True)
        meta = json.loads(str(d["meta"]))
        room = meta["room"]
        c, u = np.array(room["c"]), np.array(room["u"])
        to = frame(c, u)
        omap = online_map_features(room, d["angles"], d["dists"], d["poses"], d["stop_of"])
        stops = [np.array(s) for s in room["stops"]]
        for i, sc in enumerate(meta["scenarios"]):
            txy = np.array(room["tx"][sc["tx_key"]])
            geo = np.r_[to(txy), np.linalg.norm(txy - c), room["spacing"]].astype(np.float32)
            hand = [obs_features(d["csi"][i, o]) for o in range(len(OBS_T0))]
            wins = np.stack([d["csi"][i, o, s:s + 400] for o in range(len(OBS_T0)) for s in (0, 200, 400, 600)])
            p, feat = net.batch(list(wins))
            emb = [np.r_[p[4 * o:4 * o + 4].mean(), feat[4 * o:4 * o + 4].mean(0)].astype(np.float32)
                   for o in range(len(OBS_T0))]
            det = None
            if sc["person"] is not None:
                pu = np.array(sc.get("person_used", sc["person"]))
                det = np.array([np.linalg.norm(txy - pu) + np.linalg.norm(pu - s) - np.linalg.norm(txy - s)
                                for s in stops], np.float32)
            rows.append(dict(room=room["name"], role=room["name"].split("_")[0], kind=sc["kind"], tx_key=sc["tx_key"],
                             label=sc["label"], rep=sc["rep"], geo=geo, map=omap, hand=hand, emb=emb, det=det,
                             p_obs=[float(e[0]) for e in emb], seen=sc.get("lidar_saw_person")))
        print(f.name, len(meta["scenarios"]), flush=True)
    with open(OUT_DIR / "features.pkl", "wb") as fh:
        pickle.dump(rows, fh)
    print("saved", OUT_DIR / "features.pkl", len(rows), flush=True)


# =========================================================================== evaluation
def config_X(r, cfg, ft, shuffled=None):
    f = r[ft]
    A = np.r_[r["geo"], r["map"]]
    E_part = lambda a, b, c: np.r_[f[a], f[b], f[c], f[c] - f[a]]
    if cfg == "A":
        return A
    if cfg == "B":
        return np.r_[A, shuffled]
    if cfg == "C":
        return np.r_[A, f[1]]
    if cfg == "D":
        return np.r_[A, E_part(3, 1, 4)]
    if cfg == "E":
        return np.r_[A, E_part(0, 1, 2)]
    if cfg == "F":
        return np.r_[A, r["det"]]
    if cfg == "G":
        return np.r_[r["geo"], E_part(0, 1, 2)]
    raise KeyError(cfg)


def classifiers():
    from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.neural_network import MLPClassifier
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    return {"logistic": lambda: make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=2000)),
            "boosting": lambda: HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, max_depth=3, random_state=0),
            "forest": lambda: RandomForestClassifier(n_estimators=300, min_samples_leaf=3, random_state=0, n_jobs=2),
            "mlp": lambda: make_pipeline(StandardScaler(), MLPClassifier((32,), alpha=1e-2, max_iter=2000, random_state=0))}


def matrices(rows, cfg, ft, rng):
    sh = None
    if cfg == "B":                                         # Wi-Fi rows shuffled between scenarios
        allc = np.stack([np.r_[r[ft][1]] for r in rows])
        sh = allc[rng.permutation(len(rows))]
    X = np.stack([config_X(r, cfg, ft, None if sh is None else sh[i]) for i, r in enumerate(rows)])
    return X, np.array([r["label"] for r in rows])


def balanced_acc(y, p):
    return 0.5 * (np.mean(p[y == 1] == 1) + np.mean(p[y == 0] == 0))


CONFIGS = ("A", "B", "C", "D", "E", "F", "G")


def evaluate(args):
    with open(OUT_DIR / "features.pkl", "rb") as fh:
        rows = pickle.load(fh)
    seen = [r for r in rows if r["seen"]]
    rows = [r for r in rows if not r["seen"]]                # the LiDAR must never have seen the person
    rng = np.random.default_rng(0)
    zoo = classifiers()
    res = dict(rule="slam_out/spatial/rule.txt", dropped_lidar_saw_person=len(seen), dev={}, choice={})
    dev = [r for r in rows if r["role"] == "dev" and r["kind"] != "empty"]
    for kind in ("matched", "realistic"):
        R = [r for r in dev if r["kind"] == kind]
        rooms = np.array([r["room"] for r in R])
        res["dev"][kind] = {}
        for cfg in CONFIGS:
            for ft in ("hand", "emb"):
                if cfg in ("A", "F") and ft == "emb":
                    continue
                X, y = matrices(R, cfg, ft, rng)
                for cn, mk in zoo.items():
                    pred = np.zeros(len(y), int)
                    for room in np.unique(rooms):               # leave one room out
                        te = rooms == room
                        m = mk().fit(X[~te], y[~te])
                        pred[te] = m.predict(X[te])
                    acc = balanced_acc(y, pred)
                    per_room = [float(np.mean(pred[rooms == q] == y[rooms == q])) for q in np.unique(rooms)]
                    res["dev"][kind][f"{cfg}|{ft}|{cn}"] = dict(acc=round(float(acc), 4),
                                                                rooms_above_50=int(sum(v > 0.5 for v in per_room)))
                    print(kind, cfg, ft, cn, round(float(acc), 3), flush=True)
    for cfg in CONFIGS:                                      # choice per configuration: dev matched accuracy only
        cand = {k: v["acc"] for k, v in res["dev"]["matched"].items() if k.startswith(cfg + "|")}
        res["choice"][cfg] = max(cand, key=cand.get)
    res["presence_check"] = presence_check([r for r in rows if r["role"] == "dev"])
    out = ROOT / "slam_out/spatial/dev.json"
    if args.final:
        res["final"] = final(rows, res["choice"], zoo, rng)
        out = ROOT / "slam_out/spatial/final.json"
    out.write_text(json.dumps(res, indent=1) + "\n")
    print("choice:", json.dumps(res["choice"]))
    if args.final:
        print(json.dumps(res["final"]["verdict"], indent=1))
    print("saved", out)


def presence_check(rows):
    """Empty scenarios: frozen v4 P(person) at c (10 s) and averaged over 3 observations, empty vs hidden person."""
    from sklearn.metrics import roc_auc_score
    y = np.array([r["kind"] != "empty" for r in rows])
    one = np.array([r["p_obs"][1] for r in rows])
    three = np.array([np.mean([r["p_obs"][k] for k in (0, 1, 2)]) for r in rows])
    if y.all() or not y.any():
        return None
    return dict(n_empty=int((~y).sum()), n_person=int(y.sum()), auc_one_obs=round(float(roc_auc_score(y, one)), 4),
                auc_three_stops=round(float(roc_auc_score(y, three)), 4))


def final(rows, choice, zoo, rng):
    out = {}
    for kind in ("matched", "realistic"):
        tr = [r for r in rows if r["role"] == "dev" and r["kind"] == kind]
        te = [r for r in rows if r["role"] == "test" and r["kind"] == kind]
        rooms = np.array([r["room"] for r in te])
        preds = {}
        for cfg, key in choice.items():
            _c, ft, cn = key.split("|")
            Xtr, ytr = matrices(tr, cfg, ft, rng)
            Xte, yte = matrices(te, cfg, ft, rng)
            preds[cfg] = zoo[cn]().fit(Xtr, ytr).predict(Xte) == yte
        uq = np.unique(rooms)
        boots = [rng.choice(uq, len(uq)) for _ in range(2000)]
        ix = {q: np.flatnonzero(rooms == q) for q in uq}

        def ci(a, b=None):
            v = []
            for s in boots:
                m = np.concatenate([ix[q] for q in s])
                v.append(preds[a][m].mean() - (preds[b][m].mean() if b else 0.0))
            return [round(float(np.quantile(v, 0.025)), 4), round(float(np.quantile(v, 0.975)), 4)]
        ytest = np.array([r["label"] for r in te])
        o = dict(test_rooms=len(uq), samples=len(te), left_share=round(float(ytest.mean()), 3),
                 accuracy={c: dict(acc=round(float(0.5 * (preds[c][ytest == 1].mean() + preds[c][ytest == 0].mean())), 4),
                                   ci95=ci(c)) for c in preds},
                 diff={f"E-{b}": dict(d=round(float(preds["E"].mean() - preds[b].mean()), 4), ci95=ci("E", b))
                       for b in ("A", "B", "D")},
                 rooms_E_beats_D=int(sum(preds["E"][ix[q]].mean() > preds["D"][ix[q]].mean() for q in uq)))
        out[kind] = o
    m = out["matched"]
    accE, ciE = m["accuracy"]["E"]["acc"], m["accuracy"]["E"]["ci95"]
    cond = [accE >= 0.70, m["diff"]["E-A"]["d"] >= 0.10 and m["diff"]["E-B"]["d"] >= 0.10, m["diff"]["E-D"]["d"] >= 0.05,
            m["rooms_E_beats_D"] > m["test_rooms"] / 2, ciE[0] > 0.5]
    if m["test_rooms"] < 6:
        verdict = "INCONCLUSIVE"
    elif all(cond):
        verdict = "PASS"
    elif ciE[1] < 0.70 or m["diff"]["E-D"]["ci95"][1] < 0.05:
        verdict = "FAIL"
    elif cond[4]:
        verdict = "PARTIAL"
    else:
        verdict = "INCONCLUSIVE"
    out["verdict"] = dict(verdict=verdict, conditions=dict(zip(["E>=70%", "E-A,E-B>=10", "E-D>=5", "E beats D in most rooms",
                                                                "E interval above 50%"], [bool(c) for c in cond])))
    return out


def smoke(args):
    """Tiny end-to-end check (GPU; the CPU/LLVM backend fails on this Windows machine): render 2 scenarios of the
    first planned room with few rays and compute their features."""
    rooms = json.loads(PLAN.read_text())
    room = rooms["dev"][0]
    print(render_room(room, rays=20000, only=2), flush=True)
    d = np.load(OUT_DIR / f"smoke_{room['name']}.npz", allow_pickle=True)
    meta = json.loads(str(d["meta"]))
    print("csi", d["csi"].shape, "mean amp", d["csi"].mean().round(4), "obs std/mean",
          float((d["csi"][0, 1].std(0) / d["csi"][0, 1].mean(0)).mean()).__round__(4))
    print("scenario", meta["scenarios"][0])
    print("features", obs_features(d["csi"][0, 1]).shape,
          online_map_features(room, d["angles"], d["dists"], d["poses"], d["stop_of"]).shape)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=("plan", "render", "features", "evaluate", "smoke"))
    ap.add_argument("--rooms", default="dev:0-11")
    ap.add_argument("--procs", type=int, default=1)
    ap.add_argument("--final", action="store_true")
    args = ap.parse_args()
    os.chdir(ROOT)
    {"plan": plan, "render": render, "features": features, "evaluate": evaluate, "smoke": smoke}[args.mode](args)


if __name__ == "__main__":
    main()
