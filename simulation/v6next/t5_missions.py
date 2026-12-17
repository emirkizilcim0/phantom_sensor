"""Transfer 05: time-ordered hidden-person missions (CPU, simulator geometry used only to GENERATE data).
Person: at a cached screened site during each 10 s listen; may walk between listens along a collision-free
geodesic (floor eroded by 0.35 m) whose every point is hidden from every scheduled 5.5 Hz LiDAR scan
(0.32 m body circle) and whose length <= 1.0 m/s x gap. Site sequences: Metropolis-Hastings walk reversible
w.r.t. the uniform distribution, generated backwards from a stratified final site (uniform marginal per stop).
    python simulation/v6next/t5_missions.py   -> transfer_05/run/missions_{train,val,test}.npz, missions_audit.json"""
import json
import sys
from pathlib import Path
from multiprocessing import Pool

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "simulation"), str(ROOT / "simulation/robot_testing"), str(ROOT / "simulation/v6next")]
import gpua_plan as gp  # noqa: E402

BASE = ROOT / "slam_out/v6_next"
OUT = BASE / "transfer_05"
RUN = OUT / "run"
VMAX, RADIUS, ERODE, STEP = 1.0, 0.32, 0.35, 0.05
P_MOVE = 0.7
DRAWS = dict(train=(2, 271501), val=(3, 435501), test=(1, 810501))   # draws per (site, motion, kind); seeds
MODES = 4


def sources():
    """name -> (area_dir, plan window, area, stops_world, frame u, route stops, windows) for every T5 room."""
    t2 = json.loads((BASE / "transfer_02/manifest.json").read_text())["rooms"]
    plans = {**gp.load_rooms(), **json.loads((BASE / "transfer_02/plan_new.json").read_text())}
    src = {}
    for n, r in t2.items():
        if n in plans:
            src[n] = (str(gp.sim.AREA_DIR), plans[n]["window"], plans[n]["area"], r["stops_world"], r["frame"]["u"], r["routes"]["DIV5"])
    for d in ("transfer_04", "transfer_05"):
        for n, r in json.loads((BASE / d / "rooms.json").read_text()).items():
            src[n] = (str(BASE / d / "buildings"), r["plan"]["window"], r["area"], r["stops_world"], r["frame"]["u"], r["routes"]["DIV5"])
    return src


def geometry(args):
    name, (adir, window, area, stops_world, u, route), sites, windows = args
    gp.sim.AREA_DIR = Path(adir)
    win = gp.sim.load_window(area, window)
    free = gp.free_grid(win)
    xy, wins = gp.timeline([np.asarray(stops_world[s]) for s in route["stops"]], 10., np.asarray(u), win, free)
    assert np.array_equal(np.array(wins)[:, 1:], windows), (name, wins, windows)
    scans = np.unique(xy[np.arange(0, len(xy), 100 / 5.5).astype(int)], axis=0)
    body = gp.sim.erode(win.floor, int(np.ceil(ERODE / win.res)))
    H, W = body.shape
    rr, cc = np.nonzero(body)
    pts = win.origin + (np.stack([cc, rr], 1) + .5) * win.res
    vis = gp.visible(win, scans, pts, RADIUS)                  # hidden mask over every eroded floor cell
    ok = np.zeros_like(body); ok[rr[~vis], cc[~vis]] = True
    idx = -np.ones((H, W), int); idx[ok] = np.arange(ok.sum())
    r2, c2 = np.nonzero(ok)
    rows, cols, wts = [], [], []
    for dr, dc in ((0, 1), (1, 0), (1, 1), (1, -1)):
        a, b = r2 + dr, c2 + dc
        m = (a >= 0) & (a < H) & (b >= 0) & (b < W)
        m[m] &= ok[a[m], b[m]]
        rows.append(idx[r2[m], c2[m]]); cols.append(idx[a[m], b[m]]); wts.append(np.full(m.sum(), win.res * np.hypot(dr, dc)))
    i, j, w = np.concatenate(rows), np.concatenate(cols), np.concatenate(wts)
    G = csr_matrix((np.r_[w, w], (np.r_[i, j], np.r_[j, i])), shape=(ok.sum(),) * 2)
    cell = lambda p: tuple(np.clip(((np.asarray(p) - win.origin) / win.res).astype(int)[::-1], 0, [H - 1, W - 1]))
    node = []
    for p in sites:
        r0, c0 = cell(p)
        if ok[r0, c0]:
            node.append(idx[r0, c0]); continue
        d = np.hypot(r2 - r0, c2 - c0); k = d.argmin()      # site centre snapped to nearest hidden eroded cell
        node.append(int(k) if d[k] <= 2 else -1)
    node = np.array(node)
    good = node >= 0
    D = np.full((len(sites), len(sites)), np.inf)
    P = {}
    if good.any():
        dist, pred = dijkstra(G, indices=node[good], return_predecessors=True)
        for a, ia in enumerate(np.flatnonzero(good)):
            D[ia, good] = dist[a, node[good]]
            P[ia] = pred[a]
    heading = np.zeros((len(sites), len(sites)))
    cpts = win.origin + (np.stack([c2, r2], 1) + .5) * win.res
    for ia, pr in P.items():                                 # heading of the last path segment (arrival direction)
        for ib in np.flatnonzero(np.isfinite(D[ia])):
            if ib == ia:
                continue
            t = node[ib]; s = pr[t]
            back = s
            for _ in range(5):                               # ~0.25 m back along the path
                if back < 0 or pr[back] < 0:
                    break
                back = pr[back]
            v = cpts[t] - cpts[back if back >= 0 else s]
            heading[ia, ib] = np.arctan2(v[1], v[0])
    gaps = (np.array(windows)[1:, 0] - np.array(windows)[:-1, 1]) / 100.
    return name, dict(D=D, heading=heading, gaps=gaps, snapped=int((~good).sum()), hidden_cells=int(ok.sum()), scans=len(scans))


def walk(D, gaps, n_sites, q_final, moving, rng):
    """Backward MH walk (reversible w.r.t. uniform; feasibility symmetric) from the final site."""
    q = [q_final]
    for k in range(len(gaps) - 1, -1, -1):
        reach = lambda i: np.flatnonzero((D[i] <= VMAX * gaps[k]) & (np.arange(n_sites) != i))
        cur = q[-1]
        nb = reach(cur)
        nxt = cur
        if moving and len(nb) and rng.random() < P_MOVE:
            j = rng.choice(nb)
            if rng.random() < min(1.0, len(nb) / max(1, len(reach(j)))):
                nxt = j
        q.append(nxt)
    return np.array(q[::-1])


def build(part, rooms, geo):
    draws, seed = DRAWS[part]
    rng = np.random.default_rng(seed)
    out = dict(room=[], q=[], kind=[], mode=[], yaw=[], snr=[], donor=[], path_len=[], speed=[])
    for ri, r in enumerate(rooms):
        g = geo[r["room"]]
        n = len(r["positions"])
        P = r["positions"]
        for q5 in range(n):
            for m in range(MODES):
                for kind in (0, 1):                         # 0 stationary, 1 walking
                    for _ in range(draws):
                        seq = walk(g["D"], g["gaps"], n, q5, kind == 1, rng) if kind else np.full(5, q5)
                        yaw = np.empty(5); yaw[0] = rng.uniform(0, 2 * np.pi)
                        for k in range(1, 5):
                            if seq[k] != seq[k - 1]:
                                # body yaw is in the WORLD frame (t2_lib.Sim uses world positions and ray directions)
                                yaw[k] = g["heading"][seq[k - 1], seq[k]] + rng.normal(0, np.radians(20))
                            else:
                                yaw[k] = yaw[k - 1]
                        out["room"].append(ri); out["q"].append(seq); out["kind"].append(kind); out["mode"].append(m)
                        out["yaw"].append(yaw % (2 * np.pi)); out["snr"].append(rng.uniform(15, 30))
                        L = np.array([g["D"][seq[k], seq[k + 1]] if seq[k] != seq[k + 1] else 0. for k in range(4)])
                        out["path_len"].append(L); out["speed"].append(L / g["gaps"])
                        out["donor"].append(-1)
    out = {k: np.array(v) for k, v in out.items()}
    # donor trajectory: another mission, same room, motion and kind, final site >= 1 m away
    for i in range(len(out["room"])):
        same = np.flatnonzero((out["room"] == out["room"][i]) & (out["mode"] == out["mode"][i]) & (out["kind"] == out["kind"][i]))
        Pp = rooms[out["room"][i]]["positions"]
        far = same[np.linalg.norm(Pp[out["q"][same, 4]] - Pp[out["q"][i, 4]], axis=1) >= 1.0]
        out["donor"][i] = rng.choice(far) if len(far) else i
    perm = rng.permutation(len(out["room"]))
    return {k: v[perm] for k, v in out.items()}


def main():
    import t4_signal
    RUN.mkdir(exist_ok=True)
    src = sources()
    parts = dict(train=t4_signal.rooms("train"), val=t4_signal.rooms("val"), test=t4_signal.rooms("new"))
    t4_new = {n for n, v in json.loads((BASE / "transfer_04/rooms.json").read_text()).items() if v["part"] == "new"}
    test_names = set(json.loads((OUT / "rooms.json").read_text()))
    # t4_signal.rooms('new') reads the T4 root; T5 test rooms are loaded from the T5 manifest instead
    import t3_data
    parts["test"] = t3_data.rooms_for("new", root=OUT, manifest="rooms.json")
    names = {p: [r["room"] for r in rr] for p, rr in parts.items()}
    assert set(names["test"]) == test_names and not (set(names["train"]) | set(names["val"])) & (test_names | t4_new)
    assert not set(names["train"]) & set(names["val"])
    jobs = [(r["room"], src[r["room"]], r["pos_world"], r["windows"]) for rr in parts.values() for r in rr]
    with Pool(4) as p:
        geo = dict(p.map(geometry, jobs))
    audit = dict(vmax=VMAX, radius=RADIUS, erode=ERODE, p_move=P_MOVE, rooms={})
    for p, rr in parts.items():
        m = build(p, rr, geo)
        np.savez_compressed(RUN / f"missions_{p}.npz", names=np.array(names[p]), **m)
        moved = (np.diff(m["q"], axis=1) != 0)
        audit[p] = dict(missions=int(len(m["room"])), walking=int(m["kind"].sum()), walking_moved_any=float(moved[m["kind"] == 1].any(1).mean()),
                        moves_per_walking_mission=float(moved[m["kind"] == 1].sum(1).mean()),
                        speed_p50=float(np.median(m["speed"][moved])) if moved.any() else 0., speed_max=float(m["speed"].max()),
                        path_len_p50=float(np.median(m["path_len"][moved])) if moved.any() else 0.,
                        final_site_counts_minmax=[int(x) for x in np.unique(np.c_[m["room"], m["q"][:, 4]], axis=0, return_counts=True)[1][[0, -1]]],
                        stop_site_marginal_chi2_max=float(max(chi2_uniform(m, rr, k) for k in range(5))))
        for r in rr:
            g = geo[r["room"]]; n = len(r["positions"]); F = np.isfinite(g["D"]) & ~np.eye(n, dtype=bool)
            audit["rooms"][r["room"]] = dict(part=p, sites=n, snapped_unreachable=g["snapped"], hidden_cells=g["hidden_cells"], scans=g["scans"],
                                             connected_pairs=float(F.mean()), feasible_pairs_by_gap=[float(((g["D"] <= VMAX * t) & F).mean()) for t in g["gaps"]],
                                             rejected_pairs_by_gap=[float((F & (g["D"] > VMAX * t)).mean()) for t in g["gaps"]])
        print(p, audit[p], flush=True)
    (RUN / "missions_audit.json").write_text(json.dumps(audit, indent=1))


def chi2_uniform(m, rooms, k):
    s = 0.
    for ri in np.unique(m["room"]):
        n = len(rooms[ri]["positions"]); c = np.bincount(m["q"][m["room"] == ri, k], minlength=n); e = c.sum() / n
        s = max(s, float(((c - e) ** 2 / e).sum() / n))
    return s


if __name__ == "__main__":
    main()
