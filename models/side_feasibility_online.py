"""Task 2 (13 Dec 2026): is the 76.6% "map only" left/right result reachable without prior knowledge?

models/side_feasibility.py computed its map features from the simulator's COMPLETE floor / wall geometry (the whole
building, including rooms the robot never saw): a diagnostic upper bound, not something a robot entering an unknown
building has. Here the same features are rebuilt from an ONLINE map: only the patrol LiDAR scans recorded up to the
end of the current stop (no future scans, no mapping run, no ground-truth occupancy); unexplored cells are unknown.
Poses are the simulator's true poses (SLAM drift is ignored: still slightly optimistic).

Online map features per side of the Tx -> robot line, within 3 m and 6 m of the robot: observed free, observed
occupied, unknown, and free-but-not-visible-now (seen earlier, not in this stop's scans) area.

    python -m models.side_feasibility_online features  -> D:/kiroshi_cache/side_feasibility_online.pkl
    python -m models.side_feasibility_online test      -> slam_out/feasibility/result_online.json
"""
from __future__ import annotations

import glob
import json
import os
import pickle
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

STORE = Path("D:/kiroshi_cache/side_feasibility_online.pkl")
OUT = Path("slam_out/feasibility/result_online.json")
RES, STEP_SCANS = 0.1, 2


def online_maps(d):
    """For every patrol stop: (free_count, hit_count, free_now) grids at RES from the patrol scans up to the stop's
    end; free_now = cells crossed by beams during the stop itself."""
    origin = np.asarray(d["origin"], float)
    h0, w0 = d["occ"].shape
    H, W = int(np.ceil(h0 * float(d["res"]) / RES)), int(np.ceil(w0 * float(d["res"]) / RES))
    times, pose = d["patrol_times"], d["patrol_pose"]
    ang, dist = d["patrol_angles"], d["patrol_dists"] / 1000.0
    stops = d["stops_patrol"]
    steps = np.arange(0.12, 12.0, RES * 0.8)
    free = np.zeros(H * W, np.int32)
    hit = np.zeros(H * W, np.int32)
    out, k_next = [], 0
    order = np.argsort(stops[:, 1])
    snaps = {}

    def cells(px, py):
        j, i = ((px - origin[0]) / RES).astype(int), ((py - origin[1]) / RES).astype(int)
        ok = (i >= 0) & (i < H) & (j >= 0) & (j < W)
        return i[ok] * W + j[ok]

    def add_scan(s, now=None):
        x, y, hd = pose[s]
        rays = hd + np.radians(360.0 - ang[s])
        r = dist[s]
        m = steps[:, None] < r[None]
        px = x + steps[:, None] * np.cos(rays)[None]
        py = y + steps[:, None] * np.sin(rays)[None]
        fc = cells(px[m], py[m])
        np.add.at(free, fc, 1)
        e = r < 11.9
        hc = cells(x + r[e] * np.cos(rays[e]), y + r[e] * np.sin(rays[e]))
        np.add.at(hit, hc, 1)
        if now is not None:
            now[fc] = True

    s = 0
    for k in order:
        t_a, t_b = stops[k, 0], stops[k, 1]
        while s < len(times) and times[s] < t_a:
            if s % STEP_SCANS == 0:
                add_scan(s)
            s += 1
        now = np.zeros(H * W, bool)
        s2 = s
        while s2 < len(times) and times[s2] <= t_b:
            add_scan(s2, now)
            s2 += 1
        # scans during the stop are part of the map at decision time; the loop above continues from s2
        s = s2
        snaps[int(k)] = (free.copy().reshape(H, W), hit.copy().reshape(H, W), now.reshape(H, W))
    return snaps, origin, (H, W)


def online_features(tx, rx, snap, origin, shape):
    free_c, hit_c, now = snap
    occ = (hit_c >= 2) & (hit_c * 3 >= free_c)
    free = (free_c > 0) & ~occ
    unknown = ~free & ~occ
    hidden_free = free & ~now
    H, W = shape
    X, Y = np.meshgrid(origin[0] + (np.arange(W) + 0.5) * RES, origin[1] + (np.arange(H) + 0.5) * RES)
    u = (rx - tx) / max(np.linalg.norm(rx - tx), 1e-6)
    side = u[0] * (Y - tx[1]) - u[1] * (X - tx[0])
    r = np.hypot(X - rx[0], Y - rx[1])
    out = []
    for rad in (3.0, 6.0):
        near = r <= rad
        for sd in (side > 0, side < 0):
            m = near & sd
            out += [float((free & m).sum()), float((occ & m).sum()), float((unknown & m).sum()),
                    float((hidden_free & m).sum())]
    out = np.asarray(out) * RES * RES
    return np.r_[out, out[0:4] - out[4:8], out[8:12] - out[12:16]].astype(np.float32)


def mission(path):
    name = Path(path).stem
    try:
        d = np.load(path, allow_pickle=True)
        if "sense_csi" not in d.files or ("n_people" in d.files and int(d["n_people"]) != 1):
            return name, {}
        snaps, origin, shape = online_maps(d)
        tx = np.asarray(d["tx"], float)[:2]
        return name, {k: online_features(tx, np.asarray(d["stop_patrol_pose"][k], float)[:2], snaps[k], origin, shape)
                      for k in snaps}
    except Exception as e:                                   # noqa: BLE001
        return name, f"skipped: {e}"


def features():
    files = sorted(glob.glob("datasets/robot_rx/*.npz"))
    out = {}
    with ProcessPoolExecutor(2) as ex:
        for name, f in ex.map(mission, files, chunksize=4):
            if isinstance(f, str):
                print(name, f, flush=True)
            else:
                out[name] = f
    with open(STORE, "wb") as fh:
        pickle.dump(out, fh)
    print("saved", STORE, len(out), "missions", flush=True)


def test():
    from sklearn.ensemble import HistGradientBoostingClassifier

    from models.side_feasibility import STORE as BASE, build
    with open(BASE, "rb") as fh:
        data = pickle.load(fh)
    with open(STORE, "rb") as fh:
        online = pickle.load(fh)
    for x in data:
        x["online"] = online.get(x["mission"], {}).get(x["stop"])
    data = [x for x in data if x["online"] is not None]
    rows = build(data)
    # build() drops the stop index; recover the online features in the same order
    rows2, i = [], 0
    for x in data:
        if x["present"] and x["clean"]:
            r = rows[i]
            r["O"] = np.r_[x["link"], x["online"]].astype(np.float32)
            rows2.append(r)
            i += 1
    rows = rows2
    rng = np.random.default_rng(0)
    tr = [r for r in rows if r["role"] == "train"]
    te = [r for r in rows if r["role"] == "test"]
    ytr, yte = np.array([r["y"] for r in tr]), np.array([r["y"] for r in te])
    hid = np.array([r["hidden"] for r in te])
    mis = np.array([r["mission"] for r in te])
    perm_tr, perm_te = rng.permutation(len(tr)), rng.permutation(len(te))
    sets = {
        "A_full full simulator geometry (upper bound)": lambda rs, p: np.stack([r["A"] for r in rs]),
        "A_online online LiDAR map only": lambda rs, p: np.stack([r["O"] for r in rs]),
        "B_online online map + shuffled Wi-Fi": lambda rs, p: np.c_[np.stack([r["O"] for r in rs]),
                                                                    np.stack([r["C_csi"] for r in rs])[p]],
        "C_online online map + Wi-Fi": lambda rs, p: np.c_[np.stack([r["O"] for r in rs]), np.stack([r["C_csi"] for r in rs])],
        "geometry only (link length)": lambda rs, p: np.stack([r["A"][:1] for r in rs]),
    }
    preds = {}
    for name, fn in sets.items():
        clf = HistGradientBoostingClassifier(max_iter=400, learning_rate=0.05, early_stopping=True,
                                             validation_fraction=0.15, random_state=0)
        clf.fit(fn(tr, perm_tr), ytr)
        preds[name] = clf.predict(fn(te, perm_te)) == yte
        print(f"{name:48s} all {preds[name].mean():.3f}  hidden {preds[name][hid].mean():.3f}", flush=True)
    um = np.unique(mis[hid])
    boots = [rng.choice(um, len(um)) for _ in range(1000)]
    idx = {m: np.flatnonzero((mis == m) & hid) for m in um}

    def ci(name, base=None):
        vals = []
        for b in boots:
            m = np.concatenate([idx[x] for x in b])
            v = preds[name][m].mean() - (preds[base][m].mean() if base else 0)
            vals.append(v)
        return [round(float(np.quantile(vals, 0.025)), 4), round(float(np.quantile(vals, 0.975)), 4)]
    res = dict(note=__doc__.split("\n\n")[1], train_stops=len(tr), test_stops=len(te), test_hidden=int(hid.sum()),
               test_missions=len(np.unique(mis)),
               accuracy_hidden={k: dict(acc=round(float(v[hid].mean()), 4), ci95=ci(k)) for k, v in preds.items()},
               differences_hidden={
                   "full - online": dict(diff=round(float(preds[list(sets)[0]][hid].mean() - preds[list(sets)[1]][hid].mean()), 4),
                                         ci95=ci(list(sets)[0], list(sets)[1])),
                   "C_online - B_online": dict(diff=round(float(preds[list(sets)[3]][hid].mean() - preds[list(sets)[2]][hid].mean()), 4),
                                               ci95=ci(list(sets)[3], list(sets)[2]))})
    OUT.write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    os.chdir(Path(__file__).resolve().parents[1])
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    {"features": features, "test": test}[sys.argv[1]]()
