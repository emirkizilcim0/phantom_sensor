"""Torch-free validity labels for t5_valid (worker processes stay light). See t5_valid.py."""
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "simulation"), str(ROOT / "simulation/robot_testing"), str(ROOT / "simulation/v6next")]
BASE = ROOT / "slam_out/v6_next"
RUN = BASE / "transfer_05/run"
SHIFT = np.array([2.0, 0.0])


def cells():
    a = (np.arange(24) - 11.5) * .6
    return np.stack(np.meshgrid(a, a, indexing="ij")[::-1], -1).reshape(-1, 2)        # matches t3_search.cells (x, y)


def frame_of(name):
    for d in ("transfer_05", "transfer_04"):
        rr = json.loads((BASE / d / "rooms.json").read_text())
        if name in rr:
            return rr[name]["frame"]
    return json.loads((BASE / "transfer_02/manifest.json").read_text())["rooms"][name]["frame"]


def label_room(args):
    name, src, stops = args
    import gpua_plan as gp
    from familiar_plan import wall_clearance
    adir, window, area, sw, u, route = src
    gp.sim.AREA_DIR = Path(adir)
    win = gp.sim.load_window(area, window); free = gp.free_grid(win)
    xy, wins = gp.timeline([np.asarray(sw[s]) for s in route["stops"]], 10., np.asarray(u), win, free)
    fr = frame_of(name); O, U, V = np.asarray(fr["origin"]), np.asarray(fr["u"]), np.asarray(fr["v"])
    scan_k = np.arange(0, len(xy), 100 / 5.5).astype(int)
    C = cells(); out = np.zeros((5, len(C)), np.uint8)
    for k in range(5):
        dx = int(round(stops[min(k, 2), 0] / .15)) * .15
        p = C + [dx, 0] + SHIFT
        w = O + p[:, :1] * U + p[:, 1:] * V
        a, b = np.floor((w - win.origin) / win.res).astype(int).T
        h, wd = win.floor.shape
        floor = (a >= 0) & (a < wd) & (b >= 0) & (b < h) & win.floor[b.clip(0, h - 1), a.clip(0, wd - 1)].astype(bool)
        ok = floor.copy()
        ok[ok] = [wall_clearance(win, q) for q in w[ok]]
        k1 = wins[k][2]
        poses = np.unique(xy[scan_k[scan_k < k1]], axis=0)
        if ok.any():
            seen = gp.visible(win, poses, w[ok], .32)
            ok[np.flatnonzero(ok)[seen]] = False
        out[k] = ok
    return name, out


def labels():
    import t5_missions as MS
    src = MS.sources()
    jobs = []
    for part in ("train", "val", "test"):
        P = dict(np.load(RUN / f"props_{part}.npz"))
        jobs += [(n, src[n], P["stops"][i]) for i, n in enumerate(P["names"])]
    with Pool(4) as p:
        res = dict(p.map(label_room, jobs))
    for part in ("train", "val", "test"):
        names = np.load(RUN / f"props_{part}.npz")["names"]
        np.save(RUN / f"valid_{part}.npy", np.stack([res[n] for n in names]))       # test labels: AUDIT ONLY
        print(part, np.stack([res[n] for n in names]).mean())



if __name__ == "__main__":
    labels()
