"""Training / validation data of the LiDAR scan cleaner (models/scan_cleaner.py), NumPy only.

Kept apart from the network file on purpose: the worker processes that raycast the scans must not load
PyTorch (each copy of it reserves about 1-2 GB of virtual memory; a dozen of them exhausted the paging file
on 6 Dec). Data is written to D:/kiroshi_cache.

    python -m models.scan_cleaner_data                 # train + validation sets
"""
from __future__ import annotations

import argparse
import json
import time
import zlib
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from simulation import lidar_conditions as lc

BEAMS = 360
CH = 8
OUT = Path("D:/kiroshi_cache")


def features(cur, prev1, prev2):
    """Three regular scans (m, MAX_RANGE = none), already aligned to the current heading -> [8, 360]."""
    m = lc.MAX_RANGE
    lg = [np.log1p(np.minimum(s, m)) for s in (cur, prev1, prev2)]
    none = [(s >= m - 1e-6).astype(np.float32) for s in (cur, prev1, prev2)]
    return np.stack(lg + [lg[0] - lg[1], lg[0] - lg[2]] + none).astype(np.float32)


def align(scan, turn_rad):
    """A previous scan seen from the current heading (index = clockwise degree)."""
    return np.roll(scan, int(round(np.degrees(turn_rad))))


def json_names(role):
    p = Path("slam_out/multi_missions.json")
    if not p.is_file():
        return []
    return [j["name"] for j in json.loads(p.read_text()) if j["role"] == role]


def _sample_mission(args):
    """Worker: ``count`` samples (3 consecutive scans) from one mission under random or fixed conditions."""
    path, count, seed, fixed = args
    from simulation import s3dis_robot_mission as sim
    rng = np.random.default_rng(seed)
    with np.load(path) as z:
        win = sim.Window(z["occ"], z["wall"], z["floor"], float(z["res"]), z["origin"])
        pose = z["patrol_pose"]
        if "patrol_people_xy" in z.files:
            pxy, ppr = z["patrol_people_xy"], z["patrol_people_present"]
        else:
            pxy, ppr = z["patrol_human_xy"][:, None], z["patrol_human_present"][:, None]
    walk = sim.cell_xy(win, np.argwhere(sim.plan_grid(win, 0.15)))
    X, Y = np.zeros((count, CH, BEAMS), np.float32), np.zeros((count, BEAMS), np.int8)
    k = 0
    while k < count:
        cond = dict(fixed) if fixed is not None else lc.random_condition(rng)
        extra = int(rng.integers(0, 3))
        surf = lc.Surfaces(win, cond, rng, people=pxy.shape[1] + extra)
        vis = lc.visibility_profile(cond, 200, rng)
        for _ in range(8):                                # 8 samples per condition draw
            if k >= count:
                break
            t = int(rng.integers(2, len(pose)))
            others = walk[rng.integers(len(walk), size=extra)] if extra else np.zeros((0, 2))
            v = vis[rng.integers(len(vis))]
            scans, truth = [], None
            for dt in (2, 1, 0):
                i = t - dt
                bodies = []
                for j in range(pxy.shape[1]):
                    if ppr[i, j]:
                        bodies += [(c, rad, j) for c, rad in sim.leg_circles(pxy[i, j], rng.uniform(0, 6.3), rng.uniform(0, 6.3))]
                for q, c in enumerate(others):
                    bodies += [(cc, rad, pxy.shape[1] + q)
                               for cc, rad in sim.leg_circles(c + rng.normal(0, 0.03, 2), rng.uniform(0, 6.3), rng.uniform(0, 6.3))]
                r, lab, hxy = lc.raycast(win, pose[i], bodies, surf, rng)
                r, tr, _ = lc.degrade(r, lab, hxy, cond, surf, rng, v)
                scans.append((r, pose[i, 2]))
                truth = tr
            cur, h = scans[2]
            X[k] = features(cur, align(scans[1][0], h - scans[1][1]), align(scans[0][0], h - scans[0][1]))
            Y[k] = truth
            k += 1
    return X, Y


def make_dataset(names, per_mission, seed, fixed=None, procs=4):
    paths = [str(p) for p in (Path("datasets/robot_rx") / f"{n}.npz" for n in names) if p.is_file()]
    jobs = [(p, per_mission, zlib.crc32(f"{seed}:{Path(p).stem}".encode()), fixed) for p in paths]
    with Pool(procs) as pool:
        parts = pool.map(_sample_mission, jobs)
    return np.concatenate([p[0] for p in parts]), np.concatenate([p[1] for p in parts])


def main():
    from models.tracking_common_names import PROCEDURAL2, TRAIN, VALIDATION
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-mission", type=int, default=600)
    ap.add_argument("--procs", type=int, default=4)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    X, Y = make_dataset(TRAIN + PROCEDURAL2 + json_names("train"), args.per_mission, 1, procs=args.procs)
    np.savez(OUT / "scan_cleaner_train.npz", X=X, Y=Y)
    print(f"train: {len(X)} samples, fake share {np.mean(Y > 0):.3f} ({time.time() - t0:.0f} s)", flush=True)
    Xv, Yv = make_dataset(VALIDATION + json_names("validation"), args.per_mission // 4, 2, procs=args.procs)
    np.savez(OUT / "scan_cleaner_val.npz", X=Xv, Y=Yv)
    print(f"validation: {len(Xv)} samples ({time.time() - t0:.0f} s)", flush=True)
    for name, cond in lc.TEST_CONDITIONS.items():
        Xc, Yc = make_dataset(VALIDATION + json_names("validation"), 300, 5, fixed=cond, procs=args.procs)
        np.savez(OUT / f"scan_cleaner_val_{name}.npz", X=Xc, Y=Yc)
        print(f"validation {name}: {len(Xc)} samples ({time.time() - t0:.0f} s)", flush=True)
    print("SCAN_CLEANER_DATA_DONE", flush=True)


if __name__ == "__main__":
    main()
