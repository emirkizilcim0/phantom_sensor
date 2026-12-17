"""E1 Stage 1 features (v6, 14 Dec 2026). CPU only.

Per Stage-1 mission (stage1_lock.json keys), from the rendered complex CFR [3, 1000, 52]:
* CSI: N_TRAIN + N_TEST independent ESP32 impairment draws per window (complex_csi_study.esp32_impair: noise, random
  common phase, phase slope, AGC + jitter + steps, integer I/Q, packet loss), amplitude, decimated to 25 Hz by 4-packet
  means -> float16 [24, 3, 250, 52]. Draws 0..15 are training draws, 16..23 test draws (fixed seeds).
* Online LiDAR map available at the END of each stop: occupancy grid (occupied / free / unknown, 64 x 64 cells of
  0.2 m) from ALL 5.5 Hz scans of this mission's own timeline up to that moment (no prior map; the person never
  appears in a scan - verified by the planner's audit). Per room the moving-receiver timeline is identical for all
  missions, so the maps are computed once per room.
* Route frame (the robot's own plan): origin = centre stop c, x along the travel direction u, y = left. Robot stop
  positions, Tx position, elapsed time at the end of each stop.
* Targets (training / evaluation only, never inputs): person base position in the route frame, along-route side
  (x > 0), presence.

    python simulation/robot_testing/e1_data.py   -> D:/kiroshi_cache/v6_e1/stage1_features/*.npz (+ maps.npz)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "simulation/robot_testing")]
from e1_render import STAGE1_DIR, stage1_missions, key  # noqa: E402

FEAT = STAGE1_DIR.parent / "stage1_features"
N_TRAIN, N_TEST = 16, 8
GRID, CELL = 64, 0.15                                    # frozen design: 64 x 64 cells of 0.15 m = 9.6 m around c (A3)
MAP_FILE = f"maps_cell{int(round(CELL * 1000))}mm.npz"     # maps.npz (0.2 m, superseded) is kept unchanged


def to_cell(xy):
    """Route-frame metres [N, 2] (x along, y left) -> flat heatmap cell index (row = y, col = x); -1 outside the grid.
    THE single conversion used by training targets and evaluation."""
    xy = np.asarray(xy, float)
    with np.errstate(invalid="ignore"):
        i = np.floor(xy[:, 1] / CELL + GRID / 2)
        j = np.floor(xy[:, 0] / CELL + GRID / 2)
        ok = np.isfinite(xy).all(1) & (i >= 0) & (i < GRID) & (j >= 0) & (j < GRID)
    return np.where(ok, np.nan_to_num(i).astype(int) * GRID + np.nan_to_num(j).astype(int), -1)


def cell_centres():
    """[GRID * GRID, 2] route-frame centre of every heatmap cell, in to_cell's order."""
    c = (np.arange(GRID) + 0.5 - GRID / 2) * CELL
    yy, xx = np.meshgrid(c, c, indexing="ij")
    return np.stack([xx.ravel(), yy.ravel()], 1)


def stable_seed(text):
    import hashlib
    return int(hashlib.sha256(text.encode()).hexdigest()[:8], 16)


def route_frame(room):
    c, u = np.asarray(room["c"], float), np.asarray(room["u"], float)
    u = u / np.linalg.norm(u)
    R = np.array([u, [-u[1], u[0]]])
    return lambda q: (np.asarray(q, float) - c) @ R.T


def rooms():
    return {r["name"]: r for f in ("slam_out/spatial/plan.json", "slam_out/v6/e1/plan_proc.json")
            for r in json.loads((ROOT / f).read_text())["dev"]}


def room_maps(args):
    """[3 stops, 3 channels, GRID, GRID] uint8 maps at the end of each listening window of the moving timeline."""
    room, windows_end = args
    from simulation import s3dis_robot_mission as sim
    from e1_missions import timeline, SCAN_HZ, FS
    win = sim.load_window(room["area"], room["window"])
    xy, head, windows = timeline(room, win, False)
    to = route_frame(room)
    free = np.zeros((GRID, GRID), np.int32)
    hit = np.zeros((GRID, GRID), np.int32)
    steps = np.arange(0.12, 12.0, CELL * 0.5)

    def idx(pts):
        q = to(pts)
        i, j = np.floor(q[:, 1] / CELL + GRID / 2).astype(int), np.floor(q[:, 0] / CELL + GRID / 2).astype(int)
        ok = (i >= 0) & (i < GRID) & (j >= 0) & (j < GRID)
        return i[ok], j[ok]
    out = []
    scan_k = np.arange(0, len(xy), FS / SCAN_HZ).astype(int)
    for end in windows_end:
        free[:] = 0
        hit[:] = 0
        for s_i, k in enumerate(scan_k[scan_k < end]):
            ang, dist = sim.lidar_scan(win, (xy[k, 0], xy[k, 1], head), rng=np.random.default_rng(s_i))[:2]
            rays = head + np.radians(360.0 - ang)
            r = dist / 1000.0
            m = steps[:, None] < r[None]
            px = (xy[k, 0] + steps[:, None] * np.cos(rays)[None])[m]
            py = (xy[k, 1] + steps[:, None] * np.sin(rays)[None])[m]
            np.add.at(free, idx(np.c_[px, py]), 1)
            e = r < 11.9
            np.add.at(hit, idx(np.c_[xy[k, 0] + r[e] * np.cos(rays[e]), xy[k, 1] + r[e] * np.sin(rays[e])]), 1)
        occ = (hit >= 1) & (hit * 3 >= free)
        fr = (free > 0) & ~occ
        out.append(np.stack([occ, fr, ~(occ | fr)]).astype(np.uint8))
    return room["name"], np.stack(out)


def mission_features(item):
    src, i, s, room = item
    from complex_csi_study import esp32_impair
    f = STAGE1_DIR / f"{key(src, i, s)}.npz"
    out = FEAT / f"{key(src, i, s)}.npz"
    if out.is_file() or not f.is_file():
        return key(src, i, s), out.is_file()
    cfr = np.load(f)["cfr"]
    amp = np.zeros((N_TRAIN + N_TEST, 3, 250, 52), np.float16)
    for d in range(N_TRAIN + N_TEST):
        rng = np.random.default_rng([stable_seed(key(src, i, s)), d, 2026])      # reproducible across processes
        for w in range(3):
            a = np.abs(esp32_impair(cfr[w], rng)).astype(np.float32)
            amp[d, w] = a.reshape(250, 4, 52).mean(1)
    to = route_frame(room)
    stops = np.array([to(p) for p in room["stops"]], np.float32)
    t_end = np.array([w["packets"][1] / 100.0 for w in s["windows"]], np.float32)
    tx = to(room["tx"][s["tx_key"]]).astype(np.float32)
    occ = s["kind"] != "empty"
    target = to(s["person_base"]).astype(np.float32) if occ else np.array([np.nan, np.nan], np.float32)
    np.savez_compressed(out, amp=amp, stops=stops, t_end=t_end, tx=tx, target=target, presence=np.float32(occ),
                        side=np.float32(target[0] > 0) if occ else np.float32(np.nan),
                        meta=json.dumps(dict(key=key(src, i, s), source=src, room=s["room"], tx_key=s["tx_key"], kind=s["kind"],
                                             motion=s["motion"], label=s["label"], approach=s["windows"][0]["packets"][0] > 0)))
    return key(src, i, s), True


def main():
    from multiprocessing import Pool
    FEAT.mkdir(parents=True, exist_ok=True)
    R = rooms()
    mis = stage1_missions()
    # maps once per room (moving timeline is the same for every moving mission of a room)
    map_file = FEAT / MAP_FILE
    have = dict(np.load(map_file)) if map_file.is_file() else {}
    need = {}
    for src, i, s in mis:
        if s["room"] not in have and s["room"] not in need:
            need[s["room"]] = (R[s["room"]], [w["packets"][1] for w in s["windows"]])
    with Pool(int(sys.argv[1]) if len(sys.argv) > 1 else 6) as pool:
        for name, m in pool.imap_unordered(room_maps, need.values()):
            have[name] = m
            print("map", name, flush=True)
        np.savez_compressed(map_file, **have)
        done = 0
        for k, ok in pool.imap_unordered(mission_features, [(src, i, s, R[s["room"]]) for src, i, s in mis]):
            done += ok
        print("features", done, "of", len(mis), flush=True)


if __name__ == "__main__":
    main()
