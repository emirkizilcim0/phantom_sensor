"""GPU-B-lite causal LiDAR maps and room geometry (CPU). Per frozen room: the design timeline (approach + legs +
listening, E1 conventions), every 5.5 Hz scan up to the END of each listening window (causal), occupancy / free /
unknown on a 96 x 96 grid of 0.15 m in the orthonormal route frame (origin c, x = u_hat, y = n_hat).
Also stores stops, Tx (robot side), window end times and the 32 target positions in the route frame (targets are
LABELS only, never inputs). -> D:/kiroshi_cache/v6_next/gpub/room_<name>.npz"""
import json, sys
from multiprocessing import Pool
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "simulation/robot_testing"), str(ROOT / "simulation/v6next")]
from simulation import s3dis_robot_mission as sim  # noqa: E402
import gpua_plan as GP  # noqa: E402
GRID, CELL = 96, 0.15
OUT = Path("D:/kiroshi_cache/v6_next/gpub")


def build(rn, meta=None, destination=None):
    """Default to the original GPU-B manifest. New experiments can use a separate cache."""
    if meta is None:
        meta = json.loads((ROOT / "slam_out/v6_next/04_dataset_design/gpub_frozen.json").read_text())["rooms"][rn]
    destination = OUT if destination is None else Path(destination)
    R = json.loads((ROOT / "slam_out/v6_next/04_dataset_design/gpub_all_rooms.json").read_text())[rn]
    plan = GP.load_rooms()[rn]
    win = sim.load_window(plan["area"], plan["window"])
    free_g = GP.free_grid(win)
    u_raw = np.asarray(R["u"], float)
    stops_w = [np.asarray(R["stops"][s], float) for s in meta["stops"]]
    xy, wins = GP.timeline(stops_w, 10.0, u_raw, win, free_g)
    assert xy is not None
    c = np.asarray(R["c"], float); uh, nh = GP.route_frame(R)
    to = lambda q: np.stack([(q - c) @ uh, (q - c) @ nh], -1)
    steps = np.arange(0.12, 12.0, CELL * 0.5)
    free = np.zeros((GRID, GRID), np.int32); hit = np.zeros((GRID, GRID), np.int32)

    def idx(pts):
        q = to(pts)
        i = np.floor(q[:, 1] / CELL + GRID / 2).astype(int); j = np.floor(q[:, 0] / CELL + GRID / 2).astype(int)
        ok = (i >= 0) & (i < GRID) & (j >= 0) & (j < GRID)
        return i[ok], j[ok]
    scan_k = np.arange(0, len(xy), 100 / 5.5).astype(int)
    maps, done = [], 0
    for _, k0, k1 in wins:
        for s_i, k in enumerate(scan_k):
            if k < done or k >= k1:
                continue
            ang, dist = sim.lidar_scan(win, (xy[k, 0], xy[k, 1], 0.0), rng=np.random.default_rng([int(__import__("hashlib").sha256(rn.encode()).hexdigest()[:8], 16), s_i]))[:2]
            rays = np.radians(360.0 - ang); r = dist / 1000.0
            m = steps[:, None] < r[None]
            np.add.at(free, idx(np.c_[(xy[k, 0] + steps[:, None] * np.cos(rays)[None])[m], (xy[k, 1] + steps[:, None] * np.sin(rays)[None])[m]]), 1)
            e = r < 11.9
            np.add.at(hit, idx(np.c_[xy[k, 0] + r[e] * np.cos(rays[e]), xy[k, 1] + r[e] * np.sin(rays[e])]), 1)
        done = k1
        occ = (hit >= 1) & (hit * 3 >= free); fr = (free > 0) & ~occ
        maps.append(np.stack([occ, fr, ~(occ | fr)]).astype(np.uint8))
    pos = to(np.asarray(R["positions_world"][:meta["n_pos"]], float))
    assert (np.abs(pos) <= 7.2 - 0.15).all()
    np.savez_compressed(destination / f"room_{rn}.npz", maps=np.stack(maps), stops=to(np.stack(stops_w)),
                        tx=to(np.asarray(plan["tx"]["robot_side"], float)[None])[0], t_end=np.array([k1 / 100.0 for _, _, k1 in wins]),
                        windows=np.array([[k0, k1] for _, k0, k1 in wins]), mission_n=len(xy), positions=pos,
                        stop_names=np.array(meta["stops"]), design=meta["design"], part=meta["part"])
    return rn, len(maps), float(np.abs(pos).max())


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    FZ = json.loads((ROOT / "slam_out/v6_next/04_dataset_design/gpub_frozen.json").read_text())
    with Pool(6) as pool:
        for r in pool.imap_unordered(build, list(FZ["rooms"])):
            print(r, flush=True)
