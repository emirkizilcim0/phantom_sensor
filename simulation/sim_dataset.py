"""
sim_dataset.py: endless, reproducible training samples for the human-localization network.

One sample = a crop of a building map (S3DIS) + L Tx/Rx link geometries (two robots at L stops)
             + a simulated CSI window per link + (optionally) a human somewhere on the map.

Returned arrays (grid = cells per side, cell = crop_m / grid):
    map_in [3, H, W]      one-hot: unknown / free / occupied        (what the SLAM map provides)
    geom   [L, 3, H, W]   per link: Tx blob, Rx blob, line between them
    csi    [L, 2, F, T]   per link: relative amplitude, sanitized phase
    heat   [H, W]         Gaussian target, sums to 1 (zeros when nobody is there)
    state  int            0 = nobody, 1 = human visible to the LiDAR robot (LOS), 2 = hidden (NLOS)
    present, xy_m [2], cell [2] (row, col), links [L, 2, 2] (tx, rx in metres), free [H, W], zone int

Works without S3DIS via demo_pool() (the simulator's small two-room world), so the whole chain can be tested.
"""

from __future__ import annotations

import heapq
import os
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np

from .csi_sim import CsiSimConfig, make_human_traj, segment_clear, simulate_link_window
from .s3dis_maps import AreaMap, erode

try:
    import torch
    from torch.utils.data import Dataset as _Base
except ImportError:                                  # numpy-only environments can still generate samples
    torch = None
    _Base = object


@dataclass
class SceneConfig:
    crop_m: float = 20.0
    grid: int = 100                   # model grid -> cell = crop_m / grid (0.2 m)
    n_links: int = 3                  # robot stops per sample
    p_present: float = 0.5
    robot_radius_m: float = 0.25
    lidar_range_m: float = 12.0
    link_min_m: float = 2.0
    link_max_m: float = 12.0
    stop_step_m: Tuple[float, float] = (1.0, 3.0)   # how far the robots move between stops
    board_jitter_m: float = 0.10      # extra boards on the same chassis sit this far from the centre
    unknown_dropout: float = 0.01     # SLAM-map imperfection: random cells forgotten
    heat_sigma_cells: float = 1.2


# ------------------------------------------------------------------ map pool
class AreaPool:
    def __init__(self, maps: List[AreaMap]):
        if not maps:
            raise ValueError("empty map pool")
        self.maps = maps

    @staticmethod
    def from_dir(path: str, names: Optional[List[str]] = None) -> "AreaPool":
        files = sorted(f for f in os.listdir(path) if f.endswith(".npz"))
        if names:
            files = [f for f in files if os.path.splitext(f)[0] in names]
        return AreaPool([AreaMap.load(os.path.join(path, f)) for f in files])


def demo_pool() -> AreaPool:
    """Build a small two-room map for smoke tests and example training."""
    res, size = 0.1, 200
    occ = np.zeros((size, size), dtype=bool)
    occ[[0, -1], :] = True
    occ[:, [0, -1]] = True
    divider = size // 2
    occ[1:-1, divider - 1:divider + 1] = True
    door_half_width = int(1.0 / res)
    occ[size // 2 - door_half_width:size // 2 + door_half_width, divider - 1:divider + 1] = False
    floor = ~occ
    zone = np.zeros((size, size), dtype=np.int16)
    zone[:, :divider][floor[:, :divider]] = 1
    zone[:, divider:][floor[:, divider:]] = 2
    area = AreaMap(occ, occ.copy(), floor, zone, res, (0.0, 0.0), ["left", "right"])
    return AreaPool([area])


# ------------------------------------------------------------------ small geometry helpers
def _crop(a: np.ndarray, r0: int, c0: int, n: int) -> np.ndarray:
    out = np.zeros((n, n), a.dtype)
    sub = a[r0:r0 + n, c0:c0 + n]
    out[:sub.shape[0], :sub.shape[1]] = sub
    return out


def _reduce_any(mask: np.ndarray, g: int) -> np.ndarray:
    b = mask.shape[0] // g
    return mask.reshape(g, b, g, b).any(axis=(1, 3))


def _pick(rng: np.random.Generator, mask: np.ndarray) -> Optional[Tuple[int, int]]:
    idx = np.flatnonzero(mask)
    if len(idx) == 0:
        return None
    k = int(rng.choice(idx))
    return k // mask.shape[1], k % mask.shape[1]


def _blob(g: int, cell_m: float, xy, sigma_cells: float) -> np.ndarray:
    ys, xs = (np.arange(g) + 0.5) * cell_m, (np.arange(g) + 0.5) * cell_m
    d2 = ((xs[None, :] - xy[0]) ** 2 + (ys[:, None] - xy[1]) ** 2) / (sigma_cells * cell_m) ** 2
    return np.exp(-0.5 * d2).astype(np.float32)


def _line(g: int, cell_m: float, p0, p1) -> np.ndarray:
    out = np.zeros((g, g), np.float32)
    n = int(max(np.hypot(*(np.asarray(p1) - np.asarray(p0))) / (cell_m * 0.5), 2))
    pts = np.asarray(p0)[None, :] + (np.asarray(p1) - np.asarray(p0))[None, :] * np.linspace(0, 1, n)[:, None]
    c, r = np.clip((pts[:, 0] / cell_m).astype(int), 0, g - 1), np.clip((pts[:, 1] / cell_m).astype(int), 0, g - 1)
    out[r, c] = 1.0
    return out


def geodesic_distance_map(grid: np.ndarray, start_rc: Tuple[int, int], cell_m: float) -> np.ndarray:
    """Shortest path length (m) through non-occupied cells (8-connected Dijkstra). inf = unreachable."""
    g = grid.shape[0]
    dist = np.full((g, g), np.inf)
    dist[start_rc] = 0.0
    pq = [(0.0, start_rc)]
    nbrs = [(-1, 0, 1.0), (1, 0, 1.0), (0, -1, 1.0), (0, 1, 1.0),
            (-1, -1, 2 ** 0.5), (-1, 1, 2 ** 0.5), (1, -1, 2 ** 0.5), (1, 1, 2 ** 0.5)]
    while pq:
        d, (r, c) = heapq.heappop(pq)
        if d > dist[r, c]:
            continue
        for dr, dc, w in nbrs:
            rr, cc = r + dr, c + dc
            if 0 <= rr < g and 0 <= cc < g and grid[rr, cc] != 100:
                nd = d + w * cell_m
                if nd < dist[rr, cc]:
                    dist[rr, cc] = nd
                    heapq.heappush(pq, (nd, (rr, cc)))
    return dist


# ------------------------------------------------------------------ the sampler
class SceneSampler:
    def __init__(self, pool: AreaPool, cfg: SceneConfig = SceneConfig(), csi_cfg: CsiSimConfig = CsiSimConfig()):
        self.pool, self.cfg, self.csi_cfg = pool, cfg, csi_cfg

    def _pick_crop(self, rng):
        cfg = self.cfg
        for _ in range(50):
            am = self.pool.maps[int(rng.integers(len(self.pool.maps)))]
            n = int(round(cfg.crop_m / am.res))
            H, W = am.occ.shape
            r0 = int(rng.integers(0, max(H - n, 0) + 1))
            c0 = int(rng.integers(0, max(W - n, 0) + 1))
            free = _crop(am.free_mask(cfg.robot_radius_m), r0, c0, n)
            if free.sum() * am.res ** 2 > 12.0:               # at least ~12 m2 of walkable space
                return am, n, r0, c0, free
        raise RuntimeError("could not find a crop with enough walkable space")

    def sample(self, rng: np.random.Generator) -> Dict[str, np.ndarray]:
        cfg, g = self.cfg, self.cfg.grid
        am, n, r0, c0, free = self._pick_crop(rng)
        if g <= 0 or n % g:
            raise ValueError(f"crop cells ({n}) must be divisible by the model grid ({g})")
        res = am.res
        occ, wall, floor, zone = (_crop(a, r0, c0, n) for a in (am.occ, am.wall, am.floor, am.zone))
        cell_m = cfg.crop_m / g
        to_m = lambda rc: np.array([(rc[1] + 0.5) * res, (rc[0] + 0.5) * res])     # (row, col) -> (x, y) metres

        # --- two robots moving through L stops (A carries Tx + LiDAR, B carries Rx)
        a = _pick(rng, free)
        for _ in range(100):
            b = _pick(rng, free)
            if cfg.link_min_m <= np.hypot(*(to_m(a) - to_m(b))) <= cfg.link_max_m:
                break
        A, B = [to_m(a)], [to_m(b)]
        for _ in range(cfg.n_links - 1):
            for src, lst in ((A, A), (B, B)):
                for _try in range(30):
                    step = rng.uniform(*cfg.stop_step_m)
                    ang = rng.uniform(0, 2 * np.pi)
                    cand = lst[-1] + step * np.array([np.cos(ang), np.sin(ang)])
                    r, c = int(cand[1] / res), int(cand[0] / res)
                    if 0 <= r < n and 0 <= c < n and free[r, c]:
                        lst.append(cand)
                        break
                else:
                    lst.append(to_m(_pick(rng, free)))
        jit = lambda: rng.uniform(-cfg.board_jitter_m, cfg.board_jitter_m, 2)
        links = np.array([[A[i] + jit(), B[i] + jit()] for i in range(cfg.n_links)], np.float32)   # [L, 2, 2]

        # --- human
        present = bool(rng.random() < cfg.p_present)
        human = None
        state, zone_id = 0, 0
        if present:
            h_rc = _pick(rng, free)
            human = to_m(h_rc)
            zone_id = int(zone[h_rc])
            los = any(np.hypot(*(human - A[i])) <= cfg.lidar_range_m and segment_clear(occ, res, A[i], human)
                      for i in range(cfg.n_links))
            state = 1 if los else 2
        speed, heading = rng.uniform(0.3, 1.2), rng.uniform(0, 2 * np.pi)

        # --- CSI per link (human walks locally around its base position)
        csi = []
        for i in range(cfg.n_links):
            traj = None
            if present:
                start = human + rng.uniform(-0.2, 0.2, 2) - speed * (self.csi_cfg.t_steps / self.csi_cfg.fs_hz) / 2 * \
                    np.array([np.cos(heading), np.sin(heading)])
                traj = make_human_traj(start, speed, heading, self.csi_cfg)
            csi.append(simulate_link_window(wall, res, links[i, 0], links[i, 1], traj, self.csi_cfg, rng))
        csi = np.stack(csi)                                                         # [L, 2, F, T]

        # --- map the network sees (what SLAM would provide), on the model grid
        occ_g, floor_g = _reduce_any(occ, g), _reduce_any(floor, g)
        grid = np.where(occ_g, 100, np.where(floor_g, 0, -1)).astype(np.int8)
        known = grid >= 0
        grid[known & (rng.random((g, g)) < cfg.unknown_dropout)] = -1
        map_in = np.stack([grid < 0, grid == 0, grid == 100]).astype(np.float32)   # [3, H, W]

        geom = np.stack([np.stack([_blob(g, cell_m, links[i, 0], 1.5), _blob(g, cell_m, links[i, 1], 1.5),
                                   _line(g, cell_m, links[i, 0], links[i, 1])]) for i in range(cfg.n_links)])

        heat = np.zeros((g, g), np.float32)
        cell = np.array([-1, -1], np.int64)
        if present:
            heat = _blob(g, cell_m, human, cfg.heat_sigma_cells)
            heat /= heat.sum()
            cell = np.array([min(int(human[1] / cell_m), g - 1), min(int(human[0] / cell_m), g - 1)])

        return {"map_in": map_in, "geom": geom.astype(np.float32), "csi": csi, "heat": heat,
                "state": np.int64(state), "present": np.float32(present),
                "xy_m": (human if present else np.array([-1.0, -1.0])).astype(np.float32), "cell": cell,
                "links": links, "free": _reduce_any(free, g).astype(np.float32),
                "zone": np.int64(zone_id), "cell_m": np.float32(cell_m)}


class SimHumanDataset(_Base):
    """Deterministic: sample i always yields the same scene (good for validation sets)."""

    def __init__(self, pool: AreaPool, n: int, seed: int = 0, cfg: SceneConfig = SceneConfig(),
                 csi_cfg: CsiSimConfig = CsiSimConfig()):
        self.sampler, self.n, self.seed = SceneSampler(pool, cfg, csi_cfg), n, seed

    def __len__(self) -> int:
        return self.n

    def __getitem__(self, i: int):
        s = self.sampler.sample(np.random.default_rng(self.seed * 1_000_003 + i))
        if torch is None:
            return s
        return {k: torch.as_tensor(v) for k, v in s.items()}
