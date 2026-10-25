"""
train_multitarget.py: Multi-target through-wall human localization.
Now supports training directly on the 3DO dataset.

Usage:
    python train_multitarget.py --data "D:\Path\To\3DO" --epochs 20
    python train_multitarget.py --fake  # (synthetic fallback)
"""

from __future__ import annotations

import argparse
import csv
import itertools
import math
import os
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Deque, Dict, List, Optional, Sequence, Tuple

import numpy as np

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch.utils.data import DataLoader, Dataset as _Base
except ImportError:
    torch = nn = F = DataLoader = None
    _Base = object

try:
    from scipy.optimize import linear_sum_assignment as _scipy_lsa
except ImportError:
    _scipy_lsa = None

# ------------------------------------------------------------------ constants
GRID = 100
WINDOW_M = 20.0
CELL_M = WINDOW_M / GRID
N_RX, N_SUB, T_STEPS, FS_HZ = 2, 52, 50, 100.0
FRAME_DT = T_STEPS / FS_HZ
SIGMA_M = 0.5
ROBOT_XY = np.array([WINDOW_M / 2, WINDOW_M / 2])
LIGHT = 299_792_458.0


# ======================================================================================
# 1) Geometry helpers
# ======================================================================================
def erode(mask: np.ndarray, iters: int = 1) -> np.ndarray:
    out = mask.copy()
    for _ in range(iters):
        p = np.pad(out, 1, constant_values=False)
        out = p[1:-1, 1:-1] & p[:-2, 1:-1] & p[2:, 1:-1] & p[1:-1, :-2] & p[1:-1, 2:]
    return out


def cell_centres() -> Tuple[np.ndarray, np.ndarray]:
    c = (np.arange(GRID) + 0.5) * CELL_M - WINDOW_M / 2
    return c, c


def render_heatmap(coords_rel: np.ndarray, sigma: float = SIGMA_M) -> np.ndarray:
    xs, ys = cell_centres()
    X, Y = np.meshgrid(xs, ys)
    m = np.zeros((GRID, GRID), np.float32)
    for x, y in np.asarray(coords_rel, float).reshape(-1, 2):
        m = np.maximum(m, np.exp(-((X - x) ** 2 + (Y - y) ** 2) / (2 * sigma ** 2)).astype(np.float32))
    return m



# ======================================================================================
# 8) Runtime pieces for the robot: grid conversion, motion gate, localizer
# ======================================================================================
def slam_grid_to_map_in(grid: np.ndarray, robot_rc: Optional[Tuple[int, int]] = None) -> np.ndarray:
    """
    SLAM occupancy grid (int8: -1 unknown, 0 free, 100 occupied) -> map_in [1,100,100].
    """
    g = np.asarray(grid)
    if robot_rc is not None:
        h = GRID // 2
        out = np.zeros((GRID, GRID), np.int16)
        r0, c0 = int(robot_rc[0]), int(robot_rc[1])
        rs, re_ = max(r0 - h, 0), min(r0 + h, g.shape[0])
        cs, ce = max(c0 - h, 0), min(c0 + h, g.shape[1])
        if re_ > rs and ce > cs:
            out[rs - (r0 - h):re_ - (r0 - h), cs - (c0 - h):ce - (c0 - h)] = g[rs:re_, cs:ce]
        g = out
        
    if g.shape != (GRID, GRID):
        raise ValueError(f"expected a {GRID}x{GRID} robot-centred grid, got {g.shape}")
    return np.where(g >= 65, 1.0, np.where(g == 0, 0.0, 0.5)).astype(np.float32)[None]


class MotionGate:
    """True while the robot is (nearly) still."""
    def __init__(self, max_speed: float = 0.05, hold_s: float = 1.5, win_s: float = 1.0):
        self.max_speed, self.hold_s, self.win_s = max_speed, hold_s, win_s
        self._hist: Deque[Tuple[float, float, float]] = deque()
        self._moving_until = -1.0

    def update(self, x_m: float, y_m: float, t: float) -> bool:
        self._hist.append((t, x_m, y_m))
        while len(self._hist) > 1 and t - self._hist[0][0] > self.win_s:
            self._hist.popleft()
        t0, x0, y0 = self._hist[0]
        if t - t0 >= 0.5 * self.win_s and math.hypot(x_m - x0, y_m - y0) / (t - t0) > self.max_speed:
            self._moving_until = t + self.hold_s
        return t >= self._moving_until


if torch is not None:
    class MultiTargetLocalizer:
        """
        Robot-side wrapper: CSI amplitude stream + SLAM grid -> tracks in WORLD coordinates.
        """
        def __init__(self, ckpt: str, device: Optional[str] = None, det_thr: float = 0.4, gate_speed: float = 0.05):
            self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
            ck = torch.load(ckpt, map_location=self.device)
            self.model = MultiTargetFusionNet(use_tx_pos=bool(ck["config"]["use_tx_pos"])).to(self.device)
            self.model.load_state_dict(ck["model"])
            self.model.eval()
            self.det_thr, self.gate, self.tracker = det_thr, MotionGate(gate_speed), SpatialSORTTracker()
            self.buf: Deque[np.ndarray] = deque(maxlen=T_STEPS)
            self.base: Optional[np.ndarray] = None
            self._still = True

        def calibrate(self, amp_empty: np.ndarray) -> None:
            self.base = np.asarray(amp_empty, float).mean(axis=0)                  # [2, 52] = |CSI_bg|

        def update_pose(self, x_m: float, y_m: float, t: float) -> bool:
            still = self.gate.update(x_m, y_m, t)
            if self._still and not still:
                self.buf.clear()                                                   # packets recorded while moving are useless
            self._still = still
            return still

        def push_csi(self, amp: np.ndarray) -> None:
            if self._still:
                self.buf.append(np.asarray(amp, float).reshape(N_RX, N_SUB))

        def localize(self, grid: np.ndarray, robot_xy: Tuple[float, float], tx_xy: Tuple[float, float],
                     robot_rc: Optional[Tuple[int, int]] = None, presence_on: Optional[bool] = None) -> List[Dict[str, float]]:
            ready = self.base is not None and len(self.buf) == T_STEPS and self._still
            if not ready or presence_on is False:
                return self.tracker.update(np.zeros((0, 2)))                       # coast / age the tracks
            
            csi = np.stack(self.buf, axis=2)                                        # [2, 52, 50]
            d_csi = (csi - self.base[:, :, None]) / (self.base.mean() + 1e-9)
            tx_rel = np.asarray(tx_xy, float) - np.asarray(robot_xy, float)
            
            with torch.no_grad():
                heat = self.model(torch.from_numpy(slam_grid_to_map_in(grid, robot_rc))[None].to(self.device),
                                  torch.from_numpy(d_csi.astype(np.float32))[None].to(self.device),
                                  torch.from_numpy(tx_rel.astype(np.float32))[None].to(self.device))
            
            peaks = extract_peaks(heat, self.det_thr)[0]
            world = peaks[:, :2] + np.asarray(robot_xy, float) if len(peaks) else np.zeros((0, 2))
            return self.tracker.update(world)


# ======================================================================================
# 2) 3DO Dataset Loader
# ======================================================================================
class ThreeDODataset(_Base):
    """
    Loads the 3DO CSVs (d1/w1/csiposreg.csv, ...).
    Valid L-LTF subcarriers: indices 6..31 and 33..58 (52 total).
    """
    VALID_SUBCARRIERS = list(range(6, 32)) + list(range(33, 59))
    SPLITS = {
        "train": ["w1", "w2", "w3", "s1", "s2", "s3", "l1", "l2", "l3"],
        "val":   ["w4", "s4", "l4"],
        "test":  ["w5", "s5", "l5"],
    }

    def __init__(self, root: str, split: str = "train", window: int = T_STEPS, stride: int = 25, max_samples: Optional[int] = None):
        self.window = window
        self.stride = stride
        self.samples: List[Tuple[Path, int]] = []
        self._cache: dict = {}
        self.tx_rel = np.array([5.0, 0.0], dtype=np.float32) # Assumed Tx distance

        for day in ("d1", "d2", "d3"):
            for seq in self.SPLITS[split]:
                csv_path = Path(root) / day / seq / "csiposreg.csv"
                if not csv_path.exists():
                    continue
                n = self._count_rows(csv_path)
                if n < window:
                    continue
                for w in range(0, (n - window) // stride + 1):
                    self.samples.append((csv_path, w * stride))
                    if max_samples and len(self.samples) >= max_samples:
                        return
        print(f"[3DO/{split}] Loaded {len(self.samples)} windows")

    @staticmethod
    def _count_rows(path: Path) -> int:
        with open(path) as f:
            return sum(1 for _ in f) - 1

    def _load(self, path: Path) -> dict:
        if path in self._cache:
            return self._cache[path]
        
        csi_strings, xyz, cls = [], [], []
        with open(path) as f:
            for row in csv.DictReader(f):
                csi_strings.append(row["data"])
                xyz.append([float(row["x"]), float(row["y"]), float(row["z"])])
                cls.append(int(row["class"]))
                
        n = len(csi_strings)
        amp = np.zeros((n, 52), dtype=np.float32)
        for i, s in enumerate(csi_strings):
            s = s.strip().strip("[]")
            ints = np.array([int(v) for v in s.split(",") if v], dtype=np.int64)
            for j, sc in enumerate(self.VALID_SUBCARRIERS):
                if 2 * sc >= len(ints) or 2 * sc - 1 >= len(ints):
                    continue # safeguard
                re, im = ints[2 * sc], ints[2 * sc - 1]
                amp[i, j] = np.hypot(re, im)
                
        out = {"amp": amp, "xyz": np.asarray(xyz), "cls": np.asarray(cls)}
        self._cache[path] = out
        return out

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, i: int):
        path, start = self.samples[i]
        d = self._load(path)
        amp = d["amp"][start:start + self.window]
        xyz = d["xyz"][start:start + self.window]
        cls = d["cls"][start:start + self.window]

        # 1. Differential CSI (subtract class 0 background)
        bg_mask = cls == 0
        base = amp[bg_mask].mean(0) if bg_mask.any() else amp.mean(0)
        d_csi = (amp - base[None]) / (base.mean() + 1e-9)
        csi_in = np.stack([d_csi.T, d_csi.T], axis=0).astype(np.float32) # [2, 52, 50]

        # 2. Center Coordinates (Approximate 3DO room center is X=4.0, Y=3.0)
        px, py = xyz[-1, 0] - 4.0, xyz[-1, 1] - 3.0
        px = np.clip(px, -4.5, 4.5)
        py = np.clip(py, -4.5, 4.5)
        
        coords = [(float(px), float(py))] if cls[-1] > 0 else []

        # 3. Blank Map (3DO has no LiDAR walls)
        map_in = np.zeros((1, GRID, GRID), dtype=np.float32)
        heat = render_heatmap(np.asarray(coords) if coords else np.zeros((0, 2)))

        item = {
            "map_in": map_in,
            "csi_in": csi_in,
            "heatmap_gt": heat[None],
            "tx_rel": self.tx_rel,
            "coords_gt": np.asarray(coords, dtype=np.float32).reshape(-1, 2),
            "n_targets": len(coords),
        }
        if torch is not None:
            return {k: (torch.from_numpy(np.ascontiguousarray(v)) if isinstance(v, np.ndarray) else v) for k, v in item.items()}
        return item


# ======================================================================================
# 3) Synthetic Fallback Dataset
# ======================================================================================
class MultiTargetDataset(_Base):
    """Synthetic fallback (kept for compatibility)."""
    def __init__(self, n_samples: int = 1000, seed: int = 0, max_targets: int = 4):
        self.n, self.seed, self.max_targets = n_samples, seed, max_targets

    def __len__(self) -> int:
        return self.n

    def __getitem__(self, i: int):
        rng = np.random.default_rng([self.seed, i])
        n_humans = int(rng.integers(0, self.max_targets + 1))
        coords = []
        for _ in range(n_humans):
            x, y = rng.uniform(-4, 4, 2)
            coords.append((x, y))
            
        map_in = np.zeros((1, GRID, GRID), dtype=np.float32)
        heat = render_heatmap(np.asarray(coords) if coords else np.zeros((0, 2)))
        csi_in = rng.normal(0, 1, (2, 52, 50)).astype(np.float32) # Fake noise
        
        item = {
            "map_in": map_in,
            "csi_in": csi_in,
            "heatmap_gt": heat[None],
            "tx_rel": np.array([5.0, 0.0], dtype=np.float32),
            "coords_gt": np.asarray(coords, dtype=np.float32).reshape(-1, 2),
            "n_targets": len(coords),
        }
        if torch is not None:
            return {k: (torch.from_numpy(np.ascontiguousarray(v)) if isinstance(v, np.ndarray) else v) for k, v in item.items()}
        return item

    def sequence(self, k: int, n_frames: int = 30):
        seq = {"csi": [], "heat": [], "gt_xy": [], "gt_ids": [], "map_in": np.zeros((1, GRID, GRID), np.float32), "tx_rel": np.array([5.0, 0.0], np.float32)}
        rng = np.random.default_rng([self.seed, k])
        for f in range(n_frames):
            it = self.__getitem__(k * 100 + f)
            seq["csi"].append(it["csi_in"].numpy())
            seq["heat"].append(it["heatmap_gt"].numpy())
            seq["gt_xy"].append(it["coords_gt"].numpy())
            seq["gt_ids"].append(np.arange(len(it["coords_gt"])))
        seq["csi"] = np.stack(seq["csi"])
        return seq

def collate_multitarget(batch):
    out = {k: torch.stack([b[k] for b in batch]) for k in ("map_in", "csi_in", "heatmap_gt", "tx_rel")}
    out["coords_gt"] = [b["coords_gt"] for b in batch]
    out["n_targets"] = torch.tensor([b["n_targets"] for b in batch])
    return out


# ======================================================================================
# 4) Peak Extraction & Metrics
# ======================================================================================
def assign(cost: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    if cost.size == 0: return np.array([], int), np.array([], int)
    if _scipy_lsa is not None:
        return np.asarray(_scipy_lsa(cost)[0]), np.asarray(_scipy_lsa(cost)[1])
    return np.array([]), np.array([])

def _peaks_from_mask(h: np.ndarray, keep: np.ndarray, kernel: int, topk: int, refine: bool) -> np.ndarray:
    rr, cc = np.nonzero(keep)
    order = np.argsort(-h[rr, cc])
    rr, cc = rr[order], cc[order]
    xs, ys = cell_centres()
    out, taken = [], []
    for r, c in zip(rr, cc):
        if any(abs(r - r2) <= kernel // 2 and abs(c - c2) <= kernel // 2 for r2, c2 in taken): continue
        taken.append((r, c))
        if refine:
            r0, r1, c0, c1 = max(r - 1, 0), min(r + 2, GRID), max(c - 1, 0), min(c + 2, GRID)
            w = h[r0:r1, c0:c1]
            x = float((w.sum(0) * xs[c0:c1]).sum() / w.sum())
            y = float((w.sum(1) * ys[r0:r1]).sum() / w.sum())
        else:
            x, y = float(xs[c]), float(ys[r])
        out.append((x, y, float(h[r, c])))
        if len(out) >= topk: break
    return np.array(out, dtype=np.float64).reshape(-1, 3)

def extract_peaks(heat, thr: float = 0.4, kernel: int = 5, topk: int = 8, refine: bool = True) -> List[np.ndarray]:
    if torch is not None and torch.is_tensor(heat):
        hm = F.max_pool2d(heat, kernel, stride=1, padding=kernel // 2)
        keep = ((heat == hm) & (heat > thr)).squeeze(1).cpu().numpy()
        h = heat.squeeze(1).detach().cpu().numpy()
    else:
        h = np.asarray(heat)[:, 0]
        keep = np.zeros_like(h, dtype=bool)
    return [_peaks_from_mask(h[i].astype(np.float64), keep[i], kernel, topk, refine) for i in range(len(h))]

def match_points(pred: np.ndarray, gt: np.ndarray, dmax: float) -> List[Tuple[int, int, float]]:
    if len(pred) == 0 or len(gt) == 0: return []
    D = np.linalg.norm(pred[:, None, :] - gt[None], axis=2)
    r, c = assign(np.where(D <= dmax, D, 1e6))
    return [(int(i), int(j), float(D[i, j])) for i, j in zip(r, c) if D[i, j] <= dmax]

class DetectionMeter:
    def __init__(self, dmax: float = 1.0):
        self.dmax, self.tp, self.fp, self.fn, self.err = dmax, 0, 0, 0, []
    def add(self, pred_xy, gt_xy):
        m = match_points(np.asarray(pred_xy).reshape(-1, 2), np.asarray(gt_xy).reshape(-1, 2), self.dmax)
        self.tp += len(m)
        self.fp += len(pred_xy) - len(m)
        self.fn += len(gt_xy) - len(m)
        self.err += [d for _, _, d in m]
    def summary(self):
        p = self.tp / max(self.tp + self.fp, 1)
        r = self.tp / max(self.tp + self.fn, 1)
        return {"precision": p, "recall": r, "f1": 2 * p * r / max(p + r, 1e-9),
                "mean_err_m": float(np.mean(self.err)) if self.err else float("nan"),
                "median_err_m": float(np.median(self.err)) if self.err else float("nan")}


# ======================================================================================
# 5) Tracker
# ======================================================================================
class KalmanFilter2D:
    def __init__(self, xy, dt=FRAME_DT, q_acc=1.0, r_meas=0.3):
        self.x = np.array([xy[0], xy[1], 0.0, 0.0])
        self.P = np.diag([r_meas**2, r_meas**2, 1.0, 1.0])
        self.F = np.array([[1, 0, dt, 0], [0, 1, 0, dt], [0, 0, 1, 0], [0, 0, 0, 1]], float)
        self.H = np.array([[1, 0, 0, 0], [0, 1, 0, 0]], float)
        g = np.array([[dt**4/4, dt**3/2], [dt**3/2, dt**2]])
        self.Q = q_acc * np.block([[g[0,0]*np.eye(2), g[0,1]*np.eye(2)], [g[1,0]*np.eye(2), g[1,1]*np.eye(2)]])
        self.R = (r_meas**2) * np.eye(2)
    def predict(self):
        self.x = self.F @ self.x; self.P = self.F @ self.P @ self.F.T + self.Q
        return self.x[:2].copy()
    def update(self, z):
        y = np.asarray(z, float) - self.H @ self.x
        S = self.H @ self.P @ self.H.T + self.R
        K = self.P @ self.H.T @ np.linalg.inv(S)
        self.x = self.x + K @ y; self.P = (np.eye(4) - K @ self.H) @ self.P
        return self.x[:2].copy()

@dataclass
class Track:
    id: int
    kf: KalmanFilter2D
    hits: int = 1
    lost: int = 0
    confirmed: bool = False

class SpatialSORTTracker:
    def __init__(self, dt=FRAME_DT, max_dist=1.5, n_init=2, max_lost=5):
        self.dt, self.max_dist, self.n_init, self.max_lost = dt, max_dist, n_init, max_lost
        self.tracks, self._next_id = [], 1
    def update(self, detections):
        det = np.asarray(detections, float).reshape(-1, 2)
        preds = np.array([t.kf.predict() for t in self.tracks]).reshape(-1, 2)
        matched_t, matched_d = set(), set()
        if len(self.tracks) and len(det):
            D = np.linalg.norm(preds[:, None, :] - det[None], axis=2)
            r, c = assign(np.where(D <= self.max_dist, D, 1e6))
            for i, j in zip(r, c):
                if D[i, j] <= self.max_dist:
                    t = self.tracks[i]
                    t.kf.update(det[j]); t.hits += 1; t.lost = 0
                    t.confirmed = t.confirmed or t.hits >= self.n_init
                    matched_t.add(int(i)); matched_d.add(int(j))
        for i, t in enumerate(self.tracks):
            if i not in matched_t: t.lost += 1
        for j in range(len(det)):
            if j not in matched_d:
                self.tracks.append(Track(self._next_id, KalmanFilter2D(det[j], self.dt), confirmed=self.n_init <= 1))
                self._next_id += 1
        self.tracks = [t for t in self.tracks if t.lost <= self.max_lost]
        return [{"id": t.id, "x": float(t.kf.x[0]), "y": float(t.kf.x[1])} for t in self.tracks if t.confirmed]


# ======================================================================================
# 6) Neural Network
# ======================================================================================
if torch is not None:
    from csi_signal_extractor import CBAM, CSISignalExtractor

    def _conv(i, o, s=1):
        return nn.Sequential(nn.Conv2d(i, o, 3, s, 1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True))

    class MapEncoder(nn.Module):
        def __init__(self, in_ch=1, emb=128):
            super().__init__()
            self.stem = nn.Sequential(_conv(in_ch + 2, 16), _conv(16, 16))
            self.d1, self.d2, self.d3 = _conv(16, 32, 2), _conv(32, 64, 2), _conv(64, 128, 2)
            self.fc = nn.Linear(128, emb)
        def forward(self, m):
            B, _, H, W = m.shape
            yy, xx = torch.meshgrid(torch.linspace(-1, 1, H, device=m.device), torch.linspace(-1, 1, W, device=m.device), indexing="ij")
            x = torch.cat([m, torch.stack([xx, yy]).unsqueeze(0).expand(B, -1, -1, -1).to(m.dtype)], dim=1)
            s0 = self.stem(x); s1 = self.d1(s0); s3 = self.d3(self.d2(s1))
            return self.fc(s3.mean(dim=(2, 3))), s0, s1

    class HeatmapDecoder(nn.Module):
        def __init__(self, emb=128, c=32):
            super().__init__()
            self.c = c
            self.seed = nn.Linear(emb, c * 25 * 25)
            self.up1 = nn.Sequential(nn.ConvTranspose2d(c, c, 4, 2, 1), nn.BatchNorm2d(c), nn.ReLU(inplace=True))
            self.mix1 = _conv(c + 32, c)
            self.up2 = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)
            self.deconv = nn.Sequential(nn.ConvTranspose2d(c + 16, c, 3, 1, 1), nn.BatchNorm2d(c), nn.ReLU(inplace=True))
            self.out = nn.Conv2d(c, 1, 1)
            nn.init.constant_(self.out.bias, -4.0)
        def forward(self, f, s0, s1):
            x = F.relu(self.seed(f)).view(f.size(0), self.c, 25, 25)
            x = self.mix1(torch.cat([self.up1(x), s1], dim=1))
            x = self.deconv(torch.cat([self.up2(x), s0], dim=1))
            return torch.sigmoid(self.out(x))

    class MultiTargetFusionNet(nn.Module):
        def __init__(self, csi_channels=2, map_channels=1, emb=128, use_tx_pos=True):
            super().__init__()
            self.use_tx_pos = use_tx_pos
            self.csi_enc = CSISignalExtractor(in_channels=csi_channels, feature_dim=emb)
            self.map_enc = MapEncoder(map_channels, emb)
            self.tx_mlp = nn.Sequential(nn.Linear(2, 32), nn.ReLU(inplace=True), nn.Linear(32, 32)) if use_tx_pos else None
            self.film = nn.Sequential(nn.Linear(emb + (32 if use_tx_pos else 0), 256), nn.ReLU(inplace=True), nn.Linear(256, 2 * emb))
            nn.init.zeros_(self.film[-1].weight); nn.init.zeros_(self.film[-1].bias)
            self.decoder = HeatmapDecoder(emb)
        def forward(self, map_in, csi_in, tx_rel=None):
            f_csi = self.csi_enc(csi_in)
            g_map, s0, s1 = self.map_enc(map_in)
            cond = g_map
            if self.use_tx_pos:
                cond = torch.cat([g_map, self.tx_mlp(tx_rel / 10.0)], dim=1)
            d_gamma, beta = self.film(cond).chunk(2, dim=1)
            return self.decoder((1.0 + d_gamma) * f_csi + beta, s0, s1)

    class FocalMSELoss(nn.Module):
        def __init__(self, alpha=2.0, beta=4.0, threshold=0.5, scale=1.0):
            super().__init__()
            self.alpha, self.beta, self.threshold, self.scale = alpha, beta, threshold, scale
        def forward(self, pred, target):
            pos = (1.0 - pred) ** self.alpha * (pred - target) ** 2
            neg = pred ** self.beta * pred ** 2
            return self.scale * torch.where(target >= self.threshold, pos, neg).mean()


# ======================================================================================
# 7) Training and Evaluation
# ======================================================================================
def _detect(model, ds, device, thr, kernel, n=None):
    sub = torch.utils.data.Subset(ds, range(min(n or len(ds), len(ds))))
    meter = DetectionMeter()
    model.eval()
    with torch.no_grad():
        for b in DataLoader(sub, batch_size=32, shuffle=False, collate_fn=collate_multitarget):
            heat = model(b["map_in"].to(device), b["csi_in"].to(device), b["tx_rel"].to(device))
            for peaks, gt in zip(extract_peaks(heat, thr, kernel), b["coords_gt"]):
                meter.add(peaks[:, :2], gt.numpy())
    return meter.summary()

def train_and_evaluate(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(args.seed)
    
    if args.data:
        ds_tr = ThreeDODataset(args.data, split="train", max_samples=args.train_samples)
        ds_va = ThreeDODataset(args.data, split="val", max_samples=args.val_samples)
        ds_te = ThreeDODataset(args.data, split="test", max_samples=args.val_samples)
    else:
        ds_tr = MultiTargetDataset(args.train_samples, args.seed)
        ds_va = MultiTargetDataset(args.val_samples, args.seed + 10_000)
        ds_te = MultiTargetDataset(args.val_samples, args.seed + 20_000)
        
    loader = DataLoader(ds_tr, batch_size=args.batch, shuffle=True, num_workers=args.workers, collate_fn=collate_multitarget, drop_last=True)
    model = MultiTargetFusionNet(use_tx_pos=not args.no_tx_pos).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=args.epochs * len(loader))
    crit = FocalMSELoss(2.0, 4.0, scale=args.loss_scale)
    
    print(f"[model] {sum(p.numel() for p in model.parameters()):,} parameters on {device}")

    best_f1, best_state = -1.0, None
    for epoch in range(1, args.epochs + 1):
        model.train()
        t0, total = time.time(), 0.0
        for b in loader:
            heat = model(b["map_in"].to(device), b["csi_in"].to(device), b["tx_rel"].to(device))
            loss = crit(heat, b["heatmap_gt"].to(device))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            sched.step()
            total += loss.item()
            
        v = _detect(model, ds_va, device, args.det_thr, args.nms_kernel, n=min(args.val_samples, 200))
        print(f"epoch {epoch:02d} | {time.time() - t0:5.0f}s | loss {total / max(len(loader),1):.4f} | val P {v['precision']:.2f} R {v['recall']:.2f} F1 {v['f1']:.2f} | error {v['median_err_m']:.2f} m")
        
        if v["f1"] > best_f1:
            best_f1, best_state = v["f1"], {k: x.detach().clone() for k, x in model.state_dict().items()}
            torch.save({"model": best_state, "config": {"use_tx_pos": not args.no_tx_pos, "det_thr": args.det_thr}}, args.out)
            
    model.load_state_dict(best_state)
    print(f"\n[test] best model saved to {args.out}")
    res = _detect(model, ds_te, device, args.det_thr, args.nms_kernel)
    print(f"  detection [test] P {res['precision']:.2f} R {res['recall']:.2f} F1 {res['f1']:.2f} | error mean {res['mean_err_m']:.2f} m median {res['median_err_m']:.2f} m")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", help="Path to 3DO dataset root (contains d1, d2, d3)")
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--train-samples", type=int, default=4000)
    ap.add_argument("--val-samples", type=int, default=400)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--loss-scale", type=float, default=100.0)
    ap.add_argument("--det-thr", type=float, default=0.4)
    ap.add_argument("--nms-kernel", type=int, default=5, choices=[3, 5])
    ap.add_argument("--no-tx-pos", action="store_true")
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="multitarget_3do.pt")
    args = ap.parse_args()
    train_and_evaluate(args)

if __name__ == "__main__":
    main()