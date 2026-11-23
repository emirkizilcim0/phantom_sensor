"""
train_localization.py: device-free person LOCALISATION from Wi-Fi CSI.
"""

from __future__ import annotations
import argparse, copy, itertools, math, re, tempfile, threading, time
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

if __package__:
    from .presence_fusion import FusionConfig, PresenceFusion
else:
    from presence_fusion import FusionConfig, PresenceFusion

# Same interference recordings the HumanDetector trains on. Both models must see them,
# otherwise one model's false alarms are exactly what the other one is asked to catch.
DEFAULT_HARD_NEGATIVES = ("d2/b2", "d3/b2")

SUBCARRIERS = list(range(6, 32)) + list(range(33, 59))
N_SC = len(SUBCARRIERS)
FS_HZ = 100.0
CALIB_SECONDS = 120.0
KIND_TO_CLASS = {"b": 0, "w": 1, "s": 1, "l": 1}
SMOOTH_K = 5

def parse_packet(sample: Sequence[float]) -> np.ndarray:
    s = np.asarray(sample, dtype=np.float32)
    k = np.asarray(SUBCARRIERS)
    return np.hypot(s[2 * k], s[2 * k - 1]).astype(np.float32)

def _read_table(path: Path, cols: Sequence[str]) -> Dict[str, np.ndarray]:
    try:
        import pandas as pd
        df = pd.read_csv(path, usecols=list(cols))
        return {c: df[c].to_numpy() for c in cols}
    except ImportError:
        import csv
        out: Dict[str, list] = {c: [] for c in cols}
        with open(path, newline="") as f:
            for row in csv.DictReader(f):
                for c in cols:
                    out[c].append(row[c])
        return {c: np.asarray(v) for c, v in out.items()}

@dataclass
class Rec:
    day: int
    kind: str
    idx: int
    amp: np.ndarray
    cls: np.ndarray
    xyz: np.ndarray

    @property
    def name(self) -> str:
        return f"d{self.day}/{self.kind}{self.idx}"

def load_recordings(root: str, days: Sequence[int] = (1, 2, 3), verbose: bool = True) -> List[Rec]:
    recs: List[Rec] = []
    for day in days:
        d = Path(root) / f"d{day}"
        if not d.is_dir():
            continue
        for p in sorted(d.iterdir()):
            m = re.fullmatch(r"([wslb])(\d+)", p.name)
            if not (m and p.is_dir()):
                continue
            npy, csv = p / "csiposreg_complex.npy", p / "csiposreg.csv"
            if not csv.exists():
                continue
            has_npy = npy.exists()
            tab = _read_table(csv, ["class", "x", "y", "z"] + ([] if has_npy else ["data"]))
            if has_npy:
                amp = np.abs(np.load(npy)).astype(np.float32)
            else:
                amp = np.stack([parse_packet(np.array(str(s).strip()[1:-1].split(","), dtype=np.float32)) for s in tab["data"]])
            xyz = np.stack([tab["x"], tab["y"], tab["z"]], axis=1).astype(np.float64)
            n = min(len(amp), len(xyz))
            recs.append(Rec(day, m.group(1), int(m.group(2)), amp[:n], (tab["class"][:n] > 0).astype(np.int64), xyz[:n]))
    if not recs:
        raise FileNotFoundError(f"no d1/d2/d3 recordings under '{root}'")
    if verbose:
        print(f"[data] {len(recs)} recordings, {sum(len(r.amp) for r in recs):,} packets")
    return recs

def detect_pos_scale(recs: Sequence[Rec]) -> float:
    pts = np.concatenate([r.xyz[r.cls > 0, :2] for r in recs if (r.cls > 0).any()])
    span = float(np.ptp(pts, axis=0).max())
    if span > 600: return 0.001
    if span > 60: return 0.01
    return 1.0

def _slice_rec(r: Rec, a: int, b: int) -> Rec:
    return Rec(r.day, r.kind, r.idx, r.amp[a:b], r.cls[a:b], r.xyz[a:b])

def split_recordings(recs: List[Rec], train_days: Sequence[int] = (1,), test_days: Optional[Sequence[int]] = None,
                     hard_negatives: Sequence[str] = (), hn_val_frac: float = 0.2, hn_gap: int = 200) -> Tuple[List[Rec], List[Rec], Dict[str, List[Rec]], Dict[int, np.ndarray]]:
    n_cal = int(CALIB_SECONDS * FS_HZ)
    hard_neg = set(hard_negatives)
    bg: Dict[int, np.ndarray] = {}
    out: List[Rec] = []
    for r in recs:
        if r.kind == "b" and r.idx == 1 and r.day not in bg and len(r.amp) > n_cal + 500:
            bg[r.day] = r.amp[:n_cal].mean(0)
            r = Rec(r.day, r.kind, r.idx, r.amp[n_cal:], r.cls[n_cal:], r.xyz[n_cal:])
        out.append(r)
    train, val, tests = [], [], {}
    for r in out:
        if r.name in hard_neg:
            # Interference recordings: first part trains, last part is held out so the presence
            # threshold is chosen on data that contains interference. The gap keeps windows apart.
            cut = int(len(r.amp) * (1.0 - hn_val_frac))
            if hn_val_frac > 0 and cut - hn_gap > 0 and len(r.amp) - cut > 0:
                train.append(_slice_rec(r, 0, cut - hn_gap))
                val.append(_slice_rec(r, cut, len(r.amp)))
            else:
                train.append(r)
            continue
        if r.day in train_days:
            if r.kind == "b":
                part = {1: "train", 2: "val"}.get(r.idx, "test")
            else:
                part = "train" if r.idx <= 3 else "val" if r.idx == 4 else "test"
            if part == "train": train.append(r)
            elif part == "val": val.append(r)
            else: tests.setdefault(f"test_d{r.day}", []).append(r)
        elif test_days is None or r.day in test_days:
            tests.setdefault(f"test_d{r.day}", []).append(r)
    return train, val, tests, bg

@dataclass
class Frame:
    cx: float
    cy: float
    half: float
    grid: int = 64

    @property
    def cell(self) -> float:
        return 2 * self.half / self.grid

    def centres(self) -> Tuple[np.ndarray, np.ndarray]:
        c = (np.arange(self.grid) + 0.5) * self.cell - self.half
        return c + self.cx, c + self.cy

    def to_dict(self) -> Dict[str, float]:
        return {"cx": self.cx, "cy": self.cy, "half": self.half, "grid": self.grid}

    @staticmethod
    def from_dict(d) -> "Frame":
        return Frame(float(d["cx"]), float(d["cy"]), float(d["half"]), int(d["grid"]))

def fit_frame(recs: Sequence[Rec], pos_scale: float, grid: int = 64, margin: float = 0.5, min_half: float = 2.0) -> Frame:
    pts = np.concatenate([r.xyz[r.cls > 0, :2] for r in recs if (r.cls > 0).any()]) * pos_scale
    c = (pts.min(0) + pts.max(0)) / 2
    half = max(float(np.abs(pts - c).max()) + margin, min_half)
    return Frame(float(c[0]), float(c[1]), half, grid)

def csi_features(win: np.ndarray, bg: np.ndarray) -> np.ndarray:
    d = (win - bg[None]) / (float(bg.mean()) + 1e-6)
    m = win / (win.mean(axis=0, keepdims=True) + 1e-6) - 1.0
    return np.clip(np.stack([d.T, m.T]), -5.0, 5.0).astype(np.float32)

class WindowDataset(_Base):
    def __init__(self, recs: Sequence[Rec], bg_for: Dict[int, np.ndarray], pos_scale: float, window: int = 100, stride: int = 25, augment: bool = False):
        self.recs, self.bg_for, self.pos_scale, self.window, self.augment = list(recs), bg_for, pos_scale, window, augment
        idx, pres, xy = [], [], []
        for i, r in enumerate(self.recs):
            s = np.arange(0, len(r.amp) - window + 1, stride)
            if len(s) == 0: continue
            p = (r.cls > 0).astype(np.float64)
            cp = np.concatenate([[0.0], np.cumsum(p)])
            cxy = np.concatenate([np.zeros((1, 2)), np.cumsum(r.xyz[:, :2] * pos_scale * p[:, None], axis=0)])
            cnt = cp[s + window] - cp[s]
            idx.append(np.column_stack([np.full(len(s), i), s]))
            pres.append(cnt >= window / 2)
            xy.append((cxy[s + window] - cxy[s]) / np.maximum(cnt, 1.0)[:, None])
        self.index = np.concatenate(idx).astype(np.int64) if idx else np.zeros((0, 2), np.int64)
        self.present = np.concatenate(pres).astype(np.float32) if pres else np.zeros(0, np.float32)
        self.xy = np.concatenate(xy).astype(np.float32).reshape(-1, 2) if xy else np.zeros((0, 2), np.float32)
        self.rec_id = self.index[:, 0]

    def __len__(self) -> int:
        return len(self.index)

    def __getitem__(self, i: int):
        ri, s = self.index[i]
        r = self.recs[ri]
        bg = self.bg_for[r.day]
        if self.augment:
            rng = np.random.default_rng()
            s = int(np.clip(s + rng.integers(-self.window // 8, self.window // 8 + 1), 0, len(r.amp) - self.window))
            win = r.amp[s:s + self.window] * rng.uniform(0.85, 1.15) * (1.0 + rng.normal(0, 0.02, N_SC))
            drift = np.convolve(rng.normal(0, 0.04, N_SC + 8), np.ones(9) / 9, mode="valid")
            bg = bg * (1.0 + drift)
        else:
            win = r.amp[s:s + self.window]
        x = csi_features(win, bg)
        if self.augment:
            x = x + rng.normal(0, 0.03, x.shape).astype(np.float32)
            x[:, rng.random(N_SC) < 0.08, :] = 0.0
        item = (x, np.float32(self.present[i]), self.xy[i])
        return tuple(torch.as_tensor(v) for v in item) if torch is not None else item

def roc_auc(y: np.ndarray, s: np.ndarray) -> float:
    y, s = np.asarray(y).astype(int), np.asarray(s, float)
    npos, nneg = int((y == 1).sum()), int((y == 0).sum())
    if npos == 0 or nneg == 0: return float("nan")
    _, inv, cnt = np.unique(s, return_inverse=True, return_counts=True)
    ranks = (np.cumsum(cnt) - (cnt - 1) / 2.0)[inv]
    return float((ranks[y == 1].sum() - npos * (npos + 1) / 2.0) / (npos * nneg))

def presence_report(y: np.ndarray, p: np.ndarray, thr: float) -> Dict[str, float]:
    y, pred = np.asarray(y).astype(int), (np.asarray(p) >= thr).astype(int)
    tp, fp, tn, fn = ((pred == 1) & (y == 1)).sum(), ((pred == 1) & (y == 0)).sum(), ((pred == 0) & (y == 0)).sum(), ((pred == 0) & (y == 1)).sum()
    return {"auc": roc_auc(y, p), "recall": float(tp / max(tp + fn, 1)), "false_alarm": float(fp / max(fp + tn, 1))}

def best_threshold(y: np.ndarray, p: np.ndarray) -> float:
    cand = np.unique(np.quantile(p, np.linspace(0.02, 0.98, 120)))
    bal = []
    for t in cand:
        r = presence_report(y, p, t)
        bal.append(0.5 * (r["recall"] + 1 - r["false_alarm"]))
    return float(np.clip(cand[int(np.argmax(bal))], 0.2, 0.9))

def error_stats(e: np.ndarray) -> Dict[str, float]:
    e = np.asarray(e, float)
    if len(e) == 0: return {"mean": float("nan"), "median": float("nan"), "p90": float("nan"), "n": 0}
    return {"mean": float(e.mean()), "median": float(np.median(e)), "p90": float(np.quantile(e, 0.9)), "n": int(len(e))}

def smooth_positions(xy: np.ndarray, rec_id: np.ndarray, k: int = SMOOTH_K) -> np.ndarray:
    out = xy.copy()
    if k <= 1: return out
    h = k // 2
    for rid in np.unique(rec_id):
        sel = np.flatnonzero(rec_id == rid)
        if len(sel) < 2: continue
        pad = np.pad(xy[sel], ((h, h), (0, 0)), mode="edge")
        out[sel] = np.median(np.lib.stride_tricks.sliding_window_view(pad, k, axis=0), axis=-1)
    return out

def window_fingerprint(ds: WindowDataset) -> np.ndarray:
    out = np.zeros((len(ds), 2 * N_SC), np.float32)
    for i, (ri, s) in enumerate(ds.index):
        r = ds.recs[ri]
        x = csi_features(r.amp[s:s + ds.window], ds.bg_for[r.day])
        out[i] = np.r_[x[0].mean(axis=1), x[1].std(axis=1)]
    return out

def knn_baseline(train: WindowDataset, test: WindowDataset, k: int = 5, max_train: int = 20000, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    tr = np.flatnonzero(train.present > 0.5)
    tr = rng.choice(tr, min(max_train, len(tr)), replace=False)
    A, B = window_fingerprint(train)[tr], window_fingerprint(test)
    mu, sd = A.mean(0), A.std(0) + 1e-6
    A, B = (A - mu) / sd, (B - mu) / sd
    a2 = (A ** 2).sum(1)
    pred = np.zeros((len(B), 2))
    for i in range(0, len(B), 500):
        d = (B[i:i + 500] ** 2).sum(1)[:, None] + a2[None] - 2 * B[i:i + 500] @ A.T
        nn_idx = np.argpartition(d, min(k, d.shape[1] - 1), axis=1)[:, :k]
        pred[i:i + 500] = train.xy[tr][nn_idx].mean(axis=1)
    return pred

def assign(cost: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    if cost.size == 0: return np.array([], int), np.array([], int)
    if _scipy_lsa is not None:
        r, c = _scipy_lsa(cost)
        return np.asarray(r), np.asarray(c)
    return np.arange(min(cost.shape)), np.argmin(cost, axis=1)[:min(cost.shape)]

class KalmanFilter2D:
    def __init__(self, xy: Sequence[float], dt: float = 0.25, q_acc: float = 1.0, r_meas: float = 0.5, v0_std: float = 1.0):
        self.x = np.array([xy[0], xy[1], 0.0, 0.0])
        self.P = np.diag([r_meas ** 2, r_meas ** 2, v0_std ** 2, v0_std ** 2])
        self.F = np.array([[1, 0, dt, 0], [0, 1, 0, dt], [0, 0, 1, 0], [0, 0, 0, 1]], float)
        self.H = np.array([[1, 0, 0, 0], [0, 1, 0, 0]], float)
        g = np.array([[dt ** 4 / 4, dt ** 3 / 2], [dt ** 3 / 2, dt ** 2]])
        self.Q = q_acc * np.block([[g[0, 0] * np.eye(2), g[0, 1] * np.eye(2)], [g[1, 0] * np.eye(2), g[1, 1] * np.eye(2)]])
        self.R = (r_meas ** 2) * np.eye(2)

    def predict(self) -> np.ndarray:
        self.x = self.F @ self.x
        self.P = self.F @ self.P @ self.F.T + self.Q
        return self.x[:2].copy()

    def update(self, z: Sequence[float]) -> np.ndarray:
        y = np.asarray(z, float) - self.H @ self.x
        S = self.H @ self.P @ self.H.T + self.R
        K = self.P @ self.H.T @ np.linalg.inv(S)
        self.x = self.x + K @ y
        self.P = (np.eye(4) - K @ self.H) @ self.P
        return self.x[:2].copy()

@dataclass
class Track:
    id: int
    kf: KalmanFilter2D
    hits: int = 1
    lost: int = 0
    confirmed: bool = False

class SpatialSORTTracker:
    def __init__(self, dt: float = 0.25, max_dist: float = 1.5, n_init: int = 2, max_lost: int = 5, q_acc: float = 1.0, r_meas: float = 0.5):
        self.dt, self.max_dist, self.n_init, self.max_lost, self.q_acc, self.r_meas = dt, max_dist, n_init, max_lost, q_acc, r_meas
        self.tracks: List[Track] = []
        self._next = 1

    def update(self, detections: np.ndarray) -> List[Dict[str, float]]:
        det = np.asarray(detections, float).reshape(-1, 2)
        preds = np.array([t.kf.predict() for t in self.tracks]).reshape(-1, 2)
        used_t, used_d = set(), set()
        if len(self.tracks) and len(det):
            D = np.linalg.norm(preds[:, None, :] - det[None], axis=2)
            r, c = assign(np.where(D <= self.max_dist, D, 1e6))
            for i, j in zip(r, c):
                if D[i, j] <= self.max_dist:
                    t = self.tracks[i]
                    t.kf.update(det[j]); t.hits += 1; t.lost = 0
                    t.confirmed = t.confirmed or t.hits >= self.n_init
                    used_t.add(int(i)); used_d.add(int(j))
        for i, t in enumerate(self.tracks):
            if i not in used_t: t.lost += 1
        for j in range(len(det)):
            if j not in used_d:
                self.tracks.append(Track(self._next, KalmanFilter2D(det[j], self.dt, self.q_acc, self.r_meas), confirmed=self.n_init <= 1))
                self._next += 1
        self.tracks = [t for t in self.tracks if t.lost <= self.max_lost]
        return [{"id": t.id, "x": float(t.kf.x[0]), "y": float(t.kf.x[1]), "vx": float(t.kf.x[2]), "vy": float(t.kf.x[3]),
                 "hits": t.hits, "lost": t.lost} for t in self.tracks if t.confirmed]

class MotionGate:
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

@dataclass
class RoomFrame:
    theta_deg: float = 0.0
    tx: float = 0.0
    ty: float = 0.0

    def to_world(self, xy) -> np.ndarray:
        a = math.radians(self.theta_deg)
        R = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])
        return np.asarray(xy, float).reshape(-1, 2) @ R.T + np.array([self.tx, self.ty])

    def to_room(self, xy_world) -> np.ndarray:
        a = math.radians(self.theta_deg)
        R = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])
        return (np.asarray(xy_world, float).reshape(-1, 2) - np.array([self.tx, self.ty])) @ R

    @staticmethod
    def fit(room_pts: np.ndarray, world_pts: np.ndarray) -> "RoomFrame":
        A, B = np.asarray(room_pts, float), np.asarray(world_pts, float)
        ca, cb = A.mean(0), B.mean(0)
        U, _, Vt = np.linalg.svd((A - ca).T @ (B - cb))
        R = (U @ Vt).T
        if np.linalg.det(R) < 0:
            Vt[-1] *= -1
            R = (U @ Vt).T
        t = cb - R @ ca
        return RoomFrame(math.degrees(math.atan2(R[1, 0], R[0, 0])), float(t[0]), float(t[1]))

    @staticmethod
    def parse(text: str) -> "RoomFrame":
        v = [float(x) for x in text.split(",")]
        return RoomFrame(*v[:3])

if torch is not None:
    class _ChannelAttention(nn.Module):
        def __init__(self, channels: int, reduction: int = 8):
            super().__init__()
            h = max(channels // reduction, 1)
            self.mlp = nn.Sequential(nn.Linear(channels, h), nn.ReLU(inplace=True), nn.Linear(h, channels))

        def forward(self, x):
            w = torch.sigmoid(self.mlp(x.mean(dim=(2, 3))) + self.mlp(x.amax(dim=(2, 3))))
            return x * w.view(x.size(0), x.size(1), 1, 1)

    class _SpatialAttention(nn.Module):
        def __init__(self, k: int = 7):
            super().__init__()
            self.conv = nn.Conv2d(2, 1, k, padding=k // 2, bias=False)

        def forward(self, x):
            return x * torch.sigmoid(self.conv(torch.cat([x.mean(1, keepdim=True), x.amax(1, keepdim=True)], dim=1)))

    class CBAM(nn.Module):
        def __init__(self, channels: int, reduction: int = 8, kernel_size: int = 7):
            super().__init__()
            self.channel_att, self.spatial_att = _ChannelAttention(channels, reduction), _SpatialAttention(kernel_size)

        def forward(self, x):
            return self.spatial_att(self.channel_att(x))

    def _conv_bn(cin: int, cout: int) -> "nn.Sequential":
        return nn.Sequential(nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True))

    class CSISignalExtractor(nn.Module):
        def __init__(self, in_channels: int = 2, feature_dim: int = 128, gru_hidden: int = 192, seq_len: int = 10):
            super().__init__()
            self.seq_len = seq_len
            self.stage1 = nn.Sequential(_conv_bn(in_channels, 32), _conv_bn(32, 32), nn.MaxPool2d(2))
            self.stage2 = nn.Sequential(_conv_bn(32, 64), _conv_bn(64, 64), CBAM(64), nn.MaxPool2d(2))
            self.stage3 = nn.Sequential(_conv_bn(64, 96), CBAM(96), nn.AdaptiveAvgPool2d((6, seq_len)))
            self.gru = nn.GRU(96 * 6, gru_hidden, num_layers=1, batch_first=True)
            self.fc = nn.Linear(gru_hidden * 2, feature_dim)
            self.out_norm = nn.LayerNorm(feature_dim)

        def forward(self, x):
            x = self.stage3(self.stage2(self.stage1(x)))
            x = x.permute(0, 3, 1, 2).reshape(x.size(0), self.seq_len, -1)
            seq, last = self.gru(x)
            return self.out_norm(self.fc(torch.cat([last[-1], seq.mean(1)], dim=1)))

    def _coords(B: int, H: int, W: int, like: "torch.Tensor") -> "torch.Tensor":
        yy, xx = torch.meshgrid(torch.linspace(-1, 1, H, device=like.device), torch.linspace(-1, 1, W, device=like.device), indexing="ij")
        return torch.stack([xx, yy]).unsqueeze(0).expand(B, -1, -1, -1).to(like.dtype)

    class CsiLocalizer(nn.Module):
        def __init__(self, grid: int = 64, emb: int = 128, c: int = 64, dropout: float = 0.3):
            super().__init__()
            self.grid, self.g0, self.c = grid, grid // 4, c
            self.encoder = CSISignalExtractor(in_channels=2, feature_dim=emb)
            self.drop = nn.Dropout(dropout)
            self.presence = nn.Linear(emb, 1)
            self.seed = nn.Linear(emb, c * self.g0 * self.g0)
            self.up1 = nn.Sequential(nn.ConvTranspose2d(c + 2, c, 4, 2, 1), nn.BatchNorm2d(c), nn.ReLU(inplace=True))
            self.up2 = nn.Sequential(nn.ConvTranspose2d(c + 2, 32, 4, 2, 1), nn.BatchNorm2d(32), nn.ReLU(inplace=True))
            self.out = nn.Conv2d(32 + 2, 1, 1)

        def forward(self, x):
            z = self.drop(self.encoder(x))
            B = z.size(0)
            h = F.relu(self.seed(z)).view(B, self.c, self.g0, self.g0)
            h = self.up1(torch.cat([h, _coords(B, self.g0, self.g0, h)], dim=1))
            h = self.up2(torch.cat([h, _coords(B, 2 * self.g0, 2 * self.g0, h)], dim=1))
            logits = self.out(torch.cat([h, _coords(B, self.grid, self.grid, h)], dim=1)).squeeze(1)
            return logits, self.presence(z).squeeze(1)

    def soft_argmax(logits: "torch.Tensor", frame: Frame) -> "torch.Tensor":
        p = F.softmax(logits.flatten(1), dim=1).view_as(logits)
        xs, ys = (torch.as_tensor(c, dtype=logits.dtype, device=logits.device) for c in frame.centres())
        return torch.stack([(p.sum(1) * xs).sum(1), (p.sum(2) * ys).sum(1)], dim=1)

    def gaussian_target(xy: "torch.Tensor", frame: Frame, sigma_m: float) -> "torch.Tensor":
        xs, ys = (torch.as_tensor(c, dtype=xy.dtype, device=xy.device) for c in frame.centres())
        s = max(sigma_m, 1.2 * frame.cell)
        d2 = (xs[None, None, :] - xy[:, 0, None, None]) ** 2 + (ys[None, :, None] - xy[:, 1, None, None]) ** 2
        g = torch.exp(-d2 / (2 * s * s))
        return g / g.sum(dim=(1, 2), keepdim=True).clamp(min=1e-9)

    def localization_loss(logits, pres_logit, present, xy, frame: Frame, sigma_m: float = 0.5, pos_weight: float = 1.0):
        l_pres = F.binary_cross_entropy_with_logits(pres_logit, present, pos_weight=torch.tensor(pos_weight, device=present.device))
        n = present.sum().clamp(min=1.0)
        ce = -(gaussian_target(xy, frame, sigma_m).flatten(1) * F.log_softmax(logits.flatten(1), dim=1)).sum(1)
        l_ce = (ce * present).sum() / n
        l_reg = (F.smooth_l1_loss(soft_argmax(logits, frame) / frame.half, xy / frame.half, reduction="none").sum(1) * present).sum() / n
        return l_pres + l_ce + 5.0 * l_reg, {"presence": float(l_pres), "heat": float(l_ce), "reg": float(l_reg)}

    @torch.no_grad()
    def decode(logits: "torch.Tensor", frame: Frame, radius: int = 2) -> np.ndarray:
        p = F.softmax(logits.flatten(1), dim=1).view_as(logits).cpu().numpy()
        xs, ys = frame.centres()
        out = np.zeros((len(p), 2))
        for i, h in enumerate(p):
            r, c = np.unravel_index(np.argmax(h), h.shape)
            r0, r1, c0, c1 = max(r - radius, 0), min(r + radius + 1, h.shape[0]), max(c - radius, 0), min(c + radius + 1, h.shape[1])
            w = h[r0:r1, c0:c1]
            out[i] = ((w.sum(0) * xs[c0:c1]).sum() / w.sum(), (w.sum(1) * ys[r0:r1]).sum() / w.sum())
        return out

    @torch.no_grad()
    def predict(model, loader, frame: Frame, device) -> Tuple[np.ndarray, np.ndarray]:
        model.eval()
        probs, xy = [], []
        for x, *_ in loader:
            logits, pres = model(x.to(device))
            probs.append(torch.sigmoid(pres).cpu().numpy())
            xy.append(decode(logits, frame))
        return np.concatenate(probs), np.concatenate(xy)

    @torch.no_grad()
    def ema_update(ema: "nn.Module", model: "nn.Module", decay: float) -> None:
        for (_, ve), (_, v) in zip(ema.state_dict().items(), model.state_dict().items()):
            if v.dtype.is_floating_point:
                ve.mul_(decay).add_(v.detach(), alpha=1.0 - decay)
            else:
                ve.copy_(v)

def evaluate_split(model, frame: Frame, ds: WindowDataset, thr: float, device, batch: int = 128, with_knn: Optional[WindowDataset] = None) -> Dict:
    prob, xy = predict(model, DataLoader(ds, batch_size=batch, shuffle=False), frame, device)
    pres = ds.present > 0.5
    err = np.linalg.norm(xy - ds.xy, axis=1)
    err_s = np.linalg.norm(smooth_positions(xy, ds.rec_id) - ds.xy, axis=1)
    out = {"windows": len(ds), "presence": presence_report(ds.present, prob, thr), "loc": error_stats(err[pres]),
           "loc_smooth": error_stats(err_s[pres]), "loc_detected": error_stats(err[pres & (prob >= thr)])}
    if with_knn is not None and pres.any():
        out["baseline_knn"] = error_stats(np.linalg.norm(knn_baseline(with_knn, ds) - ds.xy, axis=1)[pres])
    return out

def print_results(results: Dict[str, Dict], mean_baseline: Optional[Dict[str, Dict]] = None) -> None:
    print(f"\n{'split':9s} {'windows':>8s} {'AUC':>6s} {'recall':>7s} {'false-al.':>9s} | position error in metres: median  mean   p90 | smoothed median | kNN median | mean-pos median")
    for name, r in results.items():
        e, p = r["loc"], r["presence"]
        kn = f"{r['baseline_knn']['median']:10.2f}" if "baseline_knn" in r else f"{'-':>10s}"
        mp = f"{mean_baseline[name]['median']:15.2f}" if mean_baseline and name in mean_baseline else ""
        print(f"{name:9s} {r['windows']:8d} {p['auc']:6.3f} {p['recall']:7.3f} {p['false_alarm']:9.3f} | {'':25s}{e['median']:6.2f} {e['mean']:5.2f} {e['p90']:5.2f} "
              f"| {r['loc_smooth']['median']:16.2f} | {kn} | {mp}")

def build_datasets(recs, args, calib: str = "day"):
    pos_scale = args.pos_scale or detect_pos_scale(recs)
    train, val, tests, bg = split_recordings(recs, args.train_days, args.test_days,
                                             getattr(args, "hard_negatives", None) or (), getattr(args, "hn_val_frac", 0.2))
    bg_for = {d: (bg[d] if calib == "day" else bg[args.train_days[0]]) for d in bg}
    missing = {r.day for r in train + val + [x for v in tests.values() for x in v]} - set(bg)
    if missing:
        raise ValueError(f"no usable b1 (empty-room) recording for day(s) {sorted(missing)}: needed for calibration")
    return pos_scale, train, val, tests, bg_for

def train_main(args) -> None:
    if torch is None:
        raise SystemExit("PyTorch is required for training")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    root = args.data
    if args.fake:
        root = tempfile.mkdtemp(prefix="fake3do_pos_")
        make_fake_3do_pos(root, n=15000)
        print(f"[fake] generated {root}")
    recs = load_recordings(root)
    pos_scale, train, val, tests, bg_for = build_datasets(recs, args)
    frame = fit_frame(train, pos_scale, args.grid)
    print(f"[frame] centre ({frame.cx:.2f}, {frame.cy:.2f}) m, half {frame.half:.2f} m, {frame.grid}x{frame.grid} cells")
    ds_tr = WindowDataset(train, bg_for, pos_scale, args.window, args.stride, augment=True)
    ds_va = WindowDataset(val, bg_for, pos_scale, args.window, args.eval_stride or args.window // 2)
    n_pos, n_neg = int(ds_tr.present.sum()), int((ds_tr.present < 0.5).sum())
    print(f"[data] train windows {len(ds_tr)} (person {n_pos}, empty {n_neg}); val {len(ds_va)}; test recordings {({k: len(v) for k, v in tests.items()})}")
    pos_weight = n_neg / max(n_pos, 1)
    loader = DataLoader(ds_tr, batch_size=args.batch, shuffle=True, num_workers=args.workers, drop_last=True)
    steps = min(len(loader), args.max_steps) if args.max_steps else len(loader)
    model = CsiLocalizer(frame.grid).to(device)
    ema = copy.deepcopy(model).eval()
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=args.epochs * steps, pct_start=0.15)
    print(f"[model] {sum(p.numel() for p in model.parameters()):,} parameters on {device}; {steps} steps/epoch")

    best, best_state, best_thr, n_upd = float("inf"), None, 0.5, 0
    for epoch in range(1, args.epochs + 1):
        model.train()
        t0, tot = time.time(), 0.0
        for step, (x, present, xy) in enumerate(loader):
            if step >= steps: break
            x, present, xy = x.to(device), present.to(device), xy.to(device)
            logits, pres = model(x)
            loss, _ = localization_loss(logits, pres, present, xy, frame, args.sigma, min(pos_weight, 5.0))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            sched.step()
            n_upd += 1
            ema_update(ema, model, min(0.998, (1 + n_upd) / (10 + n_upd)))
            tot += loss.item()
        prob, xy_hat = predict(ema, DataLoader(ds_va, batch_size=args.batch), frame, device)
        pres_m = ds_va.present > 0.5
        err = np.linalg.norm(xy_hat - ds_va.xy, axis=1)[pres_m]
        thr = best_threshold(ds_va.present, prob)
        rep = presence_report(ds_va.present, prob, thr)
        med = float(np.median(err)) if len(err) else float("inf")
        score = med if rep["auc"] > 0.9 else med + 10
        print(f"epoch {epoch:02d} | {time.time() - t0:4.0f}s | loss {tot / steps:.3f} | val presence AUC {rep['auc']:.3f} recall {rep['recall']:.2f} "
              f"false-alarm {rep['false_alarm']:.2f} | val position error median {med:.2f} m mean {err.mean() if len(err) else float('nan'):.2f} m   (EMA weights)")
        if score < best:
            best, best_state, best_thr = score, {k: v.detach().clone() for k, v in ema.state_dict().items()}, thr
            torch.save({"model": best_state, "config": {"window": args.window, "frame": frame.to_dict(), "threshold": float(thr),
                                                        "pos_scale": float(pos_scale), "train_days": list(args.train_days),
                                                        "hard_negatives": list(args.hard_negatives or []), "hn_val_frac": float(args.hn_val_frac),
                                                        "background": bg_for[args.train_days[0]].tolist()}}, args.out)
            print(f"          saved best -> {args.out}")
    model.load_state_dict(best_state)
    print(f"\n[test] best model {args.out}; presence threshold {best_thr:.2f} chosen on validation data")
    run_evaluation(model, frame, recs, args, pos_scale, best_thr, device)

def run_evaluation(model, frame: Frame, recs, args, pos_scale: float, thr: float, device) -> None:
    for calib in (("day", "train") if args.calib == "both" else (args.calib,)):
        _, train, val, tests, bg_for = build_datasets(recs, args, calib)
        ds_train = WindowDataset(train, bg_for, pos_scale, args.window, 50)
        results, base_mean = {}, {}
        mean_pos = ds_train.xy[ds_train.present > 0.5].mean(0)
        for name, rs in sorted({"val": val, **tests}.items()):
            ds = WindowDataset(rs, bg_for, pos_scale, args.window, args.eval_stride or 50)
            results[name] = evaluate_split(model, frame, ds, thr, device, with_knn=None if args.no_baseline else ds_train)
            base_mean[name] = error_stats(np.linalg.norm(ds.xy - mean_pos, axis=1)[ds.present > 0.5])
        print(f"\n=== calibration: {'empty-room recording of the SAME day' if calib == 'day' else 'day-1 empty room only (no re-calibration)'} ===")
        print_results(results, base_mean)
    print("\n(test_dN for N not in --train-days = unseen day. 'mean-pos' = always predict the training mean position; 'kNN' = fingerprint baseline;"
          f" 'smoothed' = running median over {SMOOTH_K} windows.)")

def evaluate_main(args) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ck = torch.load(args.ckpt, map_location=device)
    cfg = ck["config"]
    frame = Frame.from_dict(cfg["frame"])
    model = CsiLocalizer(frame.grid).to(device)
    model.load_state_dict(ck["model"])
    args.window, args.train_days = cfg["window"], tuple(cfg["train_days"])
    args.hard_negatives, args.hn_val_frac = cfg.get("hard_negatives", []), cfg.get("hn_val_frac", 0.2)
    recs = load_recordings(args.data)
    run_evaluation(model, frame, recs, args, args.pos_scale or cfg["pos_scale"], cfg["threshold"], device)

def load_calibration(root: str, day: int = 2, seconds: float = CALIB_SECONDS) -> np.ndarray:
    recs = [r for r in load_recordings(root, (day,), verbose=False) if r.kind == "b" and r.idx == 1]
    if not recs:
        raise FileNotFoundError(f"no d{day}/b1 under {root}")
    return recs[0].amp[:int(seconds * FS_HZ)].mean(0)

class PosReplaySource:
    def __init__(self, root: str, script: Sequence[str], speed: float = 1.0, seconds: Optional[float] = None, loop: bool = True, pos_scale: float = 1.0):
        index = {r.name: r for d in (1, 2, 3) for r in load_recordings(root, (d,), verbose=False)}
        self.segments = []
        for name in script:
            if name not in index:
                raise KeyError(f"'{name}' not found")
            r = index[name]
            n = len(r.amp) if seconds is None else min(int(seconds * FS_HZ), len(r.amp))
            self.segments.append((name, r.amp[:n], r.cls[:n], r.xyz[:n] * pos_scale))
        self.speed, self.loop, self.current, self.exhausted = max(speed, 1e-3), loop, "", False
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None

    def start(self, on_packet) -> None:
        self._thread = threading.Thread(target=self._run, args=(on_packet,), daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=5.0)

    def _run(self, on_packet) -> None:
        t0, sent = time.perf_counter(), 0
        while not self._stop.is_set():
            for name, amp, cls, xyz in self.segments:
                self.current = name
                i = 0
                while i < len(amp) and not self._stop.is_set():
                    due = int((time.perf_counter() - t0) * FS_HZ * self.speed) - sent
                    if due <= 0:
                        time.sleep(0.002)
                        continue
                    for _ in range(min(due, len(amp) - i)):
                        on_packet(amp[i], int(cls[i]), time.time(), xyz[i])
                        i += 1
                        sent += 1
            if not self.loop:
                break
        self.exhausted = True

class LiveLocalizer:
    def __init__(self, ckpt=None, device: Optional[str] = None, hop: int = 25, threshold: Optional[float] = None,
                 room_frame: Optional[RoomFrame] = None, model=None, window: Optional[int] = None):
        self.room, self.hop, self._since, self._still = room_frame or RoomFrame(), hop, 0, True
        self.bg: Optional[np.ndarray] = None
        if model is not None:
            self.model, self.window, self.threshold, self.frame = model, window or 100, threshold or 0.5, None
        else:
            if torch is None:
                raise RuntimeError("PyTorch is required")
            self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
            ck = torch.load(ckpt, map_location=self.device)
            cfg = ck["config"]
            self.frame, self.window = Frame.from_dict(cfg["frame"]), int(cfg["window"])
            self.threshold = float(threshold if threshold is not None else cfg["threshold"])
            self.net = CsiLocalizer(self.frame.grid).to(self.device)
            self.net.load_state_dict(ck["model"])
            self.net.eval()
            self.model = self
        self.buf: Deque[np.ndarray] = deque(maxlen=self.window)
        self.tracker = SpatialSORTTracker(dt=hop / FS_HZ)

    def predict_window(self, x: np.ndarray) -> Tuple[float, np.ndarray]:
        with torch.no_grad():
            logits, pres = self.net(torch.from_numpy(x)[None].to(self.device))
            return float(torch.sigmoid(pres)[0]), decode(logits, self.frame)[0]

    def calibrate(self, amp_empty: np.ndarray) -> None:
        self.bg = np.asarray(amp_empty, float).reshape(-1, N_SC).mean(0)

    def set_robot_still(self, still: bool) -> None:
        if self._still and not still:
            self.buf.clear()
            self._since = 0
        self._still = still

    def push(self, amp52: np.ndarray, t: Optional[float] = None) -> Optional[Dict[str, object]]:
        if not self._still or self.bg is None:
            return None
        self.buf.append(np.asarray(amp52, np.float32))
        self._since += 1
        if len(self.buf) < self.window or self._since < self.hop:
            return None
        self._since = 0
        prob, xy_room = self.model.predict_window(csi_features(np.stack(self.buf), self.bg))
        present = prob >= self.threshold
        xy_world = self.room.to_world(xy_room)[0]
        tracks = self.tracker.update(xy_world[None] if present else np.zeros((0, 2)))
        return {"prob": float(prob), "present": bool(present), "xy_room": np.asarray(xy_room, float), "xy_world": xy_world, "tracks": tracks}

class MultiTargetLocalizer:
    def __init__(self, ckpt, det_thr: Optional[float] = None, gate_speed: float = 0.05, device: Optional[str] = None, hop: int = 25,
                 rx_room: Sequence[float] = (6.0, 2.0), tx_room: Sequence[float] = (0.0, 2.0),
                 loc_thr: Optional[float] = None, fusion_cfg: Optional[FusionConfig] = None):
        # det_thr: fallback threshold of the external HumanDetector (used only if update_detector() is not given one).
        # loc_thr: this model's own presence threshold; defaults to the value validated at training time.
        if torch is None:
            raise RuntimeError("PyTorch is required")
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        ck = torch.load(ckpt, map_location=self.device)
        cfg = ck["config"]
        self.frame = Frame.from_dict(cfg["frame"])
        self.window = int(cfg["window"])
        self.threshold = float(loc_thr if loc_thr is not None else cfg["threshold"])
        self.net = CsiLocalizer(self.frame.grid).to(self.device)
        self.net.load_state_dict(ck["model"])
        self.net.eval()
        self.fusion = PresenceFusion(fusion_cfg, loc_thr=self.threshold, det_thr=0.5 if det_thr is None else det_thr)
        self.presence: Dict[str, object] = {}

        self.gate_speed = float(gate_speed)
        self.hop = int(hop)
        self.rx_room = np.asarray(rx_room, float)
        self.tx_room = np.asarray(tx_room, float)

        self.buf: Deque[np.ndarray] = deque(maxlen=self.window)
        self.bg: Optional[np.ndarray] = None
        self.tracker = SpatialSORTTracker(dt=self.hop / FS_HZ)
        self._pose_hist: Deque[Tuple[float, float, float]] = deque(maxlen=40)
        self._since = 0
        self.tracks: List[dict] = []

    def calibrate(self, amp_packets) -> None:
        a = np.asarray(amp_packets, dtype=float)
        if a.ndim == 3: a = a[:, 0, :]
        self.bg = a.mean(axis=0).astype(np.float32)
        self.buf.clear()
        self._since = 0
        self.fusion.reset()

    def set_bg(self, bg_array) -> None:
        self.bg = np.asarray(bg_array, dtype=np.float32)
        self.buf.clear()
        self._since = 0
        self.fusion.reset()

    def update_detector(self, prob: Optional[float] = None, thr: Optional[float] = None, decision: Optional[bool] = None) -> None:
        """Feed the external HumanDetector result (prob = 1 - P(class 0), thr = its saved threshold)."""
        self.fusion.update_detector(prob, thr, decision)

    def push_csi(self, amp_2rx) -> None:
        a = np.asarray(amp_2rx, float)
        if a.ndim == 2: a = a[0]
        self.buf.append(a.astype(np.float32))
        self._since += 1

    def update_pose(self, x: float, y: float, t: float) -> None:
        self._pose_hist.append((float(t), float(x), float(y)))

    def localize(self, grid=None, robot_xy=(0.0, 0.0), tx_xy=(5.0, 0.0), robot_rc=None, presence_on: Optional[bool] = None) -> List[dict]:
        if self.bg is None or len(self.buf) < self.window: return self.tracks
        if self._since < self.hop: return self.tracks
        self._since = 0
        if self._is_moving(): return self.tracks

        win = np.stack(self.buf)
        x = csi_features(win, self.bg)[None]
        with torch.no_grad():
            logits, pres = self.net(torch.from_numpy(x).to(self.device))
            prob = float(torch.sigmoid(pres)[0])
            xy_room = decode(logits, self.frame)[0]

        # --- REDUNDANCY: fuse this model's presence head with the external HumanDetector ---
        # presence_on is only for callers that have a bare bool; prefer update_detector(prob, thr).
        if presence_on is not None:
            self.fusion.update_detector(decision=presence_on)
        info = self.fusion.update(prob)
        self.presence = {**info, "p_loc": prob}
        if not info["present"]:
            self.tracks = self.tracker.update(np.zeros((0, 2)))
            self.tracks = []
            return self.tracks

        s, R, t = self._room_to_world(robot_xy, tx_xy)
        xy_world = (s * (R @ np.asarray(xy_room, float)) + t).reshape(1, 2)
        self.tracks = self.tracker.update(xy_world)
        return self.tracks

    def _is_moving(self) -> bool:
        if len(self._pose_hist) < 2 or self.gate_speed <= 0: return False
        t0, x0, y0 = self._pose_hist[0]
        t1, x1, y1 = self._pose_hist[-1]
        if t1 <= t0: return False
        return math.hypot(x1 - x0, y1 - y0) / (t1 - t0) > self.gate_speed

    def _room_to_world(self, robot_xy, tx_xy):
        src = np.stack([self.rx_room, self.tx_room])
        dst = np.stack([np.asarray(robot_xy, float), np.asarray(tx_xy, float)])
        a, b = src[1] - src[0], dst[1] - dst[0]
        na, nb = float(np.linalg.norm(a)), float(np.linalg.norm(b))
        s = nb / na if na > 1e-9 else 1.0
        if na > 1e-9 and nb > 1e-9:
            theta = math.atan2(b[1], b[0]) - math.atan2(a[1], a[0])
        else:
            theta = 0.0
        c, si = math.cos(theta), math.sin(theta)
        R = np.array([[c, -si], [si, c]])
        t = dst[0] - s * (R @ src[0])
        return s, R, t


###
### DATA AUGMENTATION AND SYNTHETIC DATA GENERATION
###
def make_fake_3do_pos(root: str, n: int = 15000, seed: int = 0) -> None:
    import csv
    rng = np.random.default_rng(seed)
    f = np.arange(N_SC)[None, :]
    tx, rx = np.array([0.0, 2.0]), np.array([6.0, 2.0])
    for day in (1, 2, 3):
        gain, drift = rng.uniform(0.9, 1.1), rng.normal(0, 0.02, N_SC)
        base = rng.uniform(30, 60, N_SC)
        for kind, count in (("w", 5), ("s", 5), ("l", 5), ("b", 3)):
            for idx in range(1, count + 1):
                nn_ = n if kind == "b" else 3000
                t = np.arange(nn_) / FS_HZ
                if kind == "w":
                    p = np.stack([3 + 2.5 * np.sin(2 * np.pi * rng.uniform(0.02, 0.05) * t + rng.uniform(0, 6)),
                                  2 + 1.5 * np.sin(2 * np.pi * rng.uniform(0.03, 0.06) * t + rng.uniform(0, 6))], 1)
                else:
                    p = np.tile(np.array([rng.uniform(1, 5), rng.uniform(0.5, 3.5)]), (nn_, 1)) + rng.normal(0, 0.01, (nn_, 2)).cumsum(0) * 0.01
                amp = np.tile(base * gain * (1 + drift), (nn_, 1))
                if kind != "b":
                    d1, d2 = np.linalg.norm(p - tx, axis=1)[:, None], np.linalg.norm(p - rx, axis=1)[:, None]
                    excess = d1 + d2 - 6.0
                    amp = amp * (1 + 0.25 * np.exp(-excess ** 2 / 2.0) * np.cos(2 * np.pi * (d1 + d2) * (f + 5) / 40.0))
                    amp = amp * (1 + 0.04 * np.sin(2 * np.pi * 1.2 * t[:, None]) * (kind == "w"))
                amp = amp * (1 + rng.normal(0, 0.01, amp.shape))
                d = Path(root) / f"d{day}" / f"{kind}{idx}"
                d.mkdir(parents=True, exist_ok=True)
                np.save(d / "csiposreg_complex.npy", (amp * np.exp(1j * rng.uniform(0, 6.28, amp.shape))).astype(np.complex64))
                z = np.zeros(nn_)
                with open(d / "csiposreg.csv", "w", newline="") as fh:
                    w = csv.writer(fh)
                    w.writerow(["x", "y", "z", "class"])
                    px, py = (p[:, 0], p[:, 1]) if kind != "b" else (z, z)
                    for i in range(nn_):
                        w.writerow([px[i], py[i], 1.0, KIND_TO_CLASS[kind]])

def inspect_main(args) -> None:
    recs = load_recordings(args.data)
    scale = args.pos_scale or detect_pos_scale(recs)
    pts = np.concatenate([r.xyz[r.cls > 0] for r in recs if (r.cls > 0).any()]) * scale
    print(f"person labels (x, y, z): min {pts.min(0).round(2).tolist()} max {pts.max(0).round(2).tolist()}")
    for r in recs[:6]:
        print(f"  {r.name:8s} packets {len(r.amp):6d}  person packets {int((r.cls > 0).sum())}")

def selftest() -> None:
    root = tempfile.mkdtemp(prefix="fake3do_pos_")
    make_fake_3do_pos(root)
    recs = load_recordings(root, verbose=False)
    scale = detect_pos_scale(recs)
    train, val, tests, bg = split_recordings(recs, (1,), None)
    frame = fit_frame(train, scale)
    print(f"frame: centre ({frame.cx:.2f}, {frame.cy:.2f}) half {frame.half:.2f}")
    bg_for = {d: bg[d] for d in bg}
    ds_tr, ds_te = WindowDataset(train, bg_for, scale, 100, 50), WindowDataset(tests["test_d2"], bg_for, scale, 100, 100)
    x, present, xy = ds_tr[0]
    assert np.asarray(x).shape == (2, N_SC, 100)
    knn = knn_baseline(ds_tr, ds_te)
    pres = ds_te.present > 0.5
    err = np.linalg.norm(knn - ds_te.xy, axis=1)[pres]
    mean_err = np.linalg.norm(ds_te.xy - ds_tr.xy[ds_tr.present > 0.5].mean(0), axis=1)[pres]
    print(f"unseen day 2 on fake data: kNN median error {np.median(err):.2f} m vs mean-position {np.median(mean_err):.2f} m")
    if torch is not None:
        m = CsiLocalizer(64)
        lg, pr = m(torch.randn(3, 2, N_SC, 100))
        assert lg.shape == (3, 64, 64) and pr.shape == (3,)
    print("selftest passed")

def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("inspect", "train", "evaluate"):
        s = sub.add_parser(name)
        s.add_argument("--data", help="folder containing d1, d2, d3")
        s.add_argument("--pos-scale", type=float, default=None)
        s.add_argument("--train-days", type=int, nargs="+", default=[1])
        s.add_argument("--test-days", type=int, nargs="+", default=None)
        if name != "inspect":
            s.add_argument("--calib", choices=["day", "train", "both"], default="both")
            s.add_argument("--no-baseline", action="store_true")
            s.add_argument("--eval-stride", type=int, help="packet stride for validation and evaluation")
            s.add_argument("--hard-negatives", nargs="*", default=list(DEFAULT_HARD_NEGATIVES),
                           help="interference recordings used as extra empty-room training data (pass nothing to disable)")
            s.add_argument("--hn-val-frac", type=float, default=0.2)
    t = sub.choices["train"]
    t.add_argument("--fake", action="store_true"); t.add_argument("--window", type=int, default=100)
    t.add_argument("--stride", type=int, default=25); t.add_argument("--grid", type=int, default=64)
    t.add_argument("--epochs", type=int, default=40); t.add_argument("--batch", type=int, default=64)
    t.add_argument("--lr", type=float, default=1e-3); t.add_argument("--sigma", type=float, default=0.5)
    t.add_argument("--max-steps", type=int, default=0); t.add_argument("--workers", type=int, default=0)
    t.add_argument("--seed", type=int, default=0); t.add_argument("--out", default="localization_3do.pt")
    sub.choices["evaluate"].add_argument("--ckpt", required=True)
    sub.add_parser("selftest")
    a = ap.parse_args()
    if a.cmd in ("train", "evaluate") and a.eval_stride is not None and a.eval_stride < 1:
        ap.error("--eval-stride must be at least 1")
    if a.cmd == "selftest": selftest()
    elif a.cmd == "inspect": inspect_main(a)
    elif a.cmd == "train":
        if not a.data and not a.fake: ap.error("give --data or --fake")
        train_main(a)
    else: evaluate_main(a)

if __name__ == "__main__":
    main()
