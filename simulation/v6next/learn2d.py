"""2-D learnability positive control (protocol: slam_out/v6_next/learnability_2d/PROTOCOL.md).

Question: can a learned model recover two independent synthetic coordinates (x, y) from CSI after the full simulated
ESP32 chain (noise -> phase -> AGC -> integer I/Q -> loss) and V6 preprocessing (|.|, 4-packet mean to 25 Hz, AM1)?
Labels are synthetic and independent of the background channel, room, position, yaw, motion and SNR.

Background: natural H4-PO CSI at stop c (10 s, 100 Hz) from GPU-B TRAINING rooms only, person present with random
yaw and motion class. Cue (multiplicative, injected into the clean complex CFR BEFORE the receiver chain):
  subcarrier groups g = k mod 4 (interleaved);
  NEW:  s_k(t) = +a_x sin(2pi 0.25 t + phx) on g0, -a_x sin(...) on g1      (x)
               + a_y sin(2pi 0.40 t + phy) on g2, -a_y sin(...) on g3      (y)
               + r   sin(2pi 0.65 t + phr) on (g0, g2), -r on (g1, g3)     (fixed-depth reference, r = 0.06)
        a = 0.03 + 0.07 (c + 5) / 10 for c in [-5, 5] m (bounded positive, monotonic); h_k <- h_k (1 + s_k(t)).
        Mean modulation across groups is zero at every t (common gain unchanged); the x and y information sits in
        two independent group differences at distinct rates. The reference makes depths SNR-invariant after AM1
        (AM1 divides each window by its own noise estimate, so absolute depth alone is confounded with SNR).
  OLD (GPU-B-lite reference): halves (k < 26 / k >= 26), depth 0.05 (c + 7.2) / 14.4, one 0.3 Hz wave, same phase.
"""
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "simulation/robot_testing"), str(ROOT / "simulation/v6next")]
OUT = ROOT / "slam_out/v6_next/learnability_2d"
CACHE = Path("D:/kiroshi_cache/v6_next/learn2d")
PART = dict(train=["dev_21", "dev_22", "dev_17", "dev_12", "dev_09", "proc_15"], val=["proc_20", "proc_34"],
            holdout=["proc_44", "proc_47"])
REPS = dict(train=6, val=3, holdout=6)
RATES = dict(x=0.25, y=0.40, ref=0.65)
REF_DEPTH = 0.06


def depth(c):
    return 0.03 + 0.07 * (c + 5.0) / 10.0


# ------------------------------------------------------------------------------------------------ backgrounds (CPU)
def bg_job(args):
    """Clean complex CFR [1000, 52] at stop c for one (room, position, realization): random yaw and motion class."""
    room, q, r, part = args
    import gpub_lib as L
    import h4po_dataset as D
    import body_hybrid_po as H
    import gpua_eval as E
    import gpua_analysis as G
    rb = L.build_bank(room)
    s = list(json.loads((ROOT / "slam_out/v6_next/04_dataset_design/gpub_frozen.json").read_text())["rooms"][room]["stops"]).index("c")
    inc, out = rb["inc"][q], rb["out"][s, q]
    inc = inc[np.hypot(inc[:, 0], inc[:, 1]) > 0]; out = out[np.hypot(out[:, 0], out[:, 1]) > 0]
    rng = np.random.default_rng([G.stable(room), q, r, 2020])
    yaw = rng.uniform(0, 2 * np.pi)
    mk = ["B", "BS", "L", "S"][rng.integers(4)]
    k0, k1 = rb["windows"][s]
    delta = G.motion(mk, int(k1) + 20, [G.stable(room), q, r, 2021])[int(k0):int(k0) + 1000]
    ref = np.r_[rb["pos_world"][q], 1.10]
    S = H.scatter_matrix(E.PARTS, inc[:, 3:6], -out[:, 3:6], ref, yaw, inc[:, 2] * D.C0, out[:, 2] * D.C0)
    SC = S[:, :, None] * D.coef(out)[None]
    d10 = delta[::10]
    A = np.exp(-1j * H.K * (d10 @ inc[:, 3:6].T)); B = np.exp(1j * H.K * (d10 @ (-out[:, 3:6]).T))
    body = np.einsum("ti,if,tif->tf", A, D.coef(inc), np.einsum("ijf,tj->tif", SC, B))
    h = rb["empty"][s][None] + D.upsample(body, 1000)
    return part, room, q, r, mk, float(yaw), h.astype(np.complex64)


def build_backgrounds():
    from multiprocessing import Pool
    CACHE.mkdir(parents=True, exist_ok=True)
    jobs = [(rm, q, r, p) for p, rooms in PART.items() for rm in rooms for q in range(32) for r in range(REPS[p])]
    with Pool(8) as pool:
        res = pool.map(bg_job, jobs, chunksize=8)
    for p in PART:
        rr = [x for x in res if x[0] == p]
        np.savez(CACHE / f"bg_{p}.npz", h=np.stack([x[6] for x in rr]), room=np.array([x[1] for x in rr]),
                 q=np.array([x[2] for x in rr]), r=np.array([x[3] for x in rr]), motion=np.array([x[4] for x in rr]),
                 yaw=np.array([x[5] for x in rr]))
        print(p, len(rr), flush=True)


# ------------------------------------------------------------------------------------------------ cue + receiver (torch)
def cue(xy, phases, kind, T=1000, dev="cpu"):
    """Multiplicative modulation [B, T, 52] (float). xy [B,2] synthetic labels (m); phases [B,3] radians."""
    import torch
    t = torch.arange(T, device=dev, dtype=torch.float64)[None, :, None] / 100.0
    k = torch.arange(52, device=dev)
    B = xy.shape[0]
    if kind == "none":
        return torch.zeros(B, T, 52, device=dev, dtype=torch.float64)
    if kind == "old":
        dx = (0.05 * (xy[:, 0] + 7.2) / 14.4)[:, None, None]; dy = (0.05 * (xy[:, 1] + 7.2) / 14.4)[:, None, None]
        m = torch.sin(2 * math.pi * 0.3 * t)
        sel = (k < 26).to(torch.float64)[None, None]
        return m * (dx * sel + dy * (1 - sel))
    g = k % 4
    sgn_x = torch.where(g == 0, 1.0, torch.where(g == 1, -1.0, 0.0)).to(torch.float64)[None, None]
    sgn_y = torch.where(g == 2, 1.0, torch.where(g == 3, -1.0, 0.0)).to(torch.float64)[None, None]
    sgn_r = torch.where((g == 0) | (g == 2), 1.0, -1.0).to(torch.float64)[None, None]
    ax = depth(xy[:, 0])[:, None, None]; ay = depth(xy[:, 1])[:, None, None]
    mx = torch.sin(2 * math.pi * RATES["x"] * t + phases[:, 0, None, None])
    my = torch.sin(2 * math.pi * RATES["y"] * t + phases[:, 1, None, None])
    mr = torch.sin(2 * math.pi * RATES["ref"] * t + phases[:, 2, None, None])
    s = ax * mx * sgn_x + ay * my * sgn_y
    if kind == "new":
        s = s + REF_DEPTH * mr * sgn_r
    return s                                                   # kind "new_noref": no reference (diagnostic only)


def process(h, xy, phases, kind, snr_db, gen, stage="am1"):
    """h [B,1000,52] complex clean background -> processed input. stage: clean_cue | esp32 | avg | am1."""
    import torch
    import gpub_lib as L
    from e20_lab import dyn
    h = h * (1 + cue(xy, phases, kind, dev=h.device)).to(h.dtype)
    if stage == "clean_cue":
        a = h.abs().float()
    else:
        a = L.impair(h.to(torch.complex64), gen, snr_db)        # noise -> phase -> AGC -> integer I/Q -> loss
    if stage == "esp32":
        return a
    a = a.reshape(a.shape[0], 250, 4, 52).mean(2)
    if stage == "avg":
        return a
    return dyn(a)


# ------------------------------------------------------------------------------------------------ models
def build(model):
    import torch
    import torch.nn as nn

    class Simple(nn.Module):
        """Small temporal CSI encoder + direct 2-D regression. Input: AM1 CSI only."""
        def __init__(self):
            super().__init__()
            self.c = nn.Sequential(nn.Conv1d(52, 64, 5, padding=2), nn.GELU(), nn.Conv1d(64, 64, 5, padding=4, dilation=2), nn.GELU(),
                                   nn.Conv1d(64, 64, 5, padding=8, dilation=4), nn.GELU())
            self.h = nn.Sequential(nn.Linear(128, 64), nn.GELU(), nn.Linear(64, 2))

        def forward(self, x):
            z = self.c(x.transpose(1, 2))
            return self.h(torch.cat([z.mean(-1), z.std(-1)], -1)) * 5.0

    class V6Enc(nn.Module):
        """Existing V6 CSI encoder (model_v6.CSIEncoder) + the same regression head; constant (zero) geometry."""
        def __init__(self):
            super().__init__()
            import model_v6 as M
            self.e = M.CSIEncoder(d=64, ch=48, gdim=32)
            self.h = nn.Sequential(nn.Linear(64, 64), nn.GELU(), nn.Linear(64, 2))

        def forward(self, x):
            g = torch.zeros(x.shape[0], 32, device=x.device)
            return self.h(self.e(x, g)) * 5.0
    return Simple() if model == "simple" else V6Enc()
