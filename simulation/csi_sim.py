"""
csi_sim.py: physics-inspired CSI generator for (Tx, Rx, human) on a 2D map. NumPy only.

Per link and packet t, for subcarrier k at frequency f_k:
    H[t,k] = A_los * shadow(t) * exp(-j 2 pi f_k tau0)          direct path (attenuated by walls it crosses)
           + sum_p a_p * exp(-j 2 pi f_k tau_p)                  static multipath (random per link)
           + a_h(t)   * exp(-j 2 pi f_k (d1+d2)/c)               path reflected off the human
then hardware impairments (random common phase, timing slope, AGC gain, noise) like a real ESP32.

IMPORTANT: this is a simplified model of my own (not a ray tracer, not measured data). It is good for
testing pipelines, shapes, geometry reasoning and learning curves. It cannot prove real-world accuracy.

Output per link: float32 [2, F, T] = (relative amplitude fluctuation, sanitized phase).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np

C = 299_792_458.0


@dataclass
class CsiSimConfig:
    n_sub: int = 52                  # ESP32 HT20: ~52 usable subcarriers
    t_steps: int = 50                # packets per window
    fs_hz: float = 100.0             # packet rate -> 0.5 s window
    f0_hz: float = 2.437e9           # Wi-Fi channel 6
    df_hz: float = 312.5e3
    wall_att_db: float = 6.0         # attenuation per wall crossing
    n_paths: int = 6
    human_reflect: float = 0.35      # reflection strength relative to LOS (human at mid-link)
    shadow_depth: float = 0.5        # max LOS dip when the human stands on the LOS
    shadow_sigma_m: float = 0.12     # excess-path width of the shadowing effect
    agc_sigma_db: float = 0.5
    snr_db: float = 25.0
    sway_amp_m: float = 0.02         # torso sway while walking
    sway_hz: float = 1.8


# ------------------------------------------------------------------ geometry on the raster
def _sample_line(p0: np.ndarray, p1: np.ndarray, res: float) -> np.ndarray:
    n = int(max(np.hypot(*(p1 - p0)) / (res * 0.5), 2))
    return p0[None, :] + (p1 - p0)[None, :] * np.linspace(0.0, 1.0, n)[:, None]


def _lookup(mask: np.ndarray, pts: np.ndarray, res: float) -> np.ndarray:
    h, w = mask.shape
    col, row = np.floor(pts[:, 0] / res).astype(int), np.floor(pts[:, 1] / res).astype(int)
    ok = (col >= 0) & (col < w) & (row >= 0) & (row < h)
    out = np.zeros(len(pts), bool)
    out[ok] = mask[row[ok], col[ok]]
    return out


def wall_crossings(wall: np.ndarray, res: float, p0, p1) -> int:
    """Number of distinct wall segments a straight line crosses (thick walls count once)."""
    v = _lookup(wall, _sample_line(np.asarray(p0, float), np.asarray(p1, float), res), res)
    return int(v[0]) + int((v[1:] & ~v[:-1]).sum())


def segment_clear(occ: np.ndarray, res: float, p0, p1) -> bool:
    """True if nothing in `occ` lies between p0 and p1 (line of sight for a LiDAR)."""
    pts = _sample_line(np.asarray(p0, float), np.asarray(p1, float), res)
    return not _lookup(occ, pts[1:-1], res).any() if len(pts) > 2 else True


# ------------------------------------------------------------------ human motion
def make_human_traj(start, speed_mps: float, heading_rad: float, cfg: CsiSimConfig) -> np.ndarray:
    """[T, 2] positions at packet rate: straight walk + small torso sway."""
    t = np.arange(cfg.t_steps) / cfg.fs_hz
    d = np.array([np.cos(heading_rad), np.sin(heading_rad)])
    n = np.array([-d[1], d[0]])
    pos = np.asarray(start, float)[None, :] + speed_mps * t[:, None] * d[None, :]
    sway = cfg.sway_amp_m * np.sin(2 * np.pi * cfg.sway_hz * t)[:, None] * n[None, :]
    return pos + sway


# ------------------------------------------------------------------ the link model
def simulate_link_window(wall: np.ndarray, res: float, tx, rx, human_traj: Optional[np.ndarray],
                         cfg: CsiSimConfig, rng: np.random.Generator) -> np.ndarray:
    T, F = cfg.t_steps, cfg.n_sub
    tx, rx = np.asarray(tx, float), np.asarray(rx, float)
    ks = np.arange(-26, 27)[np.arange(-26, 27) != 0] if F == 52 else np.linspace(-26, 26, F)
    f = cfg.f0_hz + ks * cfg.df_hz                                           # [F]

    d0 = max(float(np.hypot(*(tx - rx))), 0.3)
    tau0 = d0 / C
    a_los = 10 ** (-wall_crossings(wall, res, tx, rx) * cfg.wall_att_db / 20.0)

    # static multipath (random but fixed within the window)
    extra = rng.uniform(5e-9, 80e-9, cfg.n_paths)
    a_p = rng.uniform(0.1, 0.5, cfg.n_paths) * np.exp(-extra / 40e-9)
    ph_p = rng.uniform(0, 2 * np.pi, cfg.n_paths)
    h_static = (a_p[None, :] * np.exp(-2j * np.pi * f[:, None] * (tau0 + extra)[None, :] + 1j * ph_p[None, :])).sum(1)  # [F]

    H = np.broadcast_to(a_los * np.exp(-2j * np.pi * f * tau0) + h_static, (T, F)).copy()    # [T, F]

    if human_traj is not None:
        d1 = np.maximum(np.hypot(human_traj[:, 0] - tx[0], human_traj[:, 1] - tx[1]), 0.1)   # [T]
        d2 = np.maximum(np.hypot(human_traj[:, 0] - rx[0], human_traj[:, 1] - rx[1]), 0.1)
        excess = d1 + d2 - d0
        shadow = 1.0 - cfg.shadow_depth * np.exp(-(excess ** 2) / (2 * cfg.shadow_sigma_m ** 2))
        n_h = wall_crossings(wall, res, tx, human_traj[-1]) + wall_crossings(wall, res, human_traj[-1], rx)
        a_h = (cfg.human_reflect * 10 ** (-n_h * cfg.wall_att_db / 20.0)
               * d0 / (np.maximum(d1, 1.0) * np.maximum(d2, 1.0)))                           # [T]
        phi_h = rng.uniform(0, 2 * np.pi)
        los = a_los * np.exp(-2j * np.pi * f * tau0)                                         # [F]
        H = H + (shadow[:, None] - 1.0) * los[None, :]                                       # LOS dip
        H = H + a_h[:, None] * np.exp(-2j * np.pi * f[None, :] * ((d1 + d2) / C)[:, None] + 1j * phi_h)

    # ---- hardware impairments
    sig_pow = np.mean(np.abs(H) ** 2)
    noise = (rng.normal(size=H.shape) + 1j * rng.normal(size=H.shape)) * np.sqrt(sig_pow / (2 * 10 ** (cfg.snr_db / 10)))
    gain = 10 ** (rng.normal(0, cfg.agc_sigma_db, (T, 1)) / 20.0)
    cfo = rng.uniform(0, 2 * np.pi, (T, 1))
    slope = rng.normal(0, 0.15, (T, 1))                                                      # timing offset
    H = (H * gain + noise) * np.exp(1j * (cfo + slope * (np.arange(F)[None, :] - F / 2)))

    # ---- features: relative amplitude fluctuation + sanitized phase
    amp = np.abs(H)                                                                          # [T, F]
    amp_rel = amp / (amp.mean(axis=0, keepdims=True) + 1e-9) - 1.0
    ph = np.unwrap(np.angle(H), axis=1)
    kk = np.arange(F) - (F - 1) / 2.0
    slope_hat = (ph * kk[None, :]).sum(1, keepdims=True) / (kk ** 2).sum()
    ph_san = ph - ph.mean(1, keepdims=True) - slope_hat * kk[None, :]                        # linear trend removed
    ph_san = ph_san - ph_san.mean(axis=0, keepdims=True)                                     # drop static offset
    return np.stack([amp_rel.T, ph_san.T]).astype(np.float32)                                # [2, F, T]


def activity_score(window: np.ndarray) -> float:
    """Mean temporal std of the amplitude channel (a simple presence/motion cue)."""
    return float(window[0].std(axis=1).mean())
