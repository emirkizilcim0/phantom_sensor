"""Post-processing of the two decision networks, no new training: ensemble + tracking filter + room accuracy.

1. Ensemble. Several trained copies of each network (the seeds of the last retraining) run side by side and
   their outputs are averaged: P(nobody), the heatmap over cells, P(visible) and the sub-cell offsets.
2. Tracking filter. A person walks, they do not jump. Each scan, the previous heatmap is spread by how far a
   person can walk in one scan (Gaussian blur), cells the robot's own live map shows as walls / furniture are
   removed, and the result is multiplied into the network's new heatmap with weight ``lam`` (0 = filter off).
   The network already has a memory (ConvGRU); ``lam`` < 1 keeps that from being counted twice.
   Position: a person the LiDAR sees (P(visible) >= 0.5 at the best cell) keeps the network's exact
   cell + offset (centimetres); a hidden person is placed at the heatmap's mean within ``radius`` metres of
   the best cell (0 = best cell), which lowers the typical error when the heatmap is wide.
   Presence: P(someone) (the vote of both networks) is smoothed over scans, s = (1 - a) s + a p (a = 1: off),
   so a single jumpy scan does not raise a false report.
3. Room accuracy. For the hidden person: is the position in the same room as the true person?
   (S3DIS / procedural room ids, datasets/lidar_scans/s3edis_maps/<area>.npz "zone").

Everything (which copies, lam, blur, radius, a, threshold) is chosen on the validation missions only;
models/post_gate.py tests the choice once and installs slam_out/post_filter.json only if it is better.
The runtime (slam/person_fusion.py) uses the same TrackFilter class, so what is measured is what runs.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy import ndimage

from models.tracking_common import CELL, live_map

AREA_DIR = Path("datasets/lidar_scans/s3edis_maps")


class TrackFilter:
    """One step per scan. Inputs are the (ensemble-averaged) network outputs of that scan."""

    def __init__(self, lam=0.0, sigma=1.0, radius=0.0, ema=1.0, want_spread=True, drop_k=1, drop_a=0.0):
        self.lam, self.sigma, self.radius, self.ema = float(lam), float(sigma), float(radius), float(ema)
        self.drop_k, self.drop_a = int(drop_k), float(drop_a)        # falling-vote rule (models/drop_gate.py)
        self.want_spread = want_spread
        self.q = None
        self.s = None
        self.hist = []

    def reset(self):
        self.q = self.s = None
        self.hist = []

    def step(self, heat, vis, off, occ, p_person, origin):
        """heat [H, W] P(person in cell | someone), vis [H, W] P(visible), off [2, H, W], occ [H, W] bool,
        p_person = vote of both networks -> position (x, y), filtered heatmap, spread (m), P(visible), smoothed P."""
        post = heat
        if self.lam > 0 and self.q is not None and self.q.shape == heat.shape:
            prior = ndimage.gaussian_filter(self.q, self.sigma, mode="constant")
            prior[occ] = 0.0
            tot = prior.sum()
            if tot > 0:
                post = heat * (prior / tot * heat.size + 1e-3) ** self.lam
        tot = post.sum()
        post = post / tot if tot > 0 else np.full_like(heat, 1.0 / heat.size)
        self.q = post
        r, c = np.unravel_index(int(np.argmax(post)), post.shape)
        h, w = post.shape
        p_vis = float(vis[r, c])
        if p_vis >= 0.5 or self.radius <= 0:
            pos = np.asarray(origin) + (np.array([c, r]) + 0.5 + off[:, r, c]) * CELL
        else:
            k = int(np.ceil(self.radius / CELL))
            r0, r1, c0, c1 = max(0, r - k), min(h, r + k + 1), max(0, c - k), min(w, c + k + 1)
            yy, xx = np.mgrid[r0:r1, c0:c1]
            m = post[r0:r1, c0:c1] * (((yy - r) ** 2 + (xx - c) ** 2) <= k * k)
            m = m / m.sum()
            pos = np.asarray(origin) + (np.array([(m * xx).sum(), (m * yy).sum()]) + 0.5) * CELL
        spread = np.nan
        if self.want_spread:
            gy, gx = np.mgrid[0:h, 0:w]
            cx, cy = (pos - np.asarray(origin)) / CELL - 0.5
            spread = float(np.sqrt((post * ((gx - cx) ** 2 + (gy - cy) ** 2)).sum()) * CELL)
        self.s = p_person if self.s is None else (1 - self.ema) * self.s + self.ema * p_person
        out = self.s
        if self.drop_a > 0 and self.drop_k > 1:          # a vote below its recent peak counts as weaker
            self.hist = (self.hist + [self.s])[-self.drop_k:]
            out = self.s - self.drop_a * max(0.0, max(self.hist) - self.s)
        return pos, post, spread, p_vis, float(out)


# --------------------------------------------------------------------------- offline (benchmarks)
def softmax_parts(heat, nobody):
    """heat logits [T, H, W], nobody logits [T] -> P(cell | someone) [T, H, W], P(nobody) [T]."""
    import torch

    t, h, w = heat.shape
    allz = torch.cat([heat.float().reshape(t, -1), nobody.float().reshape(t, 1)], 1).softmax(1)
    p_nob = allz[:, -1]
    cells = allz[:, :-1] / (1 - p_nob[:, None]).clamp_min(1e-6)
    return cells.reshape(t, h, w).numpy(), p_nob.numpy()


def network_outputs(missions, loc_paths, pres_paths, device):
    """Per mission and per checkpoint: raw outputs (kept as float16 to fit in memory)."""
    import torch

    from models.final_gate import net
    from models.human_presence_net import probabilities
    from models.tracking_common import run_sequence

    loc = {}
    for p in loc_paths:
        n = net(Path(p), device)
        rows = []
        for m in missions:
            heat, off, vis, nobody = run_sequence(n, m, device)
            cells, p_nob = softmax_parts(heat, nobody)
            rows.append(dict(cells=cells.astype(np.float16), p_nob=p_nob,
                             vis=torch.sigmoid(vis.float()).numpy().astype(np.float16),
                             off=off.float().numpy().astype(np.float16)))
        loc[str(p)] = rows
        del n
        torch.cuda.empty_cache()
    pres = {}
    for p in pres_paths:
        n = net(Path(p), device)
        pres[str(p)] = [1 - probabilities(n, m, device)[:, 0] for m in missions]
        del n
    return loc, pres


def ensemble(loc, pres, loc_keys, pres_keys, i):
    """Average the chosen checkpoints' outputs for mission i."""
    rows = [loc[k][i] for k in loc_keys]
    cells = np.mean([r["cells"].astype(np.float32) for r in rows], 0)
    p_nob = np.mean([r["p_nob"] for r in rows], 0)
    vis = np.mean([r["vis"].astype(np.float32) for r in rows], 0)
    off = np.mean([r["off"].astype(np.float32) for r in rows], 0)
    p_pres = np.mean([pres[k][i] for k in pres_keys], 0)
    return cells, p_nob, vis, off, p_pres


def run_filter(m, cells, vis, off, lam, sigma, radii):
    """One pass of the tracking filter over a mission: positions and P(visible) for every radius."""
    filters = [TrackFilter(lam, sigma, r, 1.0, want_spread=False) for r in radii]
    pos = np.zeros((len(radii), m.n, 2))
    pvis = np.zeros((len(radii), m.n))
    for t in range(m.n):
        occ = live_map(m.hits[t], m.free[t])[0] > 0
        for j, f in enumerate(filters):
            pos[j, t], _, _, pvis[j, t], _ = f.step(cells[t], vis[t], off[t], occ, 0.0, m.grid.origin)
    return pos, pvis


def smooth_vote(p_pres, p_nob, a):
    """P(someone) = vote of both networks, smoothed over scans (a = 1: off)."""
    vote = 0.5 * (p_pres + (1 - p_nob))
    if a >= 1:
        return vote
    out, s = np.zeros_like(vote), vote[0]
    for t, v in enumerate(vote):
        s = (1 - a) * s + a * v
        out[t] = s
    return out


_ZONES = {}


def zone_lookup(mission_name):
    """Room id at world points for the building this run is in (None if the building has no room ids)."""
    from models.tracking_common import DATA

    base = mission_name.rsplit("_", 1)[0]
    if base not in _ZONES:
        try:
            with np.load(DATA / f"{base}.npz") as z:
                area = str(z["area"])
            d = np.load(AREA_DIR / f"{area}.npz")
            _ZONES[base] = (d["zone"], float(d["res"]), np.asarray(d["origin"], float))
        except Exception:
            _ZONES[base] = None
    entry = _ZONES[base]
    if entry is None:
        return None
    zone, res, origin = entry

    def at(xy):
        c = np.floor((xy[:, 0] - origin[0]) / res).astype(int)
        r = np.floor((xy[:, 1] - origin[1]) / res).astype(int)
        ok = (r >= 0) & (r < zone.shape[0]) & (c >= 0) & (c < zone.shape[1])
        out = np.zeros(len(xy), int)
        out[ok] = zone[r[ok], c[ok]]
        return out
    return at


def same_room(mission_name, est, truth):
    at = zone_lookup(mission_name)
    if at is None:
        return None
    zt, ze = at(truth), at(est)
    ok = zt > 0
    return np.where(ok, ze == zt, False), ok


def drop_adjust(p, k, a):
    """Falling-vote rule over a whole run: v - a * max(0, max(last k votes) - v) (a = 0 or k <= 1: off).
    Same arithmetic as TrackFilter's per-scan version."""
    p = np.asarray(p, float)
    if a <= 0 or k <= 1:
        return p
    pad = np.r_[np.full(k - 1, -np.inf), p]
    peak = np.lib.stride_tricks.sliding_window_view(pad, k).max(1)
    return p - a * np.maximum(0.0, peak - p)
