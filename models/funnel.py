"""Dynamic funnel to a hidden person (12 Dec 2026): direction, width and near/far edges from the localization
network's own heatmap over the cells the LiDAR cannot see right now. Used by slam/person_fusion_mp.py (live) and
models/funnel_study.py (test).

* direction  towards the reported hidden person (the network's strongest hidden peak), else the direction holding
             the most heatmap weight among unseen cells;
* width      the angle around that direction that holds COVER (80%) of the unseen-cell heatmap weight, between
             MIN_W and MAX_W degrees: narrow when the network's weight is concentrated, wide when it is spread;
* near / far the 10% and 90% distances of the weight inside that width: a band, not a cone from the robot.

Arithmetic on the network's output (like the distance in metres); it decides nothing about whether someone is
there: the funnel is drawn only while the decision reports a hidden person.
"""
from __future__ import annotations

import numpy as np

COVER, MIN_W, MAX_W = 0.80, 60.0, 150.0          # below 60 deg the funnel was overconfident (12 Dec test)
DIRS = np.deg2rad(np.arange(0, 360, 15))


def _wquant(x, w, q):
    o = np.argsort(x)
    c = np.cumsum(w[o])
    return float(x[o][min(np.searchsorted(c, q * c[-1]), len(x) - 1)])


# v2 (13 Dec): how often the installed Wi-Fi network (v4, threshold 0.52) says "someone" for a person at a given
# distance from the Tx-robot link (detour = |Tx-p| + |p-Rx| - |Tx-Rx|), measured on 6922 simulated validation windows
# (slam_out/active_sensing_study.json, "curve"). Re-measure when the Wi-Fi network changes.
CATCH_EDGES = np.array([0.0, 0.25, 0.5, 1.0, 1.5, 2.0, 3.0, 5.0, 1e9])
CATCH_RATE = np.array([0.808, 0.724, 0.625, 0.636, 0.663, 0.593, 0.477, 0.303])


def catch_rate(detour):
    """Measured P(Wi-Fi says someone | a person at this link detour, in metres)."""
    k = np.clip(np.searchsorted(CATCH_EDGES, np.asarray(detour, float), side="right") - 1, 0, len(CATCH_RATE) - 1)
    return CATCH_RATE[k]


def wifi_weight(cells, tx, rx, said_someone):
    """Per-cell likelihood of the Wi-Fi network's current answer if the person stood in that cell: the catch rate
    when it says someone, 1 - catch rate when it says nobody (a person near the link would probably have been
    caught). Uses only the network's measured behaviour and the known Tx / robot positions: no map, no reference."""
    c = np.asarray(cells, float)
    tx, rx = np.asarray(tx, float)[:2], np.asarray(rx, float)[:2]
    det = np.hypot(*(c - tx).T) + np.hypot(*(c - rx).T) - np.linalg.norm(rx - tx)
    r = catch_rate(det)
    return r if said_someone else 1.0 - r


def dynamic_funnel(cells, belief, blind, robot, centre=None, weight=None, cover=COVER, min_w=MIN_W, max_w=MAX_W,
                   q_near=0.10, q_far=0.90):
    """cells [N, 2] cell centres, belief [N] heatmap (0..1), blind [N] bool, robot [2]; centre: direction (rad) of
    the reported hidden person or None; weight [N]: optional extra per-cell likelihood (wifi_weight).
    Returns dict(direction, width_deg, near, far) or None."""
    w = np.asarray(belief, float) * np.asarray(blind, bool)
    if weight is not None:
        w = w * np.asarray(weight, float)
    if w.sum() <= 0:
        return None
    d = np.asarray(cells, float) - np.asarray(robot, float)[:2]
    bearing = np.arctan2(d[:, 1], d[:, 0])
    dist = np.hypot(d[:, 0], d[:, 1])
    if centre is None:
        diff = np.abs(np.angle(np.exp(1j * (bearing[None] - DIRS[:, None]))))
        centre = float(DIRS[int(np.argmax(((diff <= np.deg2rad(45)) * w[None]).sum(1)))])
    off = np.abs(np.angle(np.exp(1j * (bearing - centre))))
    half = np.rad2deg(_wquant(off, w, cover))
    width = float(np.clip(2 * half, min_w, max_w))
    inside = off <= np.deg2rad(width / 2)
    if w[inside].sum() <= 0:
        return dict(direction=float(centre), width_deg=width, near=0.3, far=float(dist.max()))
    near = max(0.3, _wquant(dist[inside], w[inside], q_near))
    far = max(near + 0.5, _wquant(dist[inside], w[inside], q_far))
    return dict(direction=float(centre), width_deg=width, near=float(near), far=float(far))


def contains(f, robot, xy):
    """Is point xy inside funnel f (within the width and between near and far)?"""
    d = np.asarray(xy, float) - np.asarray(robot, float)[:2]
    off = abs(np.angle(np.exp(1j * (np.arctan2(d[1], d[0]) - f["direction"]))))
    r = float(np.hypot(*d))
    return bool(off <= np.deg2rad(f["width_deg"] / 2) and f["near"] <= r <= f["far"])
