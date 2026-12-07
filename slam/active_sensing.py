"""Active sensing: choose where the robot should stop so its Wi-Fi zone checks the uncertain area.

The robot carries the Wi-Fi receiver, so it can move the zone the link senses: the ellipse with the Tx
and the robot as its two focal points (a person whose path detours at most NEAR_LINK metres from the
direct Tx -> Rx line disturbs the link clearly; see models/csi_presence_free.py).

The localization network's heatmap says where a hidden person can be. A stop is worth visiting when
its zone covers about HALF of that heatmap: whatever the Wi-Fi then answers ("someone" or "nobody"),
half of the possibilities are ruled out. That is the information gain of a yes/no test,

    gain(stop) = H(q),   H(q) = -q log2 q - (1 - q) log2 (1 - q),   q = heatmap mass inside the zone,

which is largest at q = 0.5. A longer drive costs a little: score = gain - DRIVE_COST x path length.

Only the robot's own knowledge is used: its live map from its own scans (no floor plan), its position,
the Tx position and the heatmap. Stops must be cells the robot has seen to be free, away from walls,
and reachable along seen-free cells.
"""
from __future__ import annotations

import heapq

import numpy as np
from scipy import ndimage

from models.tracking_common import CELL, live_map

NEAR_LINK = 1.5          # m of detour: the zone the link senses
MAX_PATH = 8.0           # m: farthest stop considered
CLEARANCE = 0.35         # m from any seen obstacle
DRIVE_COST = 0.03        # information bits per metre driven
MIN_MOVE = 1.0           # m: closer stops change the zone too little


def binary_entropy(q):
    q = np.clip(q, 1e-6, 1 - 1e-6)
    return -(q * np.log2(q) + (1 - q) * np.log2(1 - q))


def zone(centres, tx, rx, near=NEAR_LINK):
    """Cells [H, W] inside the Wi-Fi zone of the link tx -> rx."""
    d = (np.linalg.norm(centres - tx, axis=-1) + np.linalg.norm(centres - rx, axis=-1)
         - np.linalg.norm(np.asarray(rx) - tx))
    return d <= near


def reachable(ok, start, max_cells):
    """Shortest 8-connected path lengths (cells) over ``ok`` from ``start`` (row, col); parents for paths."""
    h, w = ok.shape
    dist = np.full((h, w), np.inf)
    parent = -np.ones((h, w, 2), int)
    dist[start] = 0.0
    queue = [(0.0, start)]
    steps = [(-1, 0, 1), (1, 0, 1), (0, -1, 1), (0, 1, 1), (-1, -1, 1.414), (-1, 1, 1.414), (1, -1, 1.414), (1, 1, 1.414)]
    while queue:
        d, (r, c) = heapq.heappop(queue)
        if d > dist[r, c] or d > max_cells:
            continue
        for dr, dc, cost in steps:
            rr, cc = r + dr, c + dc
            if 0 <= rr < h and 0 <= cc < w and ok[rr, cc] and d + cost < dist[rr, cc]:
                dist[rr, cc] = d + cost
                parent[rr, cc] = (r, c)
                heapq.heappush(queue, (d + cost, (rr, cc)))
    return dist, parent


def drivable(fusion, robot_xy):
    """Where the robot may drive, from its own live map: (path cells, stop cells, start cell) or None.

    Stops keep CLEARANCE from every seen obstacle. Paths may come closer when the robot already stands
    closer than that (for example it started next to a wall): it may drive anywhere at least as far from
    obstacles as it is now (never nearer than one cell), so it can always leave the wall instead of being stuck."""
    grid = fusion.grid
    occ, free = (live_map(fusion.hits, fusion.free) > 0)
    clear = ndimage.distance_transform_edt(~occ) * CELL          # metres to the nearest seen obstacle
    r, c, inside = grid.index(np.asarray(robot_xy)[None])
    if not inside[0]:
        return None
    start = (int(r[0]), int(c[0]))
    stops = free & (clear >= CLEARANCE)
    ok = free & (clear >= max(CELL, min(CLEARANCE, clear[start])))
    ok[start] = True
    return ok, stops, start


def plan_stop(fusion, robot_xy, max_path=MAX_PATH):
    """Best next stop for the Wi-Fi, from the robot's own map and the localization heatmap.
    Returns dict(stop, path [N, 2], coverage q, gain, zone mask) or None when no useful stop is reachable."""
    grid = fusion.grid
    drive = drivable(fusion, robot_xy)
    if drive is None:
        return None
    ok, stops, start = drive
    dist, parent = reachable(ok, start, max_path / CELL)
    belief = np.asarray(fusion.belief).reshape(grid.shape)
    belief = belief / max(belief.sum(), 1e-12)
    centres = grid.centres
    best = None
    rows, cols = np.nonzero(np.isfinite(dist) & stops)
    for rr, cc in zip(rows[::2], cols[::2]):                        # every second candidate is enough
        path_m = dist[rr, cc] * CELL
        if path_m < MIN_MOVE / 1.5 or np.linalg.norm(centres[rr, cc] - robot_xy) < MIN_MOVE:
            continue
        mask = zone(centres, fusion.tx, centres[rr, cc])
        q = float(belief[mask].sum())
        score = binary_entropy(q) - DRIVE_COST * path_m
        if best is None or score > best[0]:
            best = (score, (rr, cc), q, mask, path_m)
    if best is None:
        return None
    score, cell, q, mask, path_m = best
    path, cur = [], cell
    while cur != start and cur[0] >= 0:
        path.append(centres[cur])
        cur = tuple(parent[cur])
    path = np.array(path[::-1])
    # keep every ~0.75 m as a waypoint (the controller smooths in between) and always the stop itself
    keep = np.r_[np.arange(0, len(path), 3), len(path) - 1] if len(path) else []
    return dict(stop=centres[cell], path=path[np.unique(keep)] if len(path) else path, coverage=q,
                gain=float(binary_entropy(q)), score=float(score), zone=mask, path_m=float(path_m))


def should_look(report):
    """Worth moving: nobody is visible to the LiDAR. Either a hidden person is reported (where exactly?) or
    nobody is reported, which may be a hidden person the system lost: search, checking the most likely area."""
    return report["status"] != "LoS"
