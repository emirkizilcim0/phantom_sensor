"""Procedural buildings: random floor plans for more variety than the six S3DIS areas.

Each building is a rectangle of 11-17 m x 10-16 m split into rooms by one of three layouts:
    corridor  a corridor (1.4-2.2 m wide) along the long side, rooms on both sides
    bsp       recursive splits (offices / flats), rooms 2.4-6 m
    mixed     a corridor on one side, recursive splits on the rest (some open-plan halls)
Walls are 0.10-0.25 m thick; doors (0.8-1.0 m) follow a random spanning tree of the room adjacency plus
some extra doors, so every room is reachable; furniture boxes (desks, cabinets, tables) are placed away
from doors. The result is saved in the same format as the S3DIS maps (simulation/s3dis_maps.py), so the
mission simulator (simulation/s3dis_robot_mission.py --area Proc_XX) and every model run on it unchanged.

    python -m simulation.procedural_building --first 1 --count 30   -> datasets/lidar_scans/s3edis_maps/Proc_01.npz ...

Version 2 (--v2, Proc_25 onwards): closer to real offices. Some rooms get a partial wall (L-shaped rooms and
alcoves), large rooms get columns, rooms get 2-8 pieces of furniture plus 3-10 small objects (chairs, plants,
bins). Every addition keeps the floor connected for a 0.25 m-radius body and keeps doors clear.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy import ndimage

AREA_DIR = Path("datasets/lidar_scans/s3edis_maps")
RES = 0.05
MIN_SIDE = 2.4


def split(rect, rng, max_side, min_side=MIN_SIDE):
    """Recursive split of (x0, y0, x1, y1) until no side is longer than max_side."""
    x0, y0, x1, y1 = rect
    w, h = x1 - x0, y1 - y0
    if max(w, h) <= max_side and rng.random() < 0.85 or max(w, h) < 2 * min_side:
        return [rect]
    vertical = w > h if abs(w - h) > 1.0 else rng.random() < 0.5
    side = w if vertical else h
    if side < 2 * min_side:
        vertical, side = not vertical, h if vertical else w
        if side < 2 * min_side:
            return [rect]
    cut = rng.uniform(min_side, side - min_side)
    if vertical:
        a, b = (x0, y0, x0 + cut, y1), (x0 + cut, y0, x1, y1)
    else:
        a, b = (x0, y0, x1, y0 + cut), (x0, y0 + cut, x1, y1)
    return split(a, rng, max_side, min_side) + split(b, rng, max_side, min_side)


def strip_rooms(rect, rng, along_x, lo=2.5, hi=5.0):
    x0, y0, x1, y1 = rect
    a, b = (x0, x1) if along_x else (y0, y1)
    cuts, p = [a], a
    while b - p > hi:
        p += rng.uniform(lo, hi)
        if b - p < lo:
            break
        cuts.append(p)
    cuts.append(b)
    return [(u, y0, v, y1) if along_x else (x0, u, x1, v) for u, v in zip(cuts[:-1], cuts[1:])]


def layout(W, H, rng):
    kind = rng.choice(["corridor", "bsp", "mixed"], p=[0.35, 0.35, 0.30])
    along_x = W >= H
    L, S = (W, H) if along_x else (H, W)
    rooms, corridor = [], None
    if kind == "corridor" and S >= 2 * MIN_SIDE + 1.4:
        cw = rng.uniform(1.4, 2.2)
        c0 = rng.uniform(MIN_SIDE, S - MIN_SIDE - cw)
        bands = [(0, c0), (c0 + cw, S)]
        corridor = (0, c0, L, c0 + cw)
        for u, v in bands:
            rooms += strip_rooms((0, u, L, v), rng, True)
        rooms.append(corridor)
    elif kind == "mixed" and S >= MIN_SIDE + 1.4:
        cw = rng.uniform(1.4, 2.0)
        at_low = rng.random() < 0.5
        corridor = (0, 0, L, cw) if at_low else (0, S - cw, L, S)
        rest = (0, cw, L, S) if at_low else (0, 0, L, S - cw)
        rooms = split(rest, rng, max_side=rng.uniform(5.0, 8.0)) + [corridor]
    else:
        kind = "bsp"
        rooms = split((0, 0, L, S), rng, max_side=rng.uniform(4.0, 6.0))
    if not along_x:                                    # rotate back: (x along L) -> (y along L)
        rooms = [(y0, x0, y1, x1) for x0, y0, x1, y1 in rooms]
    return str(kind), rooms


def shared_edge(a, b, eps=1e-6):
    """Shared wall segment between two rooms: ('v', x, lo, hi) or ('h', y, lo, hi) or None."""
    ax0, ay0, ax1, ay1 = a
    bx0, by0, bx1, by1 = b
    for x in ((ax1,) if abs(ax1 - bx0) < eps else ()) + ((ax0,) if abs(ax0 - bx1) < eps else ()):
        lo, hi = max(ay0, by0), min(ay1, by1)
        if hi - lo >= 1.2:
            return ("v", x, lo, hi)
    for y in ((ay1,) if abs(ay1 - by0) < eps else ()) + ((ay0,) if abs(ay0 - by1) < eps else ()):
        lo, hi = max(ax0, bx0), min(ax1, bx1)
        if hi - lo >= 1.2:
            return ("h", y, lo, hi)
    return None


def _connected(free):
    lab, _ = ndimage.label(ndimage.binary_erosion(free, iterations=5))      # a 0.25 m-radius body still fits
    sizes = np.bincount(lab.ravel())[1:]
    return len(sizes) and sizes.max() >= 0.97 * sizes.sum()


def build(seed, v2=False):
    rng = np.random.default_rng(seed)
    W, H = rng.uniform(11, 17), rng.uniform(10, 16)
    kind, rooms = layout(W, H, rng)
    t = float(rng.uniform(0.10, 0.25))
    margin = 0.5
    nx, ny = int(np.ceil((W + 2 * margin) / RES)), int(np.ceil((H + 2 * margin) / RES))
    origin = np.array([-margin, -margin])
    xs = origin[0] + (np.arange(nx) + 0.5) * RES
    ys = origin[1] + (np.arange(ny) + 0.5) * RES
    X, Y = np.meshgrid(xs, ys)
    inside = (X > 0) & (X < W) & (Y > 0) & (Y < H)
    wall = np.zeros((ny, nx), bool)
    zone = np.zeros((ny, nx), np.int16)
    half = t / 2
    # outer wall
    wall |= ((X > -half) & (X < W + half) & (Y > -half) & (Y < H + half)) & ~((X > half) & (X < W - half) & (Y > half) & (Y < H - half))
    for k, (x0, y0, x1, y1) in enumerate(rooms, start=1):
        zone[(X >= x0) & (X < x1) & (Y >= y0) & (Y < y1)] = k
        for xe in (x0, x1):
            wall |= (np.abs(X - xe) < half) & (Y > y0 - half) & (Y < y1 + half) & inside
        for ye in (y0, y1):
            wall |= (np.abs(Y - ye) < half) & (X > x0 - half) & (X < x1 + half) & inside
    # doors: spanning tree of the adjacency (random order) + extra doors
    n = len(rooms)
    edges = [(i, j, e) for i in range(n) for j in range(i + 1, n) if (e := shared_edge(rooms[i], rooms[j]))]
    rng.shuffle(edges)
    parent = list(range(n))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a
    doors = []
    for i, j, e in edges:
        if find(i) != find(j):
            parent[find(i)] = find(j)
            doors.append(e)
        elif rng.random() < 0.25:
            doors.append(e)
    door_xy = []
    for d, c, lo, hi in doors:
        wd = rng.uniform(0.8, 1.0)
        if hi - lo < wd + 0.4:
            continue
        a = rng.uniform(lo + 0.2, hi - 0.2 - wd)
        if d == "v":
            m = (np.abs(X - c) < half + RES) & (Y > a) & (Y < a + wd)
            door_xy.append((c, a + wd / 2))
        else:
            m = (np.abs(Y - c) < half + RES) & (X > a) & (X < a + wd)
            door_xy.append((a + wd / 2, c))
        wall &= ~m
    # furniture
    furn = np.zeros_like(wall)
    door_xy = np.array(door_xy) if door_xy else np.zeros((0, 2))
    extras = dict(stub_walls=0, columns=0, small_objects=0)
    if v2:                                  # partial walls (L-shapes, alcoves) and columns
        for k, (x0, y0, x1, y1) in enumerate(rooms, start=1):
            rw, rh = x1 - x0, y1 - y0
            if min(rw, rh) >= 3.5 and rng.random() < 0.45:
                vertical = rng.random() < 0.5
                frac = rng.uniform(0.4, 0.65)
                if vertical:                                  # wall at x = c from the bottom or top edge
                    c = rng.uniform(x0 + 0.35 * rw, x1 - 0.35 * rw)
                    lo, hi = (y0, y0 + frac * rh) if rng.random() < 0.5 else (y1 - frac * rh, y1)
                    m = (np.abs(X - c) < half) & (Y > lo - half) & (Y < hi + half)
                else:
                    c = rng.uniform(y0 + 0.35 * rh, y1 - 0.35 * rh)
                    lo, hi = (x0, x0 + frac * rw) if rng.random() < 0.5 else (x1 - frac * rw, x1)
                    m = (np.abs(Y - c) < half) & (X > lo - half) & (X < hi + half)
                near_door = len(door_xy) and np.any([np.min(np.hypot(X[m] - dx, Y[m] - dy)) < 1.0 for dx, dy in door_xy]) if m.any() else True
                if m.any() and not near_door and _connected(inside & ~(wall | m)):
                    wall |= m
                    extras["stub_walls"] += 1
            if rw * rh > 25 and min(rw, rh) >= 3.0 and rng.random() < 0.5:
                for _ in range(rng.integers(1, 5)):
                    sz = rng.uniform(0.3, 0.5)
                    cx, cy = rng.uniform(x0 + 1.2, x1 - 1.2), rng.uniform(y0 + 1.2, y1 - 1.2)
                    box = (np.abs(X - cx) < sz / 2) & (np.abs(Y - cy) < sz / 2)
                    if _connected(inside & ~(wall | box)):
                        wall |= box
                        extras["columns"] += 1
    for k, (x0, y0, x1, y1) in enumerate(rooms, start=1):
        rw, rh = x1 - x0, y1 - y0
        if min(rw, rh) < 2.0:
            continue
        for _ in range(rng.integers(2, 9) if v2 else rng.integers(0, 5)):
            kind_f = rng.choice(["desk", "cabinet", "table"])
            if kind_f == "desk":
                fw, fh = rng.uniform(1.0, 1.6), rng.uniform(0.5, 0.8)
            elif kind_f == "cabinet":
                fw, fh = rng.uniform(0.4, 0.6), rng.uniform(0.8, 1.8)
            else:
                fw = fh = rng.uniform(0.8, 1.4)
            if rng.random() < 0.5:
                fw, fh = fh, fw
            if fw > rw - 1.2 or fh > rh - 1.2:
                continue
            if kind_f == "table":
                cx, cy = rng.uniform(x0 + 0.6 + fw / 2, x1 - 0.6 - fw / 2), rng.uniform(y0 + 0.6 + fh / 2, y1 - 0.6 - fh / 2)
            else:                                           # against a wall
                side = rng.integers(4)
                cx = rng.uniform(x0 + half + fw / 2, x1 - half - fw / 2)
                cy = rng.uniform(y0 + half + fh / 2, y1 - half - fh / 2)
                cx = {0: x0 + half + fw / 2 + 0.02, 1: x1 - half - fw / 2 - 0.02}.get(side, cx)
                cy = {2: y0 + half + fh / 2 + 0.02, 3: y1 - half - fh / 2 - 0.02}.get(side, cy)
            if len(door_xy) and np.min(np.hypot(door_xy[:, 0] - cx, door_xy[:, 1] - cy)) < 1.2 + max(fw, fh) / 2:
                continue
            box = (np.abs(X - cx) < fw / 2) & (np.abs(Y - cy) < fh / 2)
            trial = furn | box
            free = inside & ~wall & ~trial
            lab, _ = ndimage.label(ndimage.binary_erosion(free, iterations=5))      # a 0.25 m-radius body still fits
            sizes = np.bincount(lab.ravel())[1:]
            if len(sizes) and sizes.max() >= 0.97 * sizes.sum():
                furn = trial
        if v2:                              # small objects anywhere in the room: chairs, plants, bins
            for _ in range(rng.integers(3, 11)):
                sz = rng.uniform(0.3, 0.55)
                cx, cy = rng.uniform(x0 + 0.4, x1 - 0.4), rng.uniform(y0 + 0.4, y1 - 0.4)
                if len(door_xy) and np.min(np.hypot(door_xy[:, 0] - cx, door_xy[:, 1] - cy)) < 0.9:
                    continue
                trial = furn | ((np.abs(X - cx) < sz / 2) & (np.abs(Y - cy) < sz / 2))
                if _connected(inside & ~wall & ~trial):
                    furn = trial
                    extras["small_objects"] += 1
    occ = wall | furn
    floor = inside & ~wall
    zone[~floor] = 0
    names = [f"{'corridor' if r == rooms[-1] and kind != 'bsp' else 'room'}_{k}" for k, r in enumerate(rooms, start=1)]
    return dict(occ=occ, wall=wall, floor=floor, zone=zone, res=RES, origin=origin, rooms=np.array(json.dumps(names))), \
        dict(kind=kind, size=[round(W, 2), round(H, 2)], rooms=n, doors=len(doors), wall_thickness=round(t, 3), **extras,
             window=[round(float(origin[0]), 2), round(float(origin[1]), 2), round(W + margin, 2), round(H + margin, 2)])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--first", type=int, default=1)
    ap.add_argument("--count", type=int, default=30)
    ap.add_argument("--preview", type=Path, default=None, help="save a PNG sheet of the floor plans")
    ap.add_argument("--v2", action="store_true", help="cluttered, irregular rooms (version 2)")
    args = ap.parse_args()
    AREA_DIR.mkdir(parents=True, exist_ok=True)
    info = {}
    for i in range(args.first, args.first + args.count):
        maps, meta = build(1000 + i, v2=args.v2)
        name = f"Proc_{i:02d}"
        np.savez_compressed(AREA_DIR / f"{name}.npz", **maps)
        info[name] = meta
        print(name, json.dumps(meta), flush=True)
    if args.preview:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        k = len(info)
        cols = min(6, k)
        fig, axes = plt.subplots((k + cols - 1) // cols, cols, figsize=(3 * cols, 3 * ((k + cols - 1) // cols)))
        for ax, name in zip(np.atleast_1d(axes).ravel(), info):
            d = np.load(AREA_DIR / f"{name}.npz")
            img = np.where(d["wall"], 0.0, np.where(d["occ"], 0.45, np.where(d["floor"], 1.0, 0.8)))
            ax.imshow(img, origin="lower", cmap="gray", vmin=0, vmax=1)
            ax.set_title(f"{name} {info[name]['kind']}", fontsize=8)
            ax.axis("off")
        for ax in np.atleast_1d(axes).ravel()[k:]:
            ax.axis("off")
        fig.tight_layout()
        fig.savefig(args.preview, dpi=80)
    return info


if __name__ == "__main__":
    main()
