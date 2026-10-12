"""
s3dis_maps.py: Stanford S3DIS point clouds -> 2D maps for the simulation.

For every Area_k it builds raster layers (one cell = `res` metres, row = y, col = x):
    occ   : everything a 2D LiDAR at robot height would hit (walls, doors, furniture, ...)
    wall  : only the building structure (wall/column/door/window) -> used for RF attenuation
    floor : cells that have floor (walkable space)
    zone  : room id per floor cell (1..R, 0 = none) -> room-level labels for "which room is the human in"

Expected layout (both Stanford3dDataset_v1.2 and the Aligned version):
    <root>/Area_1/office_1/Annotations/wall_1.txt     lines: "x y z r g b"
Only the Annotations/*.txt files are read (the room-level file would just duplicate them).

Usage:
    python s3dis_maps.py --root D:/datasets/Stanford3dDataset_v1.2 --out maps --areas Area_1 Area_5 --stride 3
"""

from __future__ import annotations

import argparse
import json
import os
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np

OCC_CLASSES = {"wall", "column", "window", "door", "bookcase", "board", "sofa", "table", "chair", "clutter", "beam"}
WALL_CLASSES = {"wall", "column", "window", "door"}


# ------------------------------------------------------------------ reading
def read_xyz(path: str, stride: int = 1) -> np.ndarray:
    """Read x,y,z from an S3DIS annotation file. Tolerates the few corrupted lines in the dataset."""
    try:
        import pandas as pd
        df = pd.read_csv(path, sep=" ", header=None, usecols=[0, 1, 2], dtype=np.float64,
                         on_bad_lines="skip", engine="c")
        arr = df.to_numpy()
    except Exception:                                   # no pandas, or a malformed token -> slow tolerant path
        rows = []
        with open(path, "r", errors="ignore") as f:
            for line in f:
                p = line.split()
                if len(p) < 3:
                    continue
                try:
                    rows.append((float(p[0]), float(p[1]), float(p[2])))
                except ValueError:
                    continue
        arr = np.asarray(rows, dtype=np.float64).reshape(-1, 3)
    arr = arr[np.isfinite(arr).all(axis=1)]
    return arr[::max(stride, 1)]


def _class_of(filename: str) -> str:
    return os.path.splitext(filename)[0].rsplit("_", 1)[0].lower()   # "wall_12.txt" -> "wall"


# ------------------------------------------------------------------ raster helpers
def dilate(mask: np.ndarray, iters: int = 1) -> np.ndarray:
    out = mask.copy()
    for _ in range(iters):
        p = np.pad(out, 1)
        out = (p[:-2, 1:-1] | p[2:, 1:-1] | p[1:-1, :-2] | p[1:-1, 2:] | p[1:-1, 1:-1]
               | p[:-2, :-2] | p[:-2, 2:] | p[2:, :-2] | p[2:, 2:])
    return out


def erode(mask: np.ndarray, iters: int = 1) -> np.ndarray:
    return ~dilate(~mask, iters)


@dataclass
class AreaMap:
    occ: np.ndarray            # bool [H, W]
    wall: np.ndarray           # bool [H, W]
    floor: np.ndarray          # bool [H, W]
    zone: np.ndarray           # int16 [H, W]
    res: float
    origin: Tuple[float, float]
    rooms: List[str]

    @property
    def shape_m(self) -> Tuple[float, float]:
        return self.occ.shape[0] * self.res, self.occ.shape[1] * self.res

    def save(self, path: str) -> None:
        np.savez_compressed(path, occ=self.occ, wall=self.wall, floor=self.floor, zone=self.zone,
                            res=self.res, origin=np.asarray(self.origin), rooms=np.array(json.dumps(self.rooms)))

    @staticmethod
    def load(path: str) -> "AreaMap":
        d = np.load(path)
        return AreaMap(d["occ"], d["wall"], d["floor"], d["zone"], float(d["res"]),
                       (float(d["origin"][0]), float(d["origin"][1])), json.loads(str(d["rooms"])))

    def free_mask(self, robot_radius_m: float = 0.2) -> np.ndarray:
        """Walkable cells at least `robot_radius_m` away from obstacles."""
        free = self.floor & ~self.occ
        return erode(free, max(int(round(robot_radius_m / self.res)), 0))


# ------------------------------------------------------------------ conversion
def build_area_map(area_dir: str, res: float = 0.05, band: Tuple[float, float] = (0.15, 0.50),
                   stride: int = 2, dilate_iters: int = 1, verbose: bool = True) -> AreaMap:
    """
    band: height window (m above each room's floor) that the simulated 2D LiDAR 'sees'.
    Walls are kept over the same band, so a doorway stays a gap and tables show up as legs/edges.
    """
    rooms = sorted(r for r in os.listdir(area_dir) if os.path.isdir(os.path.join(area_dir, r, "Annotations")))
    if not rooms:
        raise FileNotFoundError(f"no <room>/Annotations folders under {area_dir}")

    per_room: List[Dict[str, np.ndarray]] = []
    for r in rooms:
        ann = os.path.join(area_dir, r, "Annotations")
        files = [f for f in sorted(os.listdir(ann)) if f.endswith(".txt")]
        floor_pts = [read_xyz(os.path.join(ann, f), stride) for f in files if _class_of(f) == "floor"]
        floor_pts = np.concatenate(floor_pts) if floor_pts else np.zeros((0, 3))
        occ_pts, wall_pts = [], []
        pending = [(f, _class_of(f)) for f in files if _class_of(f) in OCC_CLASSES]
        loaded = {f: read_xyz(os.path.join(ann, f), stride) for f, _ in pending}
        floor_z = float(np.median(floor_pts[:, 2])) if len(floor_pts) else \
            float(np.percentile(np.concatenate(list(loaded.values()))[:, 2], 2)) if loaded else 0.0
        for f, cls in pending:
            p = loaded[f]
            p = p[(p[:, 2] >= floor_z + band[0]) & (p[:, 2] <= floor_z + band[1])][:, :2]
            occ_pts.append(p)
            if cls in WALL_CLASSES:
                wall_pts.append(p)
        cat = lambda L: np.concatenate(L) if L else np.zeros((0, 2))
        per_room.append({"floor": floor_pts[:, :2], "occ": cat(occ_pts), "wall": cat(wall_pts)})
        if verbose:
            print(f"  {r}: floor {len(floor_pts)}, band points {len(per_room[-1]['occ'])}")

    allxy = np.concatenate([np.concatenate([d["floor"], d["occ"]]) for d in per_room])
    x0, y0 = allxy.min(axis=0) - res
    x1, y1 = allxy.max(axis=0) + res
    W, H = int(np.ceil((x1 - x0) / res)) + 1, int(np.ceil((y1 - y0) / res)) + 1
    occ = np.zeros((H, W), bool)
    wall = np.zeros((H, W), bool)
    floor = np.zeros((H, W), bool)
    zone = np.zeros((H, W), np.int16)

    def idx(p):
        return np.clip(((p[:, 1] - y0) / res).astype(int), 0, H - 1), np.clip(((p[:, 0] - x0) / res).astype(int), 0, W - 1)

    for k, d in enumerate(per_room, start=1):
        for key, layer in (("occ", occ), ("wall", wall), ("floor", floor)):
            if len(d[key]):
                layer[idx(d[key])] = True
        if len(d["floor"]):
            zr, zc = idx(d["floor"])
            zone[zr, zc] = k
    # close pinholes from sparse scanning
    occ, wall = dilate(occ, dilate_iters), dilate(wall, dilate_iters)
    floor = dilate(floor, 1) & ~occ
    # propagate room ids into the 1-cell gaps created by the floor dilation
    zone_d = zone.copy()
    for _ in range(2):
        nz = np.zeros_like(zone_d)
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                sh = np.roll(np.roll(zone_d, dy, 0), dx, 1)
                nz = np.where((nz == 0) & (sh > 0), sh, nz)
        zone_d = np.where(zone_d > 0, zone_d, nz)
    zone_d[~floor] = 0
    return AreaMap(occ, wall, floor, zone_d, res, (float(x0), float(y0)), rooms)


def main() -> None:
    ap = argparse.ArgumentParser(description="S3DIS -> 2D simulation maps")
    ap.add_argument("--root", required=True, help="folder containing Area_1 ... Area_6")
    ap.add_argument("--out", default="datasets/lidar_scans/s3edis_maps", help="output folder")
    ap.add_argument("--areas", nargs="*", help="e.g. Area_1 Area_5 (default: all found)")
    ap.add_argument("--res", type=float, default=0.05)
    ap.add_argument("--stride", type=int, default=2, help="keep every n-th point (speed)")
    ap.add_argument("--band", type=float, nargs=2, default=(0.15, 0.50))
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    areas = args.areas or sorted(a for a in os.listdir(args.root) if a.startswith("Area_"))
    for a in areas:
        print(f"[s3dis] {a}")
        m = build_area_map(os.path.join(args.root, a), args.res, tuple(args.band), args.stride)
        path = os.path.join(args.out, f"{a}.npz")
        m.save(path)
        h, w = m.shape_m
        print(f"[s3dis] saved {path}  ({w:.1f} x {h:.1f} m, {len(m.rooms)} rooms, "
              f"{int(m.floor.sum() * m.res ** 2)} m2 floor)")


if __name__ == "__main__":
    main()
