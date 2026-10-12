"""
generate_lidar_simulation.py

Generates synthetic 2D LiDAR scans for slam/lidar_slam.py by raycasting 
directly against a required AreaMap .npz file.

Output artifacts:
    .npz                      : raw LiDAR scans (angles, dists, offsets, timestamps)
    _ground_truth.npy         : exact (x, y, heading) pose array
    _environment.png          : visual plot overlaying trajectory on floor map

Usage:
    python simulation/generate_lidar_simulation.py --map datasets/maps/Area_1.npz --out datasets/lidar_scans/area1_scans.npz
"""

#
# CONVERSION IS DONE HERE.
# DECIDING IF IT IS GOING TO BE REDUCED LIKE THAT OR NOT.
#

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Optional, Tuple

import numpy as np


# --------------------------------------------------------------------------------------
# Grid Raycasting Engine
# --------------------------------------------------------------------------------------
def cast_scan_grid(
    x_m: float,
    y_m: float,
    heading_rad: float,
    angles_deg: np.ndarray,
    occ: np.ndarray,
    res: float,
    origin: Tuple[float, float],
    max_range_m: float = 12.0,
    noise_std_m: float = 0.01,
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """Raycasts on a 2D boolean occupancy grid."""
    if rng is None:
        rng = np.random.default_rng()

    H, W = occ.shape
    x0, y0 = origin

    rads = heading_rad + np.deg2rad(angles_deg)
    cos_a, sin_a = np.cos(rads), np.sin(rads)

    # March along rays at half-cell resolution steps
    step_size = res * 0.5
    steps = np.arange(0.15, max_range_m, step_size, dtype=np.float32)

    ray_x = x_m + steps[:, None] * cos_a[None, :]
    ray_y = y_m + steps[:, None] * sin_a[None, :]

    cols = np.clip(np.floor((ray_x - x0) / res).astype(int), 0, W - 1)
    rows = np.clip(np.floor((ray_y - y0) / res).astype(int), 0, H - 1)

    hits = occ[rows, cols]  # [S, B] boolean

    distances = np.full(len(angles_deg), max_range_m, dtype=np.float32)
    has_hit = hits.any(axis=0)
    first_hit = np.argmax(hits, axis=0)

    for b in range(len(angles_deg)):
        if has_hit[b]:
            distances[b] = steps[first_hit[b]]

    distances += rng.normal(0.0, noise_std_m, len(distances)).astype(np.float32)
    distances = np.clip(distances, 0.15, max_range_m)

    return distances * 1000.0  # Output in millimetres


# --------------------------------------------------------------------------------------
# Smooth Lookahead Navigation Engine
# --------------------------------------------------------------------------------------
def generate_map_trajectory(
    floor: np.ndarray,
    occ: np.ndarray,
    res: float,
    origin: Tuple[float, float],
    n_scans: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Generates a realistic, smooth robot exploration path with lookahead obstacle avoidance."""
    H, W = occ.shape
    x0, y0 = origin

    free_rows, free_cols = np.where(floor & ~occ)
    if len(free_rows) == 0:
        raise ValueError("No valid walkable cells found in AreaMap.")

    # Select a random starting location on the walkable floor
    idx = rng.integers(0, len(free_rows))
    curr_x = (free_cols[idx] + 0.5) * res + x0
    curr_y = (free_rows[idx] + 0.5) * res + y0
    heading = rng.uniform(0, 2 * np.pi)

    trajectory = []
    step_dist = 0.06  # ~0.33 m/s moving speed at 5.5 Hz
    max_turn_rate = 0.12  # Maximum curvature limit (rad per frame)

    # Sensor probe angles relative to forward heading
    probe_offsets = np.deg2rad([-75, -45, -20, 0, 20, 45, 75])

    for _ in range(n_scans):
        trajectory.append((curr_x, curr_y, heading))

        best_heading = heading
        max_score = -1.0

        # Evaluate forward clearance for candidate steering directions
        for pa in probe_offsets:
            cand_heading = heading + pa
            clearance = 0.0

            # Raycast probe up to 2.0 meters ahead
            for d in np.arange(0.1, 2.0, res * 0.5):
                px = curr_x + d * np.cos(cand_heading)
                py = curr_y + d * np.sin(cand_heading)
                r = int((py - y0) / res)
                c = int((px - x0) / res)

                if 0 <= r < H and 0 <= c < W and not occ[r, c] and floor[r, c]:
                    clearance = d
                else:
                    break

            # Score prioritizes open space while preferring straight motion
            score = clearance * (1.0 - 0.25 * abs(pa))
            if score > max_score:
                max_score = score
                best_heading = cand_heading

        # Smoothly apply heading change (angular rate limiting)
        heading_diff = (best_heading - heading + np.pi) % (2 * np.pi) - np.pi
        heading += np.clip(heading_diff, -max_turn_rate, max_turn_rate) + rng.normal(0.0, 0.015)

        # Update position
        curr_x += step_dist * np.cos(heading)
        curr_y += step_dist * np.sin(heading)

    return np.array(trajectory, dtype=np.float64)


# --------------------------------------------------------------------------------------
# Visual Export Helper
# --------------------------------------------------------------------------------------
def save_simulation_plot(
    path: Path,
    occ: np.ndarray,
    res: float,
    origin: Tuple[float, float],
    trajectory: np.ndarray,
) -> None:
    """Saves a PNG overlaying the generated robot trajectory onto the floor map."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    H, W = occ.shape
    x0, y0 = origin
    x1, y1 = x0 + W * res, y0 + H * res

    fig, ax = plt.subplots(figsize=(9, 8))

    # Render floor plan background
    ax.imshow(
        occ,
        cmap="binary",
        origin="lower",
        extent=[x0, x1, y0, y1],
        alpha=0.7,
    )

    # Plot robot path
    ax.plot(trajectory[:, 0], trajectory[:, 1], "b-", linewidth=1.5, label="Robot trajectory")
    ax.plot(trajectory[0, 0], trajectory[0, 1], "go", ms=7, label="Start")
    ax.plot(trajectory[-1, 0], trajectory[-1, 1], "ro", ms=7, label="End")

    ax.set_aspect("equal")
    ax.set_xlabel("X (m)")
    ax.set_ylabel("Y (m)")
    ax.set_title("Simulated LiDAR Scan Trajectory on AreaMap")
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.legend(loc="upper right")

    plt.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


# --------------------------------------------------------------------------------------
# Main Script Entry Point
# --------------------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(
        description="Generate synthetic 2D LiDAR scans from an AreaMap .npz file."
    )
    parser.add_argument(
        "--map",
        required=True,
        help="Path to an AreaMap .npz file (e.g. datasets/maps/Area_1.npz)",
    )
    parser.add_argument(
        "--out",
        default="datasets/lidar_scans/simulated_scans.npz",
        help="Output .npz path for raw LiDAR scans",
    )
    parser.add_argument("--scans", type=int, default=240, help="Number of scan frames")
    parser.add_argument("--beams", type=int, default=360, help="Beams per 360 degree scan")
    parser.add_argument("--period", type=float, default=1.0 / 5.5, help="Scan interval (s)")
    parser.add_argument("--noise", type=float, default=0.01, help="Measurement noise std (m)")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    map_path = Path(args.map)
    if not map_path.exists():
        parser.error(f"Required map file '{map_path}' does not exist.")

    print(f"[sim] Loading mandatory AreaMap from '{map_path}'...")
    d = np.load(map_path, allow_pickle=True)

    if "occ" not in d or "floor" not in d:
        parser.error(
            f"Invalid AreaMap file '{map_path}'. Missing required 'occ' or 'floor' arrays."
        )

    occ, floor = d["occ"], d["floor"]
    res = float(d["res"]) if "res" in d else 0.05
    origin = tuple(d["origin"].tolist()) if "origin" in d else (0.0, 0.0)

    rng = np.random.default_rng(args.seed)
    angles = np.linspace(0.0, 360.0, args.beams, endpoint=False, dtype=np.float32)

    print(f"[sim] Generating {args.scans} poses across walkable map area...")
    trajectory = generate_map_trajectory(
        floor, occ, res, origin, args.scans, rng
    )

    all_angles, all_distances, offsets = [], [], [0]

    print("[sim] Raycasting 2D LiDAR scans...")
    for i in range(args.scans):
        x, y, heading = trajectory[i]
        dists = cast_scan_grid(
            x,
            y,
            heading,
            angles,
            occ,
            res,
            origin,
            max_range_m=12.0,
            noise_std_m=args.noise,
            rng=rng,
        )
        all_angles.append(angles.copy())
        all_distances.append(dists)
        offsets.append(offsets[-1] + len(angles))

    timestamps = time.time() + np.arange(args.scans, dtype=np.float64) * args.period

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # 1. Save .npz scans
    np.savez_compressed(
        out_path,
        angles=np.concatenate(all_angles),
        dists=np.concatenate(all_distances),
        offsets=np.asarray(offsets, dtype=np.int64),
        timestamps=timestamps,
    )

    # 2. Save .npy ground-truth poses
    trajectory_path = out_path.with_name(out_path.stem + "_ground_truth.npy")
    np.save(trajectory_path, trajectory)

    # 3. Save .png environment plot
    png_path = out_path.with_name(out_path.stem + "_environment.png")
    save_simulation_plot(png_path, occ, res, origin, trajectory[:, :2])

    print(f"[sim] Saved scan data         -> '{out_path.resolve()}'")
    print(f"[sim] Saved ground-truth path -> '{trajectory_path.resolve()}'")
    print(f"[sim] Saved environment plot  -> '{png_path.resolve()}'")


if __name__ == "__main__":
    main()