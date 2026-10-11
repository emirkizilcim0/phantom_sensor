
"""
generate_lidar_simulation.py

Generate synthetic 2D LiDAR scans for the existing lidar_model.py SLAM pipeline.

Output format:
    angles:    concatenated scan angles in degrees
    dists:     concatenated scan distances in millimetres
    offsets:   scan boundaries
    timestamps: synthetic scan timestamps

Run:
    python .\configuration\generate_lidar_simulation.py
    python .\configuration\generate_lidar_simulation.py --scans 300 --seed 42
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np


# All geometry coordinates are metres in a world frame centred at (0, 0).
ROOM = (-4.5, 4.5, -4.0, 4.0)  # xmin, xmax, ymin, ymax

# Axis-aligned rectangular obstacles: xmin, xmax, ymin, ymax.
OBSTACLES = [
    (-3.5, -2.7, 1.5, 2.3),
    (2.8, 3.6, 1.8, 2.6),
    (-3.5, -2.7, -2.5, -1.7),
    (2.8, 3.6, -2.6, -1.8),
    (-0.5, 0.5, 2.8, 3.3),
]


def rectangle_segments(rect):
    """Return the four boundary segments of an axis-aligned rectangle."""
    xmin, xmax, ymin, ymax = rect
    corners = [
        (xmin, ymin),
        (xmax, ymin),
        (xmax, ymax),
        (xmin, ymax),
    ]
    return list(zip(corners, corners[1:] + corners[:1]))


def build_segments():
    """Build room-wall and obstacle-boundary line segments."""
    return (
        rectangle_segments(ROOM)
        + [
            segment
            for obstacle in OBSTACLES
            for segment in rectangle_segments(obstacle)
        ]
    )


SEGMENTS = build_segments()


def ray_segment_distance(px, py, dx, dy, segment):
    """
    Distance from a ray origin to its first intersection with a line segment.
    Ray: P + t * D, t >= 0.
    Segment: A + u * (B - A), 0 <= u <= 1.
    Returns distance in metres or None.
    """
    (ax, ay), (bx, by) = segment
    sx, sy = bx - ax, by - ay

    denominator = dx * sy - dy * sx
    if abs(denominator) < 1e-10:
        return None

    qx, qy = ax - px, ay - py
    t = (qx * sy - qy * sx) / denominator
    u = (qx * dy - qy * dx) / denominator

    if t >= 0 and 0 <= u <= 1:
        return t

    return None


def cast_scan(
    x,
    y,
    heading_rad,
    angles_deg,
    rng,
    max_range_m=8.0,
    noise_std_m=0.01,
):
    """Cast a 2D LiDAR scan from a robot pose."""
    distances = np.full(len(angles_deg), max_range_m, dtype=np.float32)

    for i, angle_deg in enumerate(angles_deg):
        angle = heading_rad + np.deg2rad(angle_deg)
        dx, dy = np.cos(angle), np.sin(angle)

        hits = []
        for segment in SEGMENTS:
            distance = ray_segment_distance(x, y, dx, dy, segment)
            if distance is not None and distance <= max_range_m:
                hits.append(distance)

        if hits:
            distances[i] = min(hits)

    # Approximate range measurement noise.
    distances += rng.normal(0.0, noise_std_m, len(distances))
    distances = np.clip(distances, 0.05, max_range_m)

    # Existing SLAM code expects millimetres.
    return (distances * 1000.0).astype(np.float32)


def robot_pose(t):
    """
    Smooth figure-eight-like path.
    Returns x, y in metres and heading in radians.
    """
    x = 2.2 * np.sin(t)
    y = 1.5 * np.sin(2.0 * t)

    dx = 2.2 * np.cos(t)
    dy = 3.0 * np.cos(2.0 * t)
    heading = np.arctan2(dy, dx)

    return x, y, heading


def save_environment_plot(path, trajectory):
    """Save a ground-truth environment plot for comparison with SLAM output."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 7))

    for segment in SEGMENTS:
        (x1, y1), (x2, y2) = segment
        ax.plot([x1, x2], [y1, y2], "k-", linewidth=2)

    trajectory = np.asarray(trajectory)
    ax.plot(trajectory[:, 0], trajectory[:, 1], "b-", label="Ground-truth path")
    ax.plot(*trajectory[0], "go", label="Start")
    ax.plot(*trajectory[-1], "ro", label="End")

    ax.set_aspect("equal")
    ax.set_xlabel("X (m)")
    ax.set_ylabel("Y (m)")
    ax.set_title("Simulated environment and robot trajectory")
    ax.grid(True)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="datasets/lidar_scans/simulated_scans.npz")
    parser.add_argument("--scans", type=int, default=240)
    parser.add_argument("--beams", type=int, default=360)
    parser.add_argument("--period", type=float, default=1.0 / 5.5)
    parser.add_argument("--noise", type=float, default=0.01)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.scans < 2:
        parser.error("--scans must be at least 2")
    if args.beams < 200:
        parser.error("--beams must be at least 200 for the current SLAM settings")
    if args.period <= 0 or args.noise < 0:
        parser.error("--period must be positive and --noise non-negative")

    rng = np.random.default_rng(args.seed)

    # Do not duplicate 360 degrees: 0, 1, ..., 359.
    angles = np.linspace(
        0.0, 360.0, args.beams, endpoint=False, dtype=np.float32
    )

    all_angles = []
    all_distances = []
    offsets = [0]
    trajectory = []

    for i in range(args.scans):
        t = 2.0 * np.pi * 2.0 * i / (args.scans - 1)
        x, y, heading = robot_pose(t)

        distances = cast_scan(
            x, y, heading, angles, rng,
            noise_std_m=args.noise,
        )

        all_angles.append(angles.copy())
        all_distances.append(distances)
        offsets.append(offsets[-1] + len(angles))
        trajectory.append((x, y, heading))

    # ReplayScanSource uses timestamp differences to pace playback.
    timestamps = (
        time.time() + np.arange(args.scans, dtype=np.float64) * args.period
    )

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    np.savez_compressed(
        out_path,
        angles=np.concatenate(all_angles),
        dists=np.concatenate(all_distances),
        offsets=np.asarray(offsets, dtype=np.int64),
        timestamps=timestamps,
    )

    trajectory = np.asarray(trajectory, dtype=np.float64)
    trajectory_path = out_path.with_name(out_path.stem + "ground_truth.npy")
    np.save(trajectory_path, trajectory)

    plot_path = out_path.with_name(out_path.stem + "environment.png")
    save_environment_plot(plot_path, trajectory[:, :2])

    print(f"Saved scans: {out_path.resolve()}")
    print(f"Scan count: {args.scans}")
    print(f"Beams per scan: {args.beams}")
    print(f"Distance range: {np.min(all_distances):.1f}–"
          f"{np.max(all_distances):.1f} mm")
    print(f"Ground-truth poses: {trajectory_path.resolve()}")
    print(f"Environment plot: {plot_path.resolve()}")


if __name__ == "__main__":
    main()
