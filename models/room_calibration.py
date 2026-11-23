"""Empty-room calibration files: record once per room setup, load at every start-up.

Every model in the pipeline measures CSI *relative to the same room when empty*. That
reference is what the first 8 s of each simulated recording provide. On hardware you do not
want to wait (or clear the room) at every start, so the reference is saved to a file:

    # From a recording whose first 8 s are known to be empty (simulation or ESP32 capture)
    python -m models.room_calibration --data datasets/robot_test/room_c/test_seed_317.npz --out calibration/room_c.npz

    # Use it: detection starts after the 4 s CSI buffer instead of after calibration
    python -m simulation.robot_testing.evaluate_unseen_rooms --gui --pipeline pose_erm --data datasets/robot_test/room_c/test_seed_331.npz --calibration calibration/room_c.npz

File contents: ``empty_links`` [T, K, 52] amplitude per receiver (T >= 400 packets at 100 Hz),
``tx``, ``rx_list`` [K, 2], ``room`` [2], obstacle rectangles, and metadata. Loading checks
that the geometry matches the room being monitored: a calibration is only valid for the
Tx/Rx placement it was recorded with.

Recalibrate when a Tx or Rx moves, furniture near the links moves, or the empty-room
score drifts (see the README section "Calibration in a real experiment").
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np

SAMPLE_RATE = 100
MIN_PACKETS = 400
MOTION_LIMIT = 2.0


def calibration_motion(empty_links):
    """Hardware-independent check that nothing moved during the calibration capture.

    Ratio of the spread of 1 s averages of log-amplitude to the spread that packet noise alone
    would give (median over receivers and subcarriers). An empty, still room gives about 1
    whatever the radio's noise level; in the simulations empty rooms gave <= 0.94, a walking
    person >= 6.8 and a driving robot 1.1-10. Above ``MOTION_LIMIT`` the reference is unusable.
    """
    x = np.log(np.maximum(np.asarray(empty_links, np.float64), 1e-9))
    x = x[:, None] if x.ndim == 2 else x
    if len(x) < 2 * SAMPLE_RATE:
        raise ValueError("Need at least 2 s of CSI to check the calibration")
    noise = np.diff(x, axis=0).std(0) / np.sqrt(2)
    t = len(x) // SAMPLE_RATE * SAMPLE_RATE
    slow = x[:t].reshape(-1, SAMPLE_RATE, *x.shape[1:]).mean(1).std(0)
    return float(np.median(slow / np.maximum(noise / np.sqrt(SAMPLE_RATE), 1e-12)))


def save_calibration(path, empty_links, tx, rx_list, room, obstacles=(), source="", verified_empty_by="", force=False):
    empty_links = np.asarray(empty_links, np.float32)
    if empty_links.ndim == 2:
        empty_links = empty_links[:, None]
    if empty_links.ndim != 3 or empty_links.shape[2] != 52 or len(empty_links) < MIN_PACKETS:
        raise ValueError("Calibration needs at least 400 packets x receivers x 52 subcarriers")
    if not np.isfinite(empty_links).all() or empty_links.mean() <= 0:
        raise ValueError("Calibration CSI must be finite and positive")
    rx_list = np.asarray(rx_list, float).reshape(-1, np.asarray(rx_list).shape[-1])[:, :2]
    if len(rx_list) != empty_links.shape[1]:
        raise ValueError("One receiver position per CSI link is required")
    motion = calibration_motion(empty_links)
    if motion > MOTION_LIMIT and not force:
        raise ValueError(f"Something moved during calibration (motion ratio {motion:.2f} > {MOTION_LIMIT}). "
                         "Clear the room, park the robot away from the links and record again.")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path, kind="empty_room_calibration_v1", empty_links=empty_links, tx=np.asarray(tx, float)[:2],
        rx_list=rx_list, room=np.asarray(room, float)[:2],
        obstacle_xy=np.array([np.asarray(c, float)[:2] for c, _ in obstacles]).reshape(-1, 2),
        obstacle_size=np.array([np.asarray(s, float)[:2] for _, s in obstacles]).reshape(-1, 2),
        fs=SAMPLE_RATE, created_unix=time.time(), source=str(source), verified_empty_by=str(verified_empty_by),
        motion_ratio=motion)
    return path


def load_calibration(path):
    with np.load(path, allow_pickle=False) as z:
        if str(z["kind"]) != "empty_room_calibration_v1":
            raise ValueError(f"{path} is not an empty-room calibration file")
        return dict(empty_links=z["empty_links"], tx=z["tx"], rx_list=z["rx_list"], room=z["room"],
                    obstacles=list(zip(z["obstacle_xy"], z["obstacle_size"])), source=str(z["source"]),
                    verified_empty_by=str(z["verified_empty_by"]), created_unix=float(z["created_unix"]),
                    motion_ratio=float(z["motion_ratio"]) if "motion_ratio" in z.files else None)


def check_geometry(calibration, tx, rx_list, room, tolerance_m=0.05):
    """Raise if the calibration was recorded with a different Tx/Rx placement or room."""
    rx_list = np.asarray(rx_list, float)[:, :2]
    k = calibration["empty_links"].shape[1]
    if k < len(rx_list):
        raise ValueError(f"Calibration covers {k} receivers, the room has {len(rx_list)}")
    same = (np.allclose(calibration["tx"], np.asarray(tx)[:2], atol=tolerance_m)
            and np.allclose(calibration["rx_list"][:len(rx_list)], rx_list, atol=tolerance_m)
            and np.allclose(calibration["room"], np.asarray(room)[:2], atol=tolerance_m))
    if not same:
        raise ValueError("Calibration geometry differs from this room: recalibrate after moving Tx/Rx")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, required=True, help="recording .npz with csi_links (or csi_stream)")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--start-s", type=float, default=0.0)
    parser.add_argument("--seconds", type=float, default=8.0)
    parser.add_argument("--force", action="store_true", help="save even if motion was detected during the capture")
    args = parser.parse_args()
    if args.seconds * SAMPLE_RATE < MIN_PACKETS:
        parser.error("Use at least 4 s of empty-room CSI (8-30 s recommended)")
    with np.load(args.data, allow_pickle=False) as z:
        links = np.abs(z["csi_links"]) if "csi_links" in z.files else np.abs(z["csi_stream"][:, 0])[:, None]
        rx = z["rx_list"][:, :2] if "rx_list" in z.files else z["rx"][None, :2]
        a, b = int(args.start_s * SAMPLE_RATE), int((args.start_s + args.seconds) * SAMPLE_RATE)
        occupied = [k for k in ("present_t", "robot_present_t") if k in z.files and z[k][a:b].any()]
        if occupied:
            parser.error(f"The labels say the room is not empty in that span ({', '.join(occupied)})")
        obstacles = list(zip(z["obstacle_xy"], z["obstacle_size"])) if "obstacle_xy" in z.files else []
        try:
            out = save_calibration(args.out, links[a:b], z["tx"], rx, z["room"], obstacles, source=str(args.data),
                                   verified_empty_by="simulation labels" if "present_t" in z.files else "operator",
                                   force=args.force)
        except ValueError as error:
            parser.error(str(error))
    print(f"Saved {out}: {b - a} packets x {links.shape[1]} receivers, "
          f"motion ratio {calibration_motion(links[a:b]):.2f} (limit {MOTION_LIMIT})")


if __name__ == "__main__":
    main()
