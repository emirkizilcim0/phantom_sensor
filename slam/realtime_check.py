"""Real-time check: how long the robot-side software takes per LiDAR scan and per Wi-Fi decision, on the CPU.

    python slam/realtime_check.py

Uses a recorded mission's scans and CSI as input. Real time needs < 182 ms per scan (5.5 Hz LiDAR) and
< 250 ms per Wi-Fi decision (one every 0.25 s); both run on the laptop.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "slam"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from person_fusion import PersonFusion  # noqa: E402
from robot_rx_slam import StartFrame  # noqa: E402
from scan_matching_slam import ScanMatchingSlam  # noqa: E402


def main(mission=ROOT / "datasets/robot_rx/area1_north_s3.npz", scans=300):
    torch.set_num_threads(4)
    z = np.load(mission)
    frame = StartFrame(z["patrol_pose"][0])
    fusion = PersonFusion(ROOT / "slam_out", z["patrol_pose"][0][:2], z["tx"][:2])
    slam = ScanMatchingSlam()
    t_slam, t_fusion = [], []
    for i in range(scans):
        t0 = time.perf_counter()
        pose = slam.update(z["patrol_angles"][i], z["patrol_dists"][i], z["patrol_odom"][i])
        t1 = time.perf_counter()
        robot = frame.to_map(pose[:2])[0]
        fusion.scan(float(i) / 5.5, 1 / 5.5, z["patrol_angles"][i], z["patrol_dists"][i], robot, frame.heading(pose), False)
        fusion.report(float(i) / 5.5, robot)
        t_slam.append(t1 - t0)
        t_fusion.append(time.perf_counter() - t1)
    fusion.csi_start(robot)
    t_csi = []
    for k in range(40):
        w = z["sense_csi"][0][k * 10:k * 10 + 400]
        t0 = time.perf_counter()
        fusion.csi_window(0.0, w)
        t_csi.append(time.perf_counter() - t0)
    ms = lambda v: f"median {np.median(v) * 1000:.0f} ms, 95% {np.percentile(v, 95) * 1000:.0f} ms"
    total = np.array(t_slam) + np.array(t_fusion)
    print(f"SLAM per scan:                         {ms(t_slam)}")
    print(f"DR-SPAAM + presence + localization:    {ms(t_fusion)}")
    print(f"Total per scan (budget 182 ms):        {ms(total)}  -> {'REAL TIME' if np.percentile(total, 95) < 0.182 else 'TOO SLOW'}")
    print(f"Wi-Fi network per decision (budget 250 ms): {ms(t_csi)}")


if __name__ == "__main__":
    main()
