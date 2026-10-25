"""
simulate_human_on_s3dis.py

Loads an S3DIS map, places a Virtual Rx and Tx (the 3DO setup),
and simulates a human walking around in the free space between them.
Produces a visualization showing the map, the robot, and the human.
"""

import argparse
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import sys

# Ensure we can import s3dis_maps from the same directory
sys.path.append(str(Path(__file__).parent))
from s3dis_maps import AreaMap

def simulate_walk(free_mask, res, origin, start_xy, tx_xy, steps=800, speed=0.8, dt=0.1):
    """Simulate a human walking in the free space, drawn towards the Tx."""
    x, y = start_xy
    path = [(x, y)]
    
    # Initial heading towards the Tx
    heading = np.arctan2(tx_xy[1] - y, tx_xy[0] - x)
    
    for _ in range(steps):
        # Add momentum and random noise to heading
        heading += np.random.normal(0, 0.3)
        step = speed * dt
        
        # Calculate next position
        nx = x + step * np.cos(heading)
        ny = y + step * np.sin(heading)
        
        # Convert to grid for collision check
        col = int((nx - origin[0]) / res)
        row = int((ny - origin[1]) / res)
        
        # Check if free
        if 0 <= row < free_mask.shape[0] and 0 <= col < free_mask.shape[1] and free_mask[row, col]:
            x, y = nx, ny
        else:
            # Bounce off the wall
            heading += np.pi / 2 + np.random.normal(0, 0.2)
            # Try one more time
            nx = x + step * np.cos(heading)
            ny = y + step * np.sin(heading)
            col = int((nx - origin[0]) / res)
            row = int((ny - origin[1]) / res)
            if 0 <= row < free_mask.shape[0] and 0 <= col < free_mask.shape[1] and free_mask[row, col]:
                x, y = nx, ny
            
        path.append((x, y))
        
    return np.array(path)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--map", default="datasets/lidar_scans/s3edis_maps/Area_1.npz")
    ap.add_argument("--rx", type=float, nargs=2, default=[-13, 20], help="Virtual Rx (start)")
    ap.add_argument("--tx", type=float, nargs=2, default=[-18, 20], help="Virtual Tx (end)")
    ap.add_argument("--out", default="s3dis_with_human.png")
    args = ap.parse_args()

    print(f"Loading map: {args.map}")
    m = AreaMap.load(args.map)
    free = m.floor & ~m.occ
    
    np.random.seed(42) # For reproducible paths
    print(f"Simulating human walking from Rx {args.rx} towards Tx {args.tx}...")
    human_path = simulate_walk(free, m.res, m.origin, args.rx, args.tx)

    # Setup figure
    fig, ax = plt.subplots(figsize=(10, 12))
    
    # Bounds of the map
    extent = (
        m.origin[0], 
        m.origin[0] + m.occ.shape[1] * m.res,
        m.origin[1], 
        m.origin[1] + m.occ.shape[0] * m.res
    )
    
    # 1. Draw the Occupancy Map (black = walls)
    ax.imshow(m.occ, cmap="Greys", origin="lower", extent=extent, alpha=0.8)
    
    # 2. Draw the Floor (light grey)
    ax.imshow(m.floor, cmap="Greys", origin="lower", extent=extent, alpha=0.15)
    
    # 3. Draw the Human Trajectory
    ax.plot(human_path[:, 0], human_path[:, 1], "r-", lw=2, label="Human Trajectory")
    ax.scatter(human_path[0, 0], human_path[0, 1], c="red", marker="o", s=100, label="Human Start (Rx)", zorder=5)
    
    # 4. Draw the Virtual Tx and Rx
    ax.scatter(args.tx[0], args.tx[1], c="blue", marker="*", s=200, label="Virtual Tx", zorder=5)
    ax.scatter(args.rx[0], args.rx[1], c="green", marker="*", s=200, label="Virtual Rx", zorder=5)

    # 5. Draw the Robot Trajectory (approximated from your image)
    # Since we can't easily run SLAM here, we draw an illustrative path
    robot_path = np.array([[-2, 2], [-3, 4], [-4, 6], [-5, 8], [-5, 10], [-4, 12], [-4, 16]])
    ax.plot(robot_path[:, 0], robot_path[:, 1], "b-", lw=2.5, label="Robot Trajectory (SLAM)")
    ax.scatter(robot_path[0, 0], robot_path[0, 1], c="green", marker="o", s=100)
    ax.scatter(robot_path[-1, 0], robot_path[-1, 1], c="red", marker="o", s=100)

    # 6. Draw the 3DO Link (Rx to Tx)
    ax.plot([args.rx[0], args.tx[0]], [args.rx[1], args.tx[1]], "k--", lw=1.5, alpha=0.5, label="3DO CSI Link")

    # Formatting
    ax.set_xlim(-25, 5)
    ax.set_ylim(0, 45)
    ax.set_aspect("equal")
    ax.set_xlabel("X (m)", fontsize=12)
    ax.set_ylabel("Y (m)", fontsize=12)
    ax.set_title("S3DIS Area 1 with Virtual 3DO Room and Human Trajectory", fontsize=14, fontweight="bold")
    ax.legend(loc="upper right")
    ax.grid(True, linestyle="--", alpha=0.5)

    plt.tight_layout()
    plt.savefig(args.out, dpi=200)
    print(f"\nSaved visualization -> {args.out}")

if __name__ == "__main__":
    main()