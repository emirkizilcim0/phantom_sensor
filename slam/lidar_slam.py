"""
lidar_slam.py: RPLIDAR A1M8 -> 2D SLAM -> occupancy grid (first building block of the project).

Pipeline
    RPLIDAR A1M8 --(rplidar-roboticia)--> scans (angle deg, distance mm)
        --> BreezySLAM (RMHC scan-to-map matcher; works without odometry)
        --> robot pose + raw map (uint8)
        --> ROS-style occupancy grid [g, g] int8 (-1 unknown, 0 free, 100 occupied)
        --> directly usable by LiDARFeatureExtractor / occupancy_to_channels()

Install
    pip install numpy matplotlib rplidar-roboticia
    BreezySLAM (C extension):
        git clone https://github.com/simondlevy/BreezySLAM
        cd BreezySLAM/python && python setup.py install
    (on Python >= 3.12 you may need `pip install setuptools` first)
    Linux serial permission:  sudo usermod -aG dialout $USER   (then log out/in)

Run
    python lidar_slam.py --port /dev/ttyUSB0 --record scans.npz     # live (Windows: --port COM3)
    python lidar_slam.py --replay scans.npz                          # no hardware needed
    python lidar_slam.py --port /dev/ttyUSB0 --no-gui                # headless (Raspberry Pi)

Move the robot SLOWLY: without odometry the matcher relies on overlap between consecutive
scans, and the A1M8 only delivers ~5.5 scans/s.
"""

from __future__ import annotations

import argparse
import os
import queue
import threading
import time
from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np


# --------------------------------------------------------------------------------------
# Config / data containers
# --------------------------------------------------------------------------------------
@dataclass
class SlamConfig:
    port: str = "/dev/ttyUSB0"
    baudrate: int = 115200            # RPLIDAR A1 family
    map_size_pixels: int = 500        # SLAM map is square
    map_size_meters: float = 10.0     # 10 m / 500 px = 2 cm per pixel; start pose = map centre
    grid_size: int = 100              # exported grid (map_size_pixels must be divisible by it)
    min_samples: int = 200            # scans with fewer valid points reuse the previous scan
    flip_angles: bool = False         # set True if the map comes out mirrored
    occupied_below: int = 100         # raw map value <= this  -> occupied (0 = wall in BreezySLAM)
    free_above: int = 150             # raw map value >= this  -> free     (~127 = unknown)
    random_seed: int = 9999
    display_fps: float = 3.0


@dataclass
class Scan:
    angles_deg: np.ndarray            # float32 [N]
    dists_mm: np.ndarray              # float32 [N]
    t: float                          # time.time() at arrival


@dataclass
class Pose:
    x_mm: float
    y_mm: float
    theta_deg: float


# --------------------------------------------------------------------------------------
# Scan sources
# --------------------------------------------------------------------------------------
class RPLidarScanSource:
    """Reads scans in a background thread so slow SLAM/plotting never overflows the serial buffer."""

    def __init__(self, port: str, baudrate: int = 115200, max_failures: int = 5):
        self.port, self.baudrate, self.max_failures = port, baudrate, max_failures
        self._q: "queue.Queue[Scan]" = queue.Queue(maxsize=2)
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self.exhausted = False
        self.error: Optional[Exception] = None

    def start(self) -> None:
        self._thread = threading.Thread(target=self._reader, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=5.0)

    def get(self, timeout: float = 1.0) -> Optional[Scan]:
        if self.error is not None:
            raise RuntimeError(f"LiDAR failed repeatedly: {self.error!r}")
        try:
            return self._q.get(timeout=timeout)
        except queue.Empty:
            return None

    def _put_latest(self, scan: Scan) -> None:
        try:
            self._q.put_nowait(scan)
        except queue.Full:                        # drop the oldest scan, keep the newest
            try:
                self._q.get_nowait()
            except queue.Empty:
                pass
            self._q.put_nowait(scan)

    def _reader(self) -> None:
        from rplidar import RPLidar  # imported lazily so the module works without the library

        failures = 0
        while not self._stop.is_set():
            lidar = None
            try:
                lidar = RPLidar(self.port, baudrate=self.baudrate, timeout=3)
                try:
                    print(f"[lidar] health: {lidar.get_health()}")
                except Exception:
                    pass
                first = True
                for raw in lidar.iter_scans():    # raw: list of (quality, angle_deg, distance_mm)
                    if self._stop.is_set():
                        break
                    if first:                     # the first revolution is usually partial
                        first = False
                        continue
                    failures = 0
                    arr = np.asarray([(a, d) for _, a, d in raw], dtype=np.float32)
                    if arr.size:
                        self._put_latest(Scan(arr[:, 0], arr[:, 1], time.time()))
            except Exception as e:                # RPLidarException, serial errors, ...
                failures += 1
                print(f"[lidar] {type(e).__name__}: {e} (failure {failures}/{self.max_failures})")
                if failures >= self.max_failures:
                    self.error = e
                    self.exhausted = True
                    return
            finally:
                if lidar is not None:
                    for fn in (lidar.stop, lidar.stop_motor, lidar.disconnect):
                        try:
                            fn()
                        except Exception:
                            pass
            if not self._stop.is_set():
                time.sleep(1.0)                   # let the USB serial settle, then reconnect


class ScanRecorder:
    """Stores scans so a mapping run can be replayed later without the hardware."""

    def __init__(self) -> None:
        self._angles: List[np.ndarray] = []
        self._dists: List[np.ndarray] = []
        self._t: List[float] = []

    def add(self, scan: Scan) -> None:
        self._angles.append(scan.angles_deg)
        self._dists.append(scan.dists_mm)
        self._t.append(scan.t)

    def save(self, path: str) -> None:
        if not self._t:
            return
        offsets = np.cumsum([0] + [len(a) for a in self._angles])
        np.savez_compressed(path,
                            angles=np.concatenate(self._angles),
                            dists=np.concatenate(self._dists),
                            offsets=offsets,
                            timestamps=np.asarray(self._t, dtype=np.float64))
        print(f"[rec] saved {len(self._t)} scans -> {path}")


class ReplayScanSource:
    def __init__(self, path: str, speed: float = 1.0):
        d = np.load(path)
        # Gonna configurate them according to original data.
        self._a, self._r = d["angles"], d["dists"]
        self._off, self._ts = d["offsets"], d["timestamps"]
        self._i, self._speed = 0, max(speed, 1e-3)
        self.exhausted = False

    def start(self) -> None:
        pass

    def stop(self) -> None:
        pass

    def get(self, timeout: float = 1.0) -> Optional[Scan]:
        if self._i >= len(self._ts):
            self.exhausted = True
            return None
        if self._i > 0:                           # pace playback like the original recording
            time.sleep(min(max(self._ts[self._i] - self._ts[self._i - 1], 0.0) / self._speed, 1.0))
        lo, hi = self._off[self._i], self._off[self._i + 1]
        scan = Scan(self._a[lo:hi].astype(np.float32), self._r[lo:hi].astype(np.float32), self._ts[self._i])
        self._i += 1
        return scan


# --------------------------------------------------------------------------------------
# Pure helpers (no hardware / SLAM dependency)
# --------------------------------------------------------------------------------------
def to_occupancy(raw_map: np.ndarray, occupied_below: int, free_above: int) -> np.ndarray:
    """BreezySLAM uint8 map (0 = wall, ~127 = unknown, 255 = free) -> int8 (-1 / 0 / 100)."""
    occ = np.full(raw_map.shape, -1, dtype=np.int8)
    occ[raw_map >= free_above] = 0
    occ[raw_map <= occupied_below] = 100          # applied last: walls win over free
    return occ


def downsample_occupancy(occ: np.ndarray, grid_size: int) -> np.ndarray:
    """
    Block-reduce [P, P] -> [g, g]. A block is occupied if ANY cell is occupied (thin walls
    survive), else free if any cell is free, else unknown.
    """
    p = occ.shape[0]
    if p % grid_size:
        raise ValueError(f"map size {p} is not divisible by grid size {grid_size}")
    b = p // grid_size
    blocks = occ.reshape(grid_size, b, grid_size, b).swapaxes(1, 2).reshape(grid_size, grid_size, -1)
    occupied = (blocks == 100).any(axis=-1)
    free = (blocks == 0).any(axis=-1)
    return np.where(occupied, 100, np.where(free, 0, -1)).astype(np.int8)


# --------------------------------------------------------------------------------------
# SLAM wrapper
# --------------------------------------------------------------------------------------
class LidarSlam:
    def __init__(self, cfg: SlamConfig):
        from breezyslam.algorithms import RMHC_SLAM   # lazy: needs the compiled BreezySLAM package
        from breezyslam.sensors import RPLidarA1

        if cfg.map_size_pixels % cfg.grid_size:
            raise ValueError("map_size_pixels must be divisible by grid_size")
        self.cfg = cfg
        self._slam = RMHC_SLAM(RPLidarA1(), cfg.map_size_pixels, cfg.map_size_meters,
                               random_seed=cfg.random_seed)
        self._mapbytes = bytearray(cfg.map_size_pixels * cfg.map_size_pixels)
        self._prev: Optional[Tuple[List[int], List[float]]] = None
        self.pose = Pose(cfg.map_size_meters * 500.0, cfg.map_size_meters * 500.0, 0.0)
        self.trajectory: List[Tuple[float, float]] = []

    # ---- core update -------------------------------------------------------------
    def update(self, scan: Scan) -> Optional[Pose]:
        ang, dist = scan.angles_deg, scan.dists_mm
        valid = dist > 0
        ang, dist = ang[valid], dist[valid]
        if self.cfg.flip_angles:
            ang = (360.0 - ang) % 360.0
        order = np.argsort(ang)
        ang, dist = ang[order], dist[order]

        if len(dist) >= self.cfg.min_samples:
            self._prev = (dist.astype(int).tolist(), ang.astype(float).tolist())
        elif self._prev is None:
            return None                                # not enough data yet
        d, a = self._prev                              # (reuses previous scan if this one is sparse)
        self._slam.update(d, scan_angles_degrees=a)

        x, y, th = self._slam.getpos()
        self.pose = Pose(float(x), float(y), float(th))
        self.trajectory.append((self.pose.x_mm, self.pose.y_mm))
        return self.pose

    # ---- map outputs -------------------------------------------------------------
    def raw_map(self) -> np.ndarray:
        """uint8 [P, P]; row = y, col = x."""
        self._slam.getmap(self._mapbytes)
        p = self.cfg.map_size_pixels
        return np.frombuffer(self._mapbytes, dtype=np.uint8).reshape(p, p).copy()

    def occupancy_grid(self, raw: Optional[np.ndarray] = None) -> np.ndarray:
        """int8 [g, g] in ROS convention (-1 unknown, 0 free, 100 occupied)."""
        raw = self.raw_map() if raw is None else raw
        occ = to_occupancy(raw, self.cfg.occupied_below, self.cfg.free_above)
        return downsample_occupancy(occ, self.cfg.grid_size)

    def grid_tensor(self, raw: Optional[np.ndarray] = None):
        """float32 torch tensor [1, 1, g, g] -> occupancy_to_channels() -> LiDARFeatureExtractor."""
        import torch
        return torch.from_numpy(self.occupancy_grid(raw).astype(np.float32))[None, None]

    # ---- coordinate helpers (for placing humans on the map later) ------------------
    @property
    def cell_mm(self) -> float:
        return self.cfg.map_size_meters * 1000.0 / self.cfg.grid_size

    def mm_to_cell(self, x_mm: float, y_mm: float) -> Tuple[int, int]:
        """World (mm) -> (row, col) in the exported grid."""
        g = self.cfg.grid_size
        col = int(np.clip(x_mm // self.cell_mm, 0, g - 1))
        row = int(np.clip(y_mm // self.cell_mm, 0, g - 1))
        return row, col

    def robot_xy_to_cell(self, x_m: float, y_m: float) -> Tuple[int, int]:
        """Point in the robot frame (x forward, y left, metres) -> (row, col) in the grid."""
        th = np.deg2rad(self.pose.theta_deg)
        wx = self.pose.x_mm + 1000.0 * (x_m * np.cos(th) - y_m * np.sin(th))
        wy = self.pose.y_mm + 1000.0 * (x_m * np.sin(th) + y_m * np.cos(th))
        return self.mm_to_cell(wx, wy)


# --------------------------------------------------------------------------------------
# Live runner
# --------------------------------------------------------------------------------------
def run(cfg: SlamConfig, source, record_path: Optional[str], out_dir: str, gui: bool) -> None:
    slam = LidarSlam(cfg)
    recorder = ScanRecorder() if record_path else None
    P, g = cfg.map_size_pixels, cfg.grid_size
    px_per_mm = P / (cfg.map_size_meters * 1000.0)

    plt = None
    if gui:
        import matplotlib.pyplot as plt
        plt.ion()
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 5.5))
        im1 = ax1.imshow(np.full((P, P), 127, np.uint8), cmap="gray", vmin=0, vmax=255)
        (traj_ln,) = ax1.plot([], [], "r-", lw=1)
        (dot1,) = ax1.plot([], [], "ro", ms=5)
        ax1.set_title("SLAM map (raw)")
        im2 = ax2.imshow(np.full((g, g), 127, np.uint8), cmap="gray", vmin=0, vmax=255,
                         interpolation="nearest")
        (dot2,) = ax2.plot([], [], "ro", ms=5)
        ax2.set_title(f"{g}x{g} grid (white free / black occupied / gray unknown)")

    source.start()
    n, t_draw = 0, 0.0
    try:
        while True:
            if gui and not plt.fignum_exists(fig.number):
                break
            scan = source.get(timeout=1.0)
            if scan is None:
                if source.exhausted:
                    break
                continue
            if recorder:
                recorder.add(scan)
            pose = slam.update(scan)
            n += 1
            if pose is None:
                continue
            if not gui and n % 10 == 0:
                print(f"[slam] scan {n}: x={pose.x_mm/1000:.2f} m  y={pose.y_mm/1000:.2f} m  "
                      f"theta={pose.theta_deg:.1f} deg")
            now = time.time()
            if gui and now - t_draw > 1.0 / cfg.display_fps:
                t_draw = now
                raw = slam.raw_map()
                grid = slam.occupancy_grid(raw)
                im1.set_data(raw)
                tr = np.asarray(slam.trajectory) * px_per_mm
                traj_ln.set_data(tr[:, 0], tr[:, 1])
                dot1.set_data([pose.x_mm * px_per_mm], [pose.y_mm * px_per_mm])
                im2.set_data(np.where(grid < 0, 127, np.where(grid > 0, 0, 255)).astype(np.uint8))
                r, c = slam.mm_to_cell(pose.x_mm, pose.y_mm)
                dot2.set_data([c], [r])
                plt.pause(0.001)
    except KeyboardInterrupt:
        pass
    finally:
        source.stop()
        os.makedirs(out_dir, exist_ok=True)
        if recorder:
            recorder.save(record_path)
        if n:
            raw = slam.raw_map()
            np.save(os.path.join(out_dir, "map_raw.npy"), raw)
            np.save(os.path.join(out_dir, "grid.npy"), slam.occupancy_grid(raw))
            np.save(os.path.join(out_dir, "trajectory_mm.npy"), np.asarray(slam.trajectory))
            print(f"[slam] saved map_raw.npy, grid.npy, trajectory_mm.npy to '{out_dir}' ({n} scans)")
            print(f"[slam] raw value histogram (tune --occupied-below / --free-above): "
                  f"{np.histogram(raw, bins=[0, 50, 100, 120, 135, 150, 200, 256])[0].tolist()}")


def main() -> None:
    ap = argparse.ArgumentParser(description="RPLIDAR A1M8 2D SLAM")
    ap.add_argument("--port", default="/dev/ttyUSB0")
    ap.add_argument("--baud", type=int, default=115200)
    ap.add_argument("--replay", help="replay a recorded .npz instead of using the LiDAR")
    ap.add_argument("--speed", type=float, default=1.0, help="replay speed factor")
    ap.add_argument("--record", help="save raw scans to this .npz")
    ap.add_argument("--out", default="slam_out")
    ap.add_argument("--no-gui", action="store_true")
    ap.add_argument("--map-pixels", type=int, default=500)
    ap.add_argument("--map-meters", type=float, default=10.0)
    ap.add_argument("--grid", type=int, default=100)
    ap.add_argument("--flip-angles", action="store_true", help="use if the map is mirrored")
    ap.add_argument("--occupied-below", type=int, default=100)
    ap.add_argument("--free-above", type=int, default=150)
    args = ap.parse_args()

    cfg = SlamConfig(port=args.port, baudrate=args.baud, map_size_pixels=args.map_pixels,
                     map_size_meters=args.map_meters, grid_size=args.grid,
                     flip_angles=args.flip_angles, occupied_below=args.occupied_below,
                     free_above=args.free_above)
    source = ReplayScanSource(args.replay, args.speed) if args.replay else RPLidarScanSource(cfg.port, cfg.baudrate)
    run(cfg, source, args.record, args.out, gui=not args.no_gui)


if __name__ == "__main__":
    main()