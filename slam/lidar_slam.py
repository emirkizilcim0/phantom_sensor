"""RPLIDAR A1M8 -> BreezySLAM -> continuously updated robot-centred views.

Both map panels follow the estimated robot pose. The default workspace is 100 m
square to greatly delay reaching the fixed SLAM map boundary. BreezySLAM itself
uses a fixed-size map; truly unlimited mapping requires a tiled/submap SLAM backend.

Install:
    pip install numpy matplotlib rplidar-roboticia
    # Install BreezySLAM separately if it is not already available.

Examples:
    python lidar_slam_robot_centered.py --port COM3
    python lidar_slam_robot_centered.py --replay scans.npz --speed 1.5
    python lidar_slam_robot_centered.py --port COM3 --map-meters 100 --map-pixels 2000 --grid 200 --view-meters 8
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


@dataclass
class SlamConfig:
    port: str = "COM3"
    baudrate: int = 115200
    map_size_pixels: int = 2000
    map_size_meters: float = 100.0
    grid_size: int = 200
    min_samples: int = 200
    flip_angles: bool = False
    occupied_below: int = 100
    free_above: int = 150
    random_seed: int = 9999
    display_fps: float = 8.0
    view_meters: float = 6.0


@dataclass
class Scan:
    angles_deg: np.ndarray
    dists_mm: np.ndarray
    t: float


@dataclass
class Pose:
    x_mm: float
    y_mm: float
    theta_deg: float


class RPLidarScanSource:
    """Read LiDAR scans in a background thread, keeping only the newest scans."""

    def __init__(self, port: str, baudrate: int = 115200, max_failures: int = 5):
        self.port = port
        self.baudrate = baudrate
        self.max_failures = max_failures
        self._q: queue.Queue[Scan] = queue.Queue(maxsize=2)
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
        except queue.Full:
            try:
                self._q.get_nowait()
            except queue.Empty:
                pass
            try:
                self._q.put_nowait(scan)
            except queue.Full:
                pass

    def _reader(self) -> None:
        try:
            from rplidar import RPLidar
        except ImportError as exc:
            self.error = RuntimeError("Missing dependency. Install with: pip install rplidar-roboticia")
            self.exhausted = True
            return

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
                for raw in lidar.iter_scans():
                    if self._stop.is_set():
                        break
                    if first:  # the first revolution is often incomplete
                        first = False
                        continue
                    failures = 0
                    arr = np.asarray([(angle, distance) for _, angle, distance in raw], dtype=np.float32)
                    if arr.size:
                        self._put_latest(Scan(arr[:, 0], arr[:, 1], time.time()))
            except Exception as exc:
                failures += 1
                print(f"[lidar] {type(exc).__name__}: {exc} (failure {failures}/{self.max_failures})")
                if failures >= self.max_failures:
                    self.error = exc
                    self.exhausted = True
                    return
            finally:
                if lidar is not None:
                    for fn in (getattr(lidar, "stop", None), getattr(lidar, "stop_motor", None), getattr(lidar, "disconnect", None)):
                        if fn is not None:
                            try:
                                fn()
                            except Exception:
                                pass
            if not self._stop.is_set():
                time.sleep(1.0)


class ReplayScanSource:
    """Replay a scan file created by this script's --record option."""

    def __init__(self, path: str, speed: float = 1.0):
        with np.load(path) as data:
            required = {"angles", "dists", "offsets", "timestamps"}
            missing = required.difference(data.files)
            if missing:
                raise ValueError(f"Replay file is missing keys: {sorted(missing)}. This must be a recorded LiDAR scan file.")
            self._a = data["angles"]
            self._r = data["dists"]
            self._off = data["offsets"]
            self._ts = data["timestamps"]
        self._i = 0
        self._speed = max(float(speed), 1e-3)
        self.exhausted = False

    def start(self) -> None:
        pass

    def stop(self) -> None:
        pass

    def get(self, timeout: float = 1.0) -> Optional[Scan]:
        if self._i >= len(self._ts):
            self.exhausted = True
            return None
        if self._i > 0:
            delay = max(float(self._ts[self._i] - self._ts[self._i - 1]), 0.0) / self._speed
            time.sleep(min(delay, 1.0))
        lo, hi = int(self._off[self._i]), int(self._off[self._i + 1])
        scan = Scan(self._a[lo:hi].astype(np.float32), self._r[lo:hi].astype(np.float32), float(self._ts[self._i]))
        self._i += 1
        return scan


class ScanRecorder:
    def __init__(self) -> None:
        self.angles: List[np.ndarray] = []
        self.dists: List[np.ndarray] = []
        self.timestamps: List[float] = []

    def add(self, scan: Scan) -> None:
        self.angles.append(scan.angles_deg.copy())
        self.dists.append(scan.dists_mm.copy())
        self.timestamps.append(scan.t)

    def save(self, path: str) -> None:
        if not self.timestamps:
            return
        offsets = np.cumsum([0] + [len(a) for a in self.angles])
        np.savez_compressed(
            path,
            angles=np.concatenate(self.angles),
            dists=np.concatenate(self.dists),
            offsets=offsets,
            timestamps=np.asarray(self.timestamps, dtype=np.float64),
        )
        print(f"[rec] saved {len(self.timestamps)} scans -> {path}")


def to_occupancy(raw_map: np.ndarray, occupied_below: int, free_above: int) -> np.ndarray:
    """Convert BreezySLAM map values to ROS-style occupancy: -1 unknown, 0 free, 100 occupied."""
    occ = np.full(raw_map.shape, -1, dtype=np.int8)
    occ[raw_map >= free_above] = 0
    occ[raw_map <= occupied_below] = 100
    return occ


def downsample_occupancy(
    occ: np.ndarray,
    grid_size: int,
    occupied_ratio: float = 0.18,
    free_ratio: float = 0.55,
) -> np.ndarray:
    """Reduce resolution without letting one noisy occupied pixel black out a whole cell.

    A coarse cell is occupied only when a meaningful fraction of its source pixels are
    occupied. Otherwise it is free when enough pixels are confidently free; remaining
    cells stay unknown. This is better suited to exporting a coarse planning grid.
    """
    p = occ.shape[0]
    if occ.ndim != 2 or occ.shape[1] != p:
        raise ValueError("occupancy map must be square")
    if p % grid_size:
        raise ValueError(f"map size {p} is not divisible by grid size {grid_size}")
    block = p // grid_size
    blocks = occ.reshape(grid_size, block, grid_size, block).transpose(0, 2, 1, 3).reshape(grid_size, grid_size, -1)
    count = blocks.shape[-1]
    occupied_fraction = np.count_nonzero(blocks == 100, axis=-1) / count
    free_fraction = np.count_nonzero(blocks == 0, axis=-1) / count
    result = np.full((grid_size, grid_size), -1, dtype=np.int8)
    result[free_fraction >= free_ratio] = 0
    result[occupied_fraction >= occupied_ratio] = 100  # occupied takes precedence
    return result


def occupancy_display(raw_map: np.ndarray, occupied_below: int, free_above: int) -> np.ndarray:
    """Convert raw SLAM values directly to a high-resolution display image.

    White=free, black=occupied, grey=unknown. Do not display the coarse exported
    grid here: with a large global map its cells can be too large for local viewing.
    """
    out = np.full(raw_map.shape, 127, dtype=np.uint8)
    out[raw_map >= free_above] = 255
    out[raw_map <= occupied_below] = 0
    return out


class LidarSlam:
    def __init__(self, cfg: SlamConfig):
        try:
            from breezyslam.algorithms import RMHC_SLAM
            from breezyslam.sensors import RPLidarA1
        except ImportError as exc:
            raise RuntimeError(
                "BreezySLAM is not installed in this Python environment. Install BreezySLAM's Python package first."
            ) from exc
        if cfg.map_size_pixels % cfg.grid_size:
            raise ValueError("map_size_pixels must be divisible by grid_size")
        self.cfg = cfg
        self._slam = RMHC_SLAM(
            RPLidarA1(), cfg.map_size_pixels, cfg.map_size_meters, random_seed=cfg.random_seed
        )
        self._mapbytes = bytearray(cfg.map_size_pixels * cfg.map_size_pixels)
        self._prev: Optional[Tuple[List[int], List[float]]] = None
        # BreezySLAM starts at the centre of its fixed map.
        centre_mm = cfg.map_size_meters * 500.0
        self.pose = Pose(centre_mm, centre_mm, 0.0)
        self.trajectory: List[Tuple[float, float]] = []

    def update(self, scan: Scan) -> Optional[Pose]:
        angles, dists = scan.angles_deg, scan.dists_mm
        valid = np.isfinite(angles) & np.isfinite(dists) & (dists > 0)
        angles, dists = angles[valid], dists[valid]
        if self.cfg.flip_angles:
            angles = (360.0 - angles) % 360.0
        order = np.argsort(angles)
        angles, dists = angles[order], dists[order]
        if len(dists) >= self.cfg.min_samples:
            self._prev = (dists.astype(int).tolist(), angles.astype(float).tolist())
        elif self._prev is None:
            return None
        distances, sorted_angles = self._prev
        self._slam.update(distances, scan_angles_degrees=sorted_angles)
        x, y, theta = self._slam.getpos()
        self.pose = Pose(float(x), float(y), float(theta))
        self.trajectory.append((self.pose.x_mm, self.pose.y_mm))
        return self.pose

    def raw_map(self) -> np.ndarray:
        self._slam.getmap(self._mapbytes)
        p = self.cfg.map_size_pixels
        return np.frombuffer(self._mapbytes, dtype=np.uint8).reshape(p, p).copy()

    def occupancy_grid(self, raw: Optional[np.ndarray] = None) -> np.ndarray:
        if raw is None:
            raw = self.raw_map()
        return downsample_occupancy(to_occupancy(raw, self.cfg.occupied_below, self.cfg.free_above), self.cfg.grid_size)

    @property
    def cell_mm(self) -> float:
        return self.cfg.map_size_meters * 1000.0 / self.cfg.grid_size

    def mm_to_pixel(self, x_mm: float, y_mm: float) -> Tuple[float, float]:
        """Return (column, row) in the raw map image."""
        px_per_mm = self.cfg.map_size_pixels / (self.cfg.map_size_meters * 1000.0)
        return x_mm * px_per_mm, y_mm * px_per_mm

    def mm_to_grid(self, x_mm: float, y_mm: float) -> Tuple[float, float]:
        """Return (column, row) in the downsampled occupancy grid."""
        return x_mm / self.cell_mm, y_mm / self.cell_mm


def run(cfg: SlamConfig, source, record_path: Optional[str], out_dir: str, gui: bool) -> None:
    slam = LidarSlam(cfg)
    recorder = ScanRecorder() if record_path else None
    p = cfg.map_size_pixels
    grid_size = cfg.grid_size
    px_per_mm = p / (cfg.map_size_meters * 1000.0)
    view_half_px = cfg.view_meters * 500.0 * px_per_mm

    plt = fig = None
    if gui:
        import matplotlib.pyplot as plt_module
        plt = plt_module
        plt.ion()
        fig, (ax_raw, ax_grid) = plt.subplots(1, 2, figsize=(13, 6))
        fig.canvas.manager.set_window_title("Robot-centred LiDAR SLAM") if hasattr(fig.canvas.manager, "set_window_title") else None
        initial_raw = np.full((p, p), 127, dtype=np.uint8)
        raw_im = ax_raw.imshow(initial_raw, cmap="gray", vmin=0, vmax=255, origin="upper", interpolation="nearest")
        (raw_traj,) = ax_raw.plot([], [], "r-", linewidth=1.2, label="trajectory")
        (raw_robot,) = ax_raw.plot([], [], "ro", markersize=6, label="robot")
        ax_raw.set_title("Raw SLAM map — robot-centred view")
        ax_raw.set_xlabel("Map x (pixels)")
        ax_raw.set_ylabel("Map y (pixels)")
        ax_raw.legend(loc="upper right")
        initial_grid = np.full((p, p), 127, dtype=np.uint8)
        grid_im = ax_grid.imshow(initial_grid, cmap="gray", vmin=0, vmax=255, origin="upper", interpolation="nearest")
        (grid_robot,) = ax_grid.plot([], [], "ro", markersize=6, label="robot")
        ax_grid.set_title("Occupancy grid — robot-centred, full-resolution view")
        ax_grid.set_xlabel("Map x (pixels)")
        ax_grid.set_ylabel("Map y (pixels)")
        ax_grid.legend(loc="upper right")
        status = fig.suptitle("Waiting for scans…")
        fig.tight_layout()

    source.start()
    n = 0
    t_draw = 0.0
    try:
        while True:
            if gui and fig is not None and not plt.fignum_exists(fig.number):
                break
            scan = source.get(timeout=1.0)
            if scan is None:
                if getattr(source, "exhausted", False):
                    break
                continue
            if recorder:
                recorder.add(scan)
            pose = slam.update(scan)
            n += 1
            if pose is None:
                continue
            if not gui and n % 10 == 0:
                print(f"[slam] scan {n}: x={pose.x_mm / 1000:.2f} m, y={pose.y_mm / 1000:.2f} m, theta={pose.theta_deg:.1f}°")

            now = time.time()
            if gui and now - t_draw >= 1.0 / max(cfg.display_fps, 0.1):
                t_draw = now
                raw = slam.raw_map()
                grid = slam.occupancy_grid(raw)
                # For display: white=free, black=occupied, grey=unknown.
                # Render the local occupancy view from the full-resolution SLAM map.
                # The exported grid remains coarse for downstream models/planning.
                grid_display = occupancy_display(raw, cfg.occupied_below, cfg.free_above)
                raw_im.set_data(raw)
                grid_im.set_data(grid_display)

                trajectory = np.asarray(slam.trajectory, dtype=float)
                if trajectory.size:
                    raw_traj.set_data(trajectory[:, 0] * px_per_mm, trajectory[:, 1] * px_per_mm)
                raw_x, raw_y = slam.mm_to_pixel(pose.x_mm, pose.y_mm)
                # Both images use raw-map pixel coordinates so their local views align.
                grid_x, grid_y = raw_x, raw_y
                raw_robot.set_data([raw_x], [raw_y])
                grid_robot.set_data([grid_x], [grid_y])
                # Pose outside the fixed map indicates SLAM drift / map-boundary escape.
                half_mm = cfg.map_size_meters * 500.0
                outside = abs(pose.x_mm - half_mm) > half_mm or abs(pose.y_mm - half_mm) > half_mm

                # Both axes follow the robot. The map itself remains in a larger fixed workspace.
                ax_raw.set_xlim(raw_x - view_half_px, raw_x + view_half_px)
                ax_raw.set_ylim(raw_y + view_half_px, raw_y - view_half_px)
                ax_grid.set_xlim(grid_x - view_half_px, grid_x + view_half_px)
                ax_grid.set_ylim(grid_y + view_half_px, grid_y - view_half_px)
                status.set_text(
                    f"Robot-centred SLAM | scans: {n} | pose: ({pose.x_mm / 1000:.2f}, {pose.y_mm / 1000:.2f}) m "
                    f"| heading: {pose.theta_deg:.1f}° | workspace: {cfg.map_size_meters:.0f} m × {cfg.map_size_meters:.0f} m"
                    + (" | WARNING: pose outside fixed map (SLAM drift/boundary)" if outside else "")
                )
                plt.pause(0.001)
    except KeyboardInterrupt:
        print("\n[slam] stopped by user")
    finally:
        source.stop()
        os.makedirs(out_dir, exist_ok=True)
        if recorder:
            recorder.save(record_path)
        if n:
            raw = slam.raw_map()
            grid = slam.occupancy_grid(raw)
            np.save(os.path.join(out_dir, "map_raw.npy"), raw)
            np.save(os.path.join(out_dir, "grid.npy"), grid)
            np.save(os.path.join(out_dir, "trajectory_mm.npy"), np.asarray(slam.trajectory, dtype=np.float32))
            print(f"[slam] saved map_raw.npy, grid.npy, trajectory_mm.npy to '{out_dir}' ({n} scans)")
            print("[slam] display uses full-resolution local occupancy; grid.npy is the coarse exported grid")
            print(f"[slam] raw value histogram: {np.histogram(raw, bins=[0, 50, 100, 120, 135, 150, 200, 256])[0].tolist()}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Robot-centred RPLIDAR A1M8 2D SLAM")
    parser.add_argument("--port", default="COM3", help="Serial port, e.g. COM3 on Windows or /dev/ttyUSB0 on Linux")
    parser.add_argument("--baud", type=int, default=115200)
    parser.add_argument("--replay", help="Replay a recorded LiDAR .npz instead of connecting to hardware")
    parser.add_argument("--speed", type=float, default=1.0, help="Replay speed factor")
    parser.add_argument("--record", help="Save incoming LiDAR scans to this .npz")
    parser.add_argument("--out", default="slam_out")
    parser.add_argument("--no-gui", action="store_true")
    parser.add_argument("--map-pixels", type=int, default=2000, help="SLAM map resolution in pixels (larger gives a wider fixed SLAM workspace)")
    parser.add_argument("--map-meters", type=float, default=100.0, help="Fixed SLAM workspace width/height in metres; increase for longer runs")
    parser.add_argument("--grid", type=int, default=200, help="Exported occupancy-grid width/height")
    parser.add_argument("--view-meters", type=float, default=6.0, help="Width/height of each robot-centred view in metres")
    parser.add_argument("--display-fps", type=float, default=8.0)
    parser.add_argument("--min-samples", type=int, default=200)
    parser.add_argument("--flip-angles", action="store_true", help="Use if the map appears mirrored")
    parser.add_argument("--occupied-below", type=int, default=100)
    parser.add_argument("--free-above", type=int, default=150)
    args = parser.parse_args()

    if args.map_pixels % args.grid:
        parser.error("--map-pixels must be divisible by --grid")
    if args.view_meters <= 0 or args.map_meters <= 0:
        parser.error("--view-meters and --map-meters must be positive")
    if args.view_meters > args.map_meters:
        print("[warning] view is larger than the full map workspace; the view will show map boundaries.")

    cfg = SlamConfig(
        port=args.port,
        baudrate=args.baud,
        map_size_pixels=args.map_pixels,
        map_size_meters=args.map_meters,
        grid_size=args.grid,
        min_samples=args.min_samples,
        flip_angles=args.flip_angles,
        occupied_below=args.occupied_below,
        free_above=args.free_above,
        display_fps=args.display_fps,
        view_meters=args.view_meters,
    )
    source = ReplayScanSource(args.replay, args.speed) if args.replay else RPLidarScanSource(cfg.port, cfg.baudrate)
    run(cfg, source, args.record, args.out, gui=not args.no_gui)


if __name__ == "__main__":
    main()
