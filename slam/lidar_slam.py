"""RPLIDAR A1M8 -> BreezySLAM -> robot-centred live views  +  CSI human-presence detection.

This is the robot-centred lidar_slam.py (SLAM part unchanged) plus the trained CSI human detector:

  * a CSI source (REAL recorded ESP32 packets from the 3DO dataset, or a live ESP32 on a serial port) feeds the detector
  * the GUI shows a banner (HUMAN PRESENT / no human / PAUSED), a P(person) timeline, and the true class when replaying
  * every ON/OFF event is logged together with the robot pose  ->  presence_events.csv, presence_trace.csv
  * optional (--presence-map): experimental map of where the robot was when a person was detected
  * optional (--gate-motion): pause detection while the robot drives (its own motion disturbs the CSI channel)

TEST WITHOUT ANY HARDWARE (simulated LiDAR from your S3DIS maps + real CSI packets from the 3DO recordings):
    python slam/lidar_slam_presence.py --replay datasets/lidar_scans/area1_scans.npz \
        --human-ckpt human_detector.pt --csi-replay data/3DO --csi-seconds 40

    --human-ckpt variance     use the training-free baseline instead of the neural model (needs no PyTorch)
    --csi-script d2/b1,d2/w1,d2/b2,d2/s1     choose the recordings that are played (default: a day-2 demo timeline)
    --csi-speed 2             play the CSI faster than real time (match it to --speed of the LiDAR replay)

LIVE (when the boards arrive):
    python slam/lidar_slam_presence.py --port COM3 --human-ckpt human_detector.pt --csi-serial COM5

Keep human_presence.py, human_detector.py, csi_datasets.py, csi_signal_extractor.py in models/ (found automatically) or
pass --models-dir.
"""
from __future__ import annotations

import argparse
import csv
import os
import queue
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np


# ======================================================================================
# SLAM part
# ======================================================================================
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
        except ImportError:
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
    """Replay a scan file created by --record or by generate_lidar_simulation.py."""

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
        np.savez_compressed(path, angles=np.concatenate(self.angles), dists=np.concatenate(self.dists),
                            offsets=offsets, timestamps=np.asarray(self.timestamps, dtype=np.float64))
        print(f"[rec] saved {len(self.timestamps)} scans -> {path}")


def to_occupancy(raw_map: np.ndarray, occupied_below: int, free_above: int) -> np.ndarray:
    """Convert BreezySLAM map values to ROS-style occupancy: -1 unknown, 0 free, 100 occupied."""
    occ = np.full(raw_map.shape, -1, dtype=np.int8)
    occ[raw_map >= free_above] = 0
    occ[raw_map <= occupied_below] = 100
    return occ


def downsample_occupancy(occ: np.ndarray, grid_size: int, occupied_ratio: float = 0.18, free_ratio: float = 0.55) -> np.ndarray:
    """Reduce resolution without letting one noisy occupied pixel black out a whole cell."""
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
    """White=free, black=occupied, grey=unknown, at full resolution."""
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
        self._slam = RMHC_SLAM(RPLidarA1(), cfg.map_size_pixels, cfg.map_size_meters, random_seed=cfg.random_seed)
        self._mapbytes = bytearray(cfg.map_size_pixels * cfg.map_size_pixels)
        self._prev: Optional[Tuple[List[int], List[float]]] = None
        centre_mm = cfg.map_size_meters * 500.0                      # BreezySLAM starts at the centre of its fixed map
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

    def raw_map(self, copy: bool = True) -> np.ndarray:
        """copy=False returns a view of BreezySLAM's buffer (valid until the next call): enough for drawing."""
        self._slam.getmap(self._mapbytes)
        p = self.cfg.map_size_pixels
        view = np.frombuffer(self._mapbytes, dtype=np.uint8).reshape(p, p)
        return view.copy() if copy else view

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
        return x_mm / self.cell_mm, y_mm / self.cell_mm


# ======================================================================================
# Human presence (CSI) integration
# ======================================================================================
@dataclass
class PresenceConfig:
    detector: str                                # path to human_detector.pt, or 'variance'
    csi_root: Optional[str] = None               # 3DO folder -> replay REAL recorded packets
    csi_script: Optional[List[str]] = None
    csi_seconds: Optional[float] = None
    csi_speed: float = 1.0
    csi_serial: Optional[str] = None             # live ESP32
    csi_baud: int = 921600
    hop: int = 25
    smooth: int = 3
    threshold: Optional[float] = None
    confirm_on: int = 2
    confirm_off: int = 3
    gate_speed_mps: float = 0.0                  # > 0: pause detection while the robot moves faster than this
    presence_map: bool = False
    presence_radius_m: float = 4.0
    models_dir: Optional[str] = None


def _add_models_to_path(models_dir: Optional[str]) -> None:
    here = Path(__file__).resolve().parent
    for d in ([Path(models_dir)] if models_dir else []) + [here, here.parent / "models", Path.cwd(), Path.cwd() / "models"]:
        if d.is_dir() and str(d) not in sys.path:
            sys.path.append(str(d))


class PresenceRuntime:
    """Owns the detector, the tracker, the CSI source and (optionally) the presence map."""

    def __init__(self, pcfg: PresenceConfig, slam_cfg: SlamConfig):
        _add_models_to_path(pcfg.models_dir)
        try:
            import models.human_presence as hp
        except ImportError as exc:
            raise RuntimeError(f"cannot import human_presence.py / csi_datasets.py ({exc}); put them next to human_detector.py "
                               f"in models/ or pass --models-dir") from exc
        self.pcfg = pcfg
        self.detector = hp.make_detector(pcfg.detector, hop=pcfg.hop, smooth=pcfg.smooth, threshold=pcfg.threshold)
        self.tracker = hp.PresenceTracker(self.detector, pcfg.confirm_on, pcfg.confirm_off)
        if pcfg.csi_serial:
            self.source = hp.SerialCsiSource(pcfg.csi_serial, pcfg.csi_baud)
        else:
            script = pcfg.csi_script or hp.default_script(pcfg.csi_root)
            print(f"[presence] CSI replay of REAL recordings: {', '.join(script)}")
            self.source = hp.CsiReplaySource(pcfg.csi_root, script, speed=pcfg.csi_speed, seconds=pcfg.csi_seconds)
        self.pmap = hp.PresenceMap(slam_cfg.map_size_meters, 0.5, pcfg.presence_radius_m) if pcfg.presence_map else None
        self._prev: Optional[Tuple[float, float, float]] = None
        self._moving_until = -1.0

    def start(self) -> None:
        self.source.start(lambda amp, truth, t: self.tracker.push(amp, truth, t))

    def stop(self) -> None:
        self.source.stop()

    def on_scan(self, pose: Pose, scan_t: float) -> None:
        """Pause detection while the robot drives (only if --gate-motion was given)."""
        if self.pcfg.gate_speed_mps <= 0:
            return
        if self._prev is not None and scan_t > self._prev[2]:
            speed = np.hypot(pose.x_mm - self._prev[0], pose.y_mm - self._prev[1]) / 1000.0 / (scan_t - self._prev[2])
            if speed > self.pcfg.gate_speed_mps:
                self._moving_until = scan_t + 1.5                     # stay paused 1.5 s after the last movement
        self._prev = (pose.x_mm, pose.y_mm, scan_t)
        self.tracker.set_paused(scan_t < self._moving_until)


TRUTH_NAMES = {0: "empty", 1: "walking", 2: "sitting", 3: "lying"}


def _write_csv(path: str, header: List[str], rows: list) -> None:
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


# ======================================================================================
# Live runner
# ======================================================================================
def run(cfg: SlamConfig, source, record_path: Optional[str], out_dir: str, gui: bool,
        presence: Optional[PresenceRuntime] = None, save_png: Optional[str] = None,
        max_scans: Optional[int] = None) -> None:
    slam = LidarSlam(cfg)
    recorder = ScanRecorder() if record_path else None
    p = cfg.map_size_pixels
    px_per_mm = p / (cfg.map_size_meters * 1000.0)
    view_half_px = cfg.view_meters * 500.0 * px_per_mm
    trace_rows: list = []
    event_rows: list = []

    plt = fig = None
    if gui:
        import matplotlib.pyplot as plt_module
        plt = plt_module
        plt.ion()
        fig = plt.figure(figsize=(13, 8.2 if presence else 6.2))
        gs = fig.add_gridspec(2 if presence else 1, 2, height_ratios=[4, 1.15] if presence else [1])
        ax_raw, ax_grid = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1])
        ax_prob = fig.add_subplot(gs[1, :]) if presence else None
        if hasattr(fig.canvas.manager, "set_window_title"):
            fig.canvas.manager.set_window_title("Robot-centred LiDAR SLAM + human presence")
        raw_im = ax_raw.imshow(np.full((2, 2), 127, np.uint8), cmap="gray", vmin=0, vmax=255, origin="upper", interpolation="nearest")
        (raw_traj,) = ax_raw.plot([], [], "r-", linewidth=1.2, label="trajectory")
        (raw_robot,) = ax_raw.plot([], [], "o", color="tab:blue", markersize=7, label="robot")
        ax_raw.set_title("Raw SLAM map: robot-centred view")
        ax_raw.set_xlabel("Map x (pixels)")
        ax_raw.set_ylabel("Map y (pixels)")
        ax_raw.legend(loc="upper right")
        grid_im = ax_grid.imshow(np.full((2, 2), 127, np.uint8), cmap="gray", vmin=0, vmax=255, origin="upper", interpolation="nearest")
        (grid_robot,) = ax_grid.plot([], [], "o", color="tab:blue", markersize=7, label="robot")
        ax_grid.set_title("Occupancy: robot-centred, full-resolution view")
        ax_grid.set_xlabel("Map x (pixels)")
        ax_grid.set_ylabel("Map y (pixels)")
        ax_grid.legend(loc="upper right")
        status = fig.suptitle("Waiting for scans...")
        pm_im = banner = line_p = fill_on = fill_truth = None
        if presence:
            banner = ax_raw.text(0.02, 0.97, "", transform=ax_raw.transAxes, va="top", fontsize=12, fontweight="bold",
                                 color="white", bbox=dict(facecolor="gray", alpha=0.9, pad=4))
            if presence.pmap is not None:
                n_pm = presence.pmap.n
                pm_im = ax_raw.imshow(np.zeros((n_pm, n_pm, 4), np.float32), extent=(0, p, p, 0), origin="upper", zorder=3,
                                      interpolation="nearest")
            (line_p,) = ax_prob.plot([], [], lw=1.3, color="tab:blue", label="P(person)")
            ax_prob.axhline(presence.detector.threshold, ls="--", color="gray", lw=0.8, label="threshold")
            ax_prob.set_xlim(-60, 0)
            ax_prob.set_ylim(-0.05, 1.05)
            ax_prob.set_xlabel("seconds ago")
            ax_prob.set_ylabel("P(person)")
            ax_prob.set_title("CSI human detector (red band = ON, hatched = truth, when replaying)", fontsize=9)
            ax_prob.legend(loc="upper left", fontsize=7)
        fig.tight_layout()

    source.start()
    if presence:
        presence.start()
    n, t_draw, last_windows = 0, 0.0, 0
    try:
        while True:
            if gui and fig is not None and not plt.fignum_exists(fig.number):
                break
            if max_scans and n >= max_scans:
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

            st = None
            if presence:
                presence.on_scan(pose, scan.t)
                st = presence.tracker.snapshot()
                x_m, y_m = pose.x_mm / 1000.0, pose.y_mm / 1000.0
                for ev in presence.tracker.pop_events():
                    event_rows.append([f"{ev.t:.3f}", ev.kind, f"{ev.prob:.3f}", f"{x_m:.3f}", f"{y_m:.3f}",
                                       f"{pose.theta_deg:.1f}", "" if ev.truth is None else TRUTH_NAMES.get(ev.truth, ev.truth)])
                    print(f"[presence] {ev.kind:3s} p={ev.prob:.2f} robot=({x_m:.1f}, {y_m:.1f}) m"
                          + ("" if ev.truth is None else f" truth={TRUTH_NAMES.get(ev.truth, ev.truth)}"))
                if st.windows != last_windows:
                    last_windows = st.windows
                    trace_rows.append([f"{st.t:.3f}", f"{st.prob:.4f}", int(st.present), int(st.paused),
                                       "" if st.truth is None else st.truth, f"{x_m:.3f}", f"{y_m:.3f}", f"{pose.theta_deg:.1f}"])
                    if presence.pmap is not None and not st.paused and np.isfinite(st.prob):
                        presence.pmap.update(x_m, y_m, st.prob if st.present else 0.0)

            if not gui and n % 10 == 0:
                msg = f"[slam] scan {n}: x={pose.x_mm / 1000:.2f} m, y={pose.y_mm / 1000:.2f} m, theta={pose.theta_deg:.1f} deg"
                if st is not None:
                    msg += f" | human {'PRESENT' if st.present else 'no'} (p={st.prob:.2f})"
                print(msg)

            now = time.time()
            if gui and now - t_draw >= 1.0 / max(cfg.display_fps, 0.1):
                t_draw = now
                raw = slam.raw_map(copy=False)
                raw_x, raw_y = slam.mm_to_pixel(pose.x_mm, pose.y_mm)
                # draw only the window around the robot (the full 2000x2000 map would be slow to render)
                r0, r1 = max(int(raw_y - view_half_px), 0), min(int(raw_y + view_half_px) + 1, p)
                c0, c1 = max(int(raw_x - view_half_px), 0), min(int(raw_x + view_half_px) + 1, p)
                if r1 > r0 and c1 > c0:
                    crop = raw[r0:r1, c0:c1]
                    ext = (c0 - 0.5, c1 - 0.5, r1 - 0.5, r0 - 0.5)
                    raw_im.set_data(crop)
                    raw_im.set_extent(ext)
                    grid_im.set_data(occupancy_display(crop, cfg.occupied_below, cfg.free_above))
                    grid_im.set_extent(ext)
                trajectory = np.asarray(slam.trajectory, dtype=float)
                if trajectory.size:
                    raw_traj.set_data(trajectory[:, 0] * px_per_mm, trajectory[:, 1] * px_per_mm)
                raw_robot.set_data([raw_x], [raw_y])
                grid_robot.set_data([raw_x], [raw_y])
                half_mm = cfg.map_size_meters * 500.0
                outside = abs(pose.x_mm - half_mm) > half_mm or abs(pose.y_mm - half_mm) > half_mm
                for ax in (ax_raw, ax_grid):
                    ax.set_xlim(raw_x - view_half_px, raw_x + view_half_px)
                    ax.set_ylim(raw_y + view_half_px, raw_y - view_half_px)

                head = (f"Robot-centred SLAM | scans: {n} | pose: ({pose.x_mm / 1000:.2f}, {pose.y_mm / 1000:.2f}) m "
                        f"| heading: {pose.theta_deg:.1f} deg")
                if outside:
                    head += " | WARNING: pose outside fixed map (SLAM drift/boundary)"
                status.set_text(head)

                if presence and st is not None:
                    color = {"on": "tab:red", "off": "tab:green", "pause": "gray"}
                    if st.paused:
                        txt, c = "PAUSED (robot moving)", color["pause"]
                    elif np.isnan(st.prob):
                        txt, c = "CSI: collecting first window...", color["pause"]
                    elif st.present:
                        txt, c = f"HUMAN PRESENT  p={st.prob:.2f}", color["on"]
                    else:
                        txt, c = f"no human  p={st.prob:.2f}", color["off"]
                    if st.truth is not None:
                        txt += f"\ntruth: {TRUTH_NAMES.get(st.truth, st.truth)}"
                    cur = getattr(presence.source, "current", "")
                    if cur:
                        txt += f"   [{cur}]"
                    banner.set_text(txt)
                    banner.get_bbox_patch().set_facecolor(c)
                    raw_robot.set_color(color["on"] if st.present and not st.paused else "tab:blue")
                    t_arr, p_arr, on_arr, truth_arr = presence.tracker.trace_arrays()
                    if len(t_arr):
                        x = t_arr - time.time()
                        line_p.set_data(x, p_arr)
                        for art in (fill_on, fill_truth):
                            if art is not None:
                                art.remove()
                        fill_on = ax_prob.fill_between(x, 0, 1, where=on_arr, color="tab:red", alpha=0.18, step="post")
                        fill_truth = ax_prob.fill_between(x, 0, 1, where=truth_arr > 0, facecolor="none", edgecolor="black",
                                                          hatch="//", alpha=0.35, step="post", linewidth=0)
                    if pm_im is not None:
                        lik = presence.pmap.likelihood()
                        rgba = np.zeros(lik.shape + (4,), np.float32)
                        rgba[..., 0] = 1.0
                        rgba[..., 3] = np.where(np.isnan(lik), 0.0, 0.55 * np.clip(lik, 0, 1))
                        pm_im.set_data(rgba)
                plt.pause(0.001)
    except KeyboardInterrupt:
        print("\n[slam] stopped by user")
    finally:
        source.stop()
        if presence:
            presence.stop()
        os.makedirs(out_dir, exist_ok=True)
        if recorder:
            recorder.save(record_path)
        if gui and fig is not None and save_png:
            fig.savefig(save_png, dpi=110)
            print(f"[slam] final frame -> {save_png}")
        if presence:
            _write_csv(os.path.join(out_dir, "presence_events.csv"),
                       ["t", "event", "prob", "robot_x_m", "robot_y_m", "heading_deg", "truth"], event_rows)
            _write_csv(os.path.join(out_dir, "presence_trace.csv"),
                       ["t", "prob", "present", "paused", "truth", "robot_x_m", "robot_y_m", "heading_deg"], trace_rows)
            if presence.pmap is not None:
                np.save(os.path.join(out_dir, "presence_likelihood.npy"), presence.pmap.likelihood())
            print(f"[presence] {len(event_rows)} events, {len(trace_rows)} decisions -> presence_events.csv, presence_trace.csv")
        if n:
            raw = slam.raw_map()
            grid = slam.occupancy_grid(raw)
            np.save(os.path.join(out_dir, "map_raw.npy"), raw)
            np.save(os.path.join(out_dir, "grid.npy"), grid)
            np.save(os.path.join(out_dir, "trajectory_mm.npy"), np.asarray(slam.trajectory, dtype=np.float32))
            print(f"[slam] saved map_raw.npy, grid.npy, trajectory_mm.npy to '{out_dir}' ({n} scans)")
            print(f"[slam] raw value histogram: {np.histogram(raw, bins=[0, 50, 100, 120, 135, 150, 200, 256])[0].tolist()}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Robot-centred RPLIDAR A1M8 2D SLAM + CSI human presence")
    parser.add_argument("--port", default="COM3", help="Serial port, e.g. COM3 on Windows or /dev/ttyUSB0 on Linux")
    parser.add_argument("--baud", type=int, default=115200)
    parser.add_argument("--replay", help="Replay a recorded/simulated LiDAR .npz instead of connecting to hardware")
    parser.add_argument("--speed", type=float, default=1.0, help="LiDAR replay speed factor")
    parser.add_argument("--record", help="Save incoming LiDAR scans to this .npz")
    parser.add_argument("--out", default="slam_out")
    parser.add_argument("--no-gui", action="store_true")
    parser.add_argument("--save-final-png", help="save the last GUI frame to this PNG when the run ends")
    parser.add_argument("--max-scans", type=int, help="stop after this many scans")
    parser.add_argument("--map-pixels", type=int, default=2000)
    parser.add_argument("--map-meters", type=float, default=100.0)
    parser.add_argument("--grid", type=int, default=200)
    parser.add_argument("--view-meters", type=float, default=6.0, help="Width/height of each robot-centred view in metres")
    parser.add_argument("--display-fps", type=float, default=8.0)
    parser.add_argument("--min-samples", type=int, default=200)
    parser.add_argument("--flip-angles", action="store_true", help="Use if the map appears mirrored")
    parser.add_argument("--occupied-below", type=int, default=100)
    parser.add_argument("--free-above", type=int, default=150)

    g = parser.add_argument_group("human presence (CSI)")
    g.add_argument("--human-ckpt", help="trained human_detector.pt, or 'variance' for the training-free baseline")
    g.add_argument("--csi-replay", metavar="3DO_ROOT", help="folder with d1,d2,d3: replay REAL recorded ESP32 packets")
    g.add_argument("--csi-script", help="recordings to play, e.g. d2/b1,d2/w1,d2/b2,d2/s1 (default: a day-2 demo timeline)")
    g.add_argument("--csi-seconds", type=float, help="seconds taken from each replayed recording")
    g.add_argument("--csi-speed", type=float, default=1.0)
    g.add_argument("--csi-serial", metavar="PORT", help="live ESP32 serial port (needs pyserial)")
    g.add_argument("--csi-baud", type=int, default=921600)
    g.add_argument("--presence-hop", type=int, default=25, help="packets between decisions")
    g.add_argument("--presence-smooth", type=int, default=3)
    g.add_argument("--presence-threshold", type=float, help="override the checkpoint threshold")
    g.add_argument("--confirm-on", type=int, default=2)
    g.add_argument("--confirm-off", type=int, default=3)
    g.add_argument("--gate-motion", type=float, default=0.0, metavar="M_PER_S",
                   help="pause detection while the robot moves faster than this (e.g. 0.05); 0 = off")
    g.add_argument("--presence-map", action="store_true", help="experimental: evidence map of where a person was detected")
    g.add_argument("--presence-radius", type=float, default=4.0)
    g.add_argument("--models-dir", help="folder with human_presence.py, human_detector.py, csi_datasets.py")
    args = parser.parse_args()

    if args.map_pixels % args.grid:
        parser.error("--map-pixels must be divisible by --grid")
    if args.view_meters <= 0 or args.map_meters <= 0:
        parser.error("--view-meters and --map-meters must be positive")
    if args.human_ckpt and not (args.csi_replay or args.csi_serial):
        parser.error("--human-ckpt needs a CSI source: --csi-replay <3DO folder> or --csi-serial <port>")

    cfg = SlamConfig(port=args.port, baudrate=args.baud, map_size_pixels=args.map_pixels, map_size_meters=args.map_meters,
                     grid_size=args.grid, min_samples=args.min_samples, flip_angles=args.flip_angles,
                     occupied_below=args.occupied_below, free_above=args.free_above, display_fps=args.display_fps,
                     view_meters=args.view_meters)
    presence = None
    if args.human_ckpt:
        presence = PresenceRuntime(PresenceConfig(
            detector=args.human_ckpt, csi_root=args.csi_replay,
            csi_script=args.csi_script.split(",") if args.csi_script else None, csi_seconds=args.csi_seconds,
            csi_speed=args.csi_speed, csi_serial=args.csi_serial, csi_baud=args.csi_baud, hop=args.presence_hop,
            smooth=args.presence_smooth, threshold=args.presence_threshold, confirm_on=args.confirm_on,
            confirm_off=args.confirm_off, gate_speed_mps=args.gate_motion, presence_map=args.presence_map,
            presence_radius_m=args.presence_radius, models_dir=args.models_dir), cfg)
    source = ReplayScanSource(args.replay, args.speed) if args.replay else RPLidarScanSource(cfg.port, cfg.baudrate)
    run(cfg, source, args.record, args.out, gui=not args.no_gui, presence=presence, save_png=args.save_final_png,
        max_scans=args.max_scans)


if __name__ == "__main__":
    main()