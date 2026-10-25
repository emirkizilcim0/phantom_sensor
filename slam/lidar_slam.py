"""RPLIDAR A1M8 -> BreezySLAM -> robot-centred live views
   + CSI human presence  + CSI multi-target localization (x, y) on the SLAM map.

Pipeline (each part runs in parallel, sharing the same CSI stream):

  1. Presence detector (human_detector.pt / VarianceDetector)   -> P(person) per hop
  2. PresenceTracker   (hysteresis)                             -> PRESENT / absent
  3. MultiTargetLocalizer (multitarget.pt)                      -> heatmap -> (x_rel, y_rel) per human
  4. SpatialSORTTracker (inside the localizer)                  -> stable track IDs, world (x, y) in metres

Requires:
    human_detector.pt       (trained by train_human_detection.py)
    multitarget.pt          (trained by train_multitarget.py)
    models/train_multitarget.py, models/human_detector.py, models/human_presence.py,
    models/csi_datasets.py, models/csi_signal_extractor.py

TEST WITHOUT HARDWARE (presence only):
    python slam/lidar_slam.py --replay datasets/lidar_scans/area1_scans.npz \
        --human-ckpt human_detector.pt --csi-replay data/3DO --csi-seconds 40

TEST WITHOUT HARDWARE (presence + (x, y) localization):
    python slam/lidar_slam.py --replay datasets/lidar_scans/area1_scans.npz \
        --human-ckpt human_detector.pt --csi-replay data/3DO --csi-seconds 40 \
        --multitarget-ckpt multitarget.pt --tx-pos 55.0,50.0

LIVE:
    python slam/lidar_slam.py --port /dev/ttyUSB0 --csi-serial /dev/ttyUSB1 \
        --human-ckpt human_detector.pt --multitarget-ckpt multitarget.pt \
        --tx-pos 55.0,50.0 --calib-seconds 5 --gate-motion 0.05
"""
from __future__ import annotations

import argparse
import csv
import os
import queue
import sys
import threading
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np


# ======================================================================================
# SLAM part (unchanged except grid default)
# ======================================================================================
@dataclass
class SlamConfig:
    port: str = "COM3"
    baudrate: int = 115200
    map_size_pixels: int = 2000
    map_size_meters: float = 100.0
    grid_size: int = 500           # 0.2 m/cell — matches multitarget.pt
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
                    if first:
                        first = False
                        continue
                    failures = 0
                    arr = np.asarray([(a, d) for _, a, d in raw], dtype=np.float32)
                    if arr.size:
                        self._put_latest(Scan(arr[:, 0], arr[:, 1], time.time()))
            except Exception as exc:
                failures += 1
                print(f"[lidar] {type(exc).__name__}: {exc} ({failures}/{self.max_failures})")
                if failures >= self.max_failures:
                    self.error = exc
                    self.exhausted = True
                    return
            finally:
                if lidar is not None:
                    for fn in (getattr(lidar, "stop", None), getattr(lidar, "stop_motor", None),
                               getattr(lidar, "disconnect", None)):
                        if fn is not None:
                            try: fn()
                            except Exception: pass
            if not self._stop.is_set():
                time.sleep(1.0)


class ReplayScanSource:
    def __init__(self, path: str, speed: float = 1.0):
        with np.load(path) as data:
            req = {"angles", "dists", "offsets", "timestamps"}
            miss = req.difference(data.files)
            if miss:
                raise ValueError(f"Replay file missing keys: {sorted(miss)}")
            self._a, self._r = data["angles"], data["dists"]
            self._off, self._ts = data["offsets"], data["timestamps"]
        self._i = 0
        self._speed = max(float(speed), 1e-3)
        self.exhausted = False

    def start(self) -> None: pass
    def stop(self) -> None: pass

    def get(self, timeout: float = 1.0) -> Optional[Scan]:
        if self._i >= len(self._ts):
            self.exhausted = True
            return None
        if self._i > 0:
            delay = max(float(self._ts[self._i] - self._ts[self._i - 1]), 0.0) / self._speed
            time.sleep(min(delay, 1.0))
        lo, hi = int(self._off[self._i]), int(self._off[self._i + 1])
        scan = Scan(self._a[lo:hi].astype(np.float32), self._r[lo:hi].astype(np.float32),
                    float(self._ts[self._i]))
        self._i += 1
        return scan


class ScanRecorder:
    def __init__(self) -> None:
        self.angles, self.dists, self.timestamps = [], [], []

    def add(self, scan: Scan) -> None:
        self.angles.append(scan.angles_deg.copy())
        self.dists.append(scan.dists_mm.copy())
        self.timestamps.append(scan.t)

    def save(self, path: str) -> None:
        if not self.timestamps:
            return
        off = np.cumsum([0] + [len(a) for a in self.angles])
        np.savez_compressed(path, angles=np.concatenate(self.angles),
                            dists=np.concatenate(self.dists),
                            offsets=off,
                            timestamps=np.asarray(self.timestamps, dtype=np.float64))
        print(f"[rec] saved {len(self.timestamps)} scans -> {path}")


def to_occupancy(raw_map: np.ndarray, occupied_below: int, free_above: int) -> np.ndarray:
    occ = np.full(raw_map.shape, -1, dtype=np.int8)
    occ[raw_map >= free_above] = 0
    occ[raw_map <= occupied_below] = 100
    return occ


def downsample_occupancy(occ: np.ndarray, grid_size: int,
                         occupied_ratio: float = 0.18,
                         free_ratio: float = 0.55) -> np.ndarray:
    p = occ.shape[0]
    if p % grid_size:
        raise ValueError(f"map size {p} not divisible by grid {grid_size}")
    block = p // grid_size
    blocks = (occ.reshape(grid_size, block, grid_size, block)
                 .transpose(0, 2, 1, 3)
                 .reshape(grid_size, grid_size, -1))
    cnt = blocks.shape[-1]
    occ_frac = np.count_nonzero(blocks == 100, axis=-1) / cnt
    free_frac = np.count_nonzero(blocks == 0, axis=-1) / cnt
    out = np.full((grid_size, grid_size), -1, dtype=np.int8)
    out[free_frac >= free_ratio] = 0
    out[occ_frac >= occupied_ratio] = 100
    return out


def occupancy_display(raw_map: np.ndarray, occupied_below: int, free_above: int) -> np.ndarray:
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
            raise RuntimeError("BreezySLAM is not installed.") from exc
        if cfg.map_size_pixels % cfg.grid_size:
            raise ValueError("map_size_pixels must be divisible by grid_size")
        self.cfg = cfg
        self._slam = RMHC_SLAM(RPLidarA1(), cfg.map_size_pixels, cfg.map_size_meters,
                                random_seed=cfg.random_seed)
        self._mapbytes = bytearray(cfg.map_size_pixels ** 2)
        self._prev: Optional[Tuple[List[int], List[float]]] = None
        centre = cfg.map_size_meters * 500.0
        self.pose = Pose(centre, centre, 0.0)
        self.trajectory: List[Tuple[float, float]] = []

    def update(self, scan: Scan) -> Optional[Pose]:
        a, d = scan.angles_deg, scan.dists_mm
        ok = np.isfinite(a) & np.isfinite(d) & (d > 0)
        a, d = a[ok], d[ok]
        if self.cfg.flip_angles:
            a = (360.0 - a) % 360.0
        o = np.argsort(a)
        a, d = a[o], d[o]
        if len(d) >= self.cfg.min_samples:
            self._prev = (d.astype(int).tolist(), a.astype(float).tolist())
        elif self._prev is None:
            return None
        dists, angs = self._prev
        self._slam.update(dists, scan_angles_degrees=angs)
        x, y, th = self._slam.getpos()
        self.pose = Pose(float(x), float(y), float(th))
        self.trajectory.append((self.pose.x_mm, self.pose.y_mm))
        return self.pose

    def raw_map(self, copy: bool = True) -> np.ndarray:
        self._slam.getmap(self._mapbytes)
        p = self.cfg.map_size_pixels
        view = np.frombuffer(self._mapbytes, dtype=np.uint8).reshape(p, p)
        return view.copy() if copy else view

    def occupancy_grid(self, raw: Optional[np.ndarray] = None) -> np.ndarray:
        if raw is None:
            raw = self.raw_map()
        return downsample_occupancy(to_occupancy(raw, self.cfg.occupied_below,
                                                 self.cfg.free_above),
                                    self.cfg.grid_size)

    @property
    def cell_mm(self) -> float:
        return self.cfg.map_size_meters * 1000.0 / self.cfg.grid_size

    def mm_to_pixel(self, x_mm: float, y_mm: float) -> Tuple[float, float]:
        f = self.cfg.map_size_pixels / (self.cfg.map_size_meters * 1000.0)
        return x_mm * f, y_mm * f


# ======================================================================================
# Human presence (CSI) — unchanged
# ======================================================================================
@dataclass
class PresenceConfig:
    detector: str
    csi_root: Optional[str] = None
    csi_script: Optional[List[str]] = None
    csi_seconds: Optional[float] = None
    csi_speed: float = 1.0
    csi_serial: Optional[str] = None
    csi_baud: int = 921600
    hop: int = 25
    smooth: int = 3
    threshold: Optional[float] = None
    confirm_on: int = 2
    confirm_off: int = 3
    gate_speed_mps: float = 0.0
    presence_map: bool = False
    presence_radius_m: float = 4.0
    models_dir: Optional[str] = None


def _add_models_to_path(models_dir: Optional[str]) -> None:
    here = Path(__file__).resolve().parent
    for d in ([Path(models_dir)] if models_dir else []) + \
             [here, here.parent / "models", Path.cwd(), Path.cwd() / "models"]:
        if d.is_dir() and str(d) not in sys.path:
            sys.path.append(str(d))


# ======================================================================================
# NEW: Multi-target localization runtime
# ======================================================================================
class MultiTargetRuntime:
    """Wraps MultiTargetLocalizer + CSI buffering + calibration.

    - buffers 2-channel CSI packets during calibration window (assumes empty room)
    - after calibration, forwards each packet to the localizer
    - called once per LiDAR scan, but infers at ~2 Hz to keep CPU low
    - handles the model's grid conversion (SLAM grid must be 0.2 m/cell)
    """

    def __init__(self, ckpt, slam_cfg, tx_xy=None, calib_seconds=5.0,
                 det_thr=0.4, gate_speed=0.05, models_dir=None, virtual_room=None):
        _add_models_to_path(models_dir)
        try:
            from models.train_localization import MultiTargetLocalizer
        except ImportError as exc:
            raise RuntimeError(
                f"Cannot import MultiTargetLocalizer from train_multitarget.py: {exc}\n"
                f"Put train_multitarget.py in models/ (or pass --models-dir) and ensure PyTorch is installed."
            ) from exc
        
        self.virtual_room = virtual_room
        if self.virtual_room:
            print(f"[multitarget] VIRTUAL ROOM: Rx at ({virtual_room[0]}, {virtual_room[1]}), "
                  f"Tx at ({virtual_room[2]}, {virtual_room[3]})")


        self.loc = MultiTargetLocalizer(ckpt, det_thr=det_thr, gate_speed=gate_speed)
        self.tx_xy_world = np.asarray(tx_xy, dtype=np.float32) if tx_xy is not None else None
        self.slam_cfg = slam_cfg
        self.calib_seconds = float(calib_seconds)
        self.calib_packets: List[np.ndarray] = []
        self.calibrated = False
        self.tracks: List[dict] = []
        self.last_infer_t = -1.0
        self.lock = threading.Lock()
        self._truth_seen = 0
        self._truth_positive = 0
        print(f"[multitarget] loaded {ckpt}  (calib {calib_seconds}s, "
              f"tx_xy_world={self.tx_xy_world})")

    def on_scan(self, slam, pose, t, presence_on):
        with self.lock:
            if not self.calibrated:
                return []
            
            # --- CRITICAL CHANGE: Decouple from robot pose ---
            if self.virtual_room:
                rx_x, rx_y, tx_x, tx_y = self.virtual_room
                robot_xy = (rx_x, rx_y)
                tx_xy = (tx_x, tx_y)
            else:
                robot_xy = (pose.x_mm / 1000.0, pose.y_mm / 1000.0)
                tx_xy = (robot_xy[0] + 5.0, robot_xy[1])
            
            self.loc.update_pose(robot_xy[0], robot_xy[1], t)
            
            if t - self.last_infer_t < 0.5:
                return self.tracks

            cell_mm = self.slam_cfg.map_size_meters * 1000.0 / self.slam_cfg.grid_size
            # The grid crop is centered on the Virtual Rx, not the robot
            robot_rc = (int(robot_xy[1] * 1000.0 / cell_mm), 
                        int(robot_xy[0] * 1000.0 / cell_mm))

            grid = slam.occupancy_grid()
            
            # --- OPTIONAL: Zero out the map if the model was trained without one ---
            # If you trained on 3DO with an empty map, you must zero this out.
            # grid = np.zeros_like(grid) 
            
            self.tracks = self.loc.localize(
                grid=grid, robot_xy=robot_xy, tx_xy=tx_xy,
                robot_rc=robot_rc, presence_on=presence_on,
            )
            self.last_infer_t = t
            return self.tracks

    def on_csi(self, amp52: np.ndarray, truth: int, t: float) -> None:
        """Called from the CSI source thread, once per packet."""
        with self.lock:
            amp_2rx = np.stack([amp52, amp52], axis=0)          # [2, 52]
            if not self.calibrated:
                self.calib_packets.append(amp_2rx)
                if truth is not None and truth >= 0:
                    self._truth_seen += 1
                    if truth > 0:
                        self._truth_positive += 1
                need = int(self.calib_seconds * 100)            # assume 100 Hz
                if len(self.calib_packets) >= need:
                    self.loc.calibrate(np.stack(self.calib_packets, axis=0))
                    self.calibrated = True
                    frac = self._truth_positive / max(self._truth_seen, 1)
                    print(f"[multitarget] calibrated with {len(self.calib_packets)} packets "
                          f"(truth: {frac*100:.0f}% non-empty)")
                    if frac > 0.30:
                        print("[multitarget] WARNING: calibration data is not empty — "
                              "start with an empty segment or use --csi-script with a 'b' first.")
            else:
                self.loc.push_csi(amp_2rx)

    def on_scan(self, slam: LidarSlam, pose: Pose, t: float,
                presence_on: bool) -> List[dict]:
        """Called from the main loop, once per scan. Returns the current tracks."""
        with self.lock:
            if not self.calibrated:
                return []
            self.loc.update_pose(pose.x_mm / 1000.0, pose.y_mm / 1000.0, t)
            if t - self.last_infer_t < 0.5:
                return self.tracks

            robot_xy = (pose.x_mm / 1000.0, pose.y_mm / 1000.0)
            if self.tx_xy_world is not None:
                tx_xy = tuple(float(v) for v in self.tx_xy_world)
            else:
                # No surveyed Tx: assume 5 m east of the current robot (constant tx_rel)
                tx_xy = (robot_xy[0] + 5.0, robot_xy[1])

            cell_mm = self.slam_cfg.map_size_meters * 1000.0 / self.slam_cfg.grid_size
            if abs(cell_mm - 200.0) > 1.0:
                # This would silently mis-scale the coordinates — refuse to guess.
                print(f"[multitarget] ERROR: SLAM cell is {cell_mm:.1f} mm, model expects 200 mm. "
                      f"Set --grid 500.")
                return self.tracks
            robot_rc = (int(pose.y_mm / cell_mm), int(pose.x_mm / cell_mm))

            grid = slam.occupancy_grid()
            self.tracks = self.loc.localize(
                grid=grid, robot_xy=robot_xy, tx_xy=tx_xy,
                robot_rc=robot_rc, presence_on=presence_on,
            )
            self.last_infer_t = t
            return self.tracks


# ======================================================================================
# Presence runtime (adds a multitarget hook)
# ======================================================================================
class PresenceRuntime:
    def __init__(self, pcfg: PresenceConfig, slam_cfg: SlamConfig,
                 multitarget: Optional[MultiTargetRuntime] = None):
        _add_models_to_path(pcfg.models_dir)
        try:
            import models.human_presence as hp
        except ImportError:
            import human_presence as hp   # type: ignore
        self.pcfg = pcfg
        self.detector = hp.make_detector(pcfg.detector, hop=pcfg.hop, smooth=pcfg.smooth,
                                          threshold=pcfg.threshold)
        self.tracker = hp.PresenceTracker(self.detector, pcfg.confirm_on, pcfg.confirm_off)
        if pcfg.csi_serial:
            self.source = hp.SerialCsiSource(pcfg.csi_serial, pcfg.csi_baud)
        else:
            script = pcfg.csi_script or hp.default_script(pcfg.csi_root)
            print(f"[presence] CSI replay: {', '.join(script)}")
            self.source = hp.CsiReplaySource(pcfg.csi_root, script,
                                              speed=pcfg.csi_speed, seconds=pcfg.csi_seconds)
        self.pmap = (hp.PresenceMap(slam_cfg.map_size_meters, 0.5, pcfg.presence_radius_m)
                     if pcfg.presence_map else None)
        self._prev: Optional[Tuple[float, float, float]] = None
        self._moving_until = -1.0
        self.multitarget = multitarget

    def start(self) -> None:
        def _on_csi(amp: np.ndarray, truth: int, t: float) -> None:
            self.tracker.push(amp, truth, t)
            if self.multitarget is not None:
                self.multitarget.on_csi(amp, truth, t)
        self.source.start(_on_csi)

    def stop(self) -> None:
        self.source.stop()

    def on_scan(self, pose: Pose, scan_t: float) -> None:
        if self.pcfg.gate_speed_mps <= 0:
            return
        if self._prev is not None and scan_t > self._prev[2]:
            v = np.hypot(pose.x_mm - self._prev[0],
                          pose.y_mm - self._prev[1]) / 1000.0 / (scan_t - self._prev[2])
            if v > self.pcfg.gate_speed_mps:
                self._moving_until = scan_t + 1.5
        self._prev = (pose.x_mm, pose.y_mm, scan_t)
        self.tracker.set_paused(scan_t < self._moving_until)


TRUTH_NAMES = {0: "empty", 1: "walking", 2: "sitting", 3: "lying"}


def _write_csv(path: str, header: List[str], rows: list) -> None:
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


# ======================================================================================
# Live runner (with track drawing + logging)
# ======================================================================================
def run(cfg: SlamConfig, source, record_path: Optional[str], out_dir: str, gui: bool,
        presence: Optional[PresenceRuntime] = None, save_png: Optional[str] = None,
        max_scans: Optional[int] = None) -> None:
    slam = LidarSlam(cfg)
    recorder = ScanRecorder() if record_path else None
    p = cfg.map_size_pixels
    px_per_mm = p / (cfg.map_size_meters * 1000.0)
    view_half = cfg.view_meters * 500.0 * px_per_mm

    trace_rows: list = []
    event_rows: list = []
    human_rows: list = []                              # NEW: (x, y) log

    plt = fig = None
    track_artists: dict = {}                            # track_id -> [marker, label]
    if gui:
        import matplotlib.pyplot as plt_module
        plt = plt_module
        plt.ion()
        fig = plt.figure(figsize=(13, 8.2 if presence else 6.2))
        gs = fig.add_gridspec(2 if presence else 1, 2,
                              height_ratios=[4, 1.15] if presence else [1])
        ax_raw, ax_grid = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1])
        ax_prob = fig.add_subplot(gs[1, :]) if presence else None
        if hasattr(fig.canvas.manager, "set_window_title"):
            fig.canvas.manager.set_window_title(
                "Robot SLAM + CSI presence + human localization")
        raw_im = ax_raw.imshow(np.full((2, 2), 127, np.uint8), cmap="gray",
                                vmin=0, vmax=255, origin="upper", interpolation="nearest")
        (raw_traj,) = ax_raw.plot([], [], "r-", lw=1.2, label="trajectory")
        (raw_robot,) = ax_raw.plot([], [], "o", color="tab:blue", ms=7, label="robot")
        ax_raw.set_title("Raw SLAM map (robot-centred)")
        ax_raw.set_xlabel("x (pixels)"); ax_raw.set_ylabel("y (pixels)")
        ax_raw.legend(loc="upper right")

        grid_im = ax_grid.imshow(np.full((2, 2), 127, np.uint8), cmap="gray",
                                  vmin=0, vmax=255, origin="upper", interpolation="nearest")
        (grid_robot,) = ax_grid.plot([], [], "o", color="tab:blue", ms=7, label="robot")
        ax_grid.set_title("Occupancy (robot-centred)")
        ax_grid.set_xlabel("x (pixels)"); ax_grid.set_ylabel("y (pixels)")
        ax_grid.legend(loc="upper right")

        status = fig.suptitle("Waiting for scans...")
        pm_im = banner = line_p = fill_on = fill_truth = None
        if presence:
            banner = ax_raw.text(0.02, 0.97, "", transform=ax_raw.transAxes, va="top",
                                  fontsize=11, fontweight="bold", color="white",
                                  bbox=dict(facecolor="gray", alpha=0.9, pad=4))
            if presence.pmap is not None:
                n_pm = presence.pmap.n
                pm_im = ax_raw.imshow(np.zeros((n_pm, n_pm, 4), np.float32),
                                       extent=(0, p, p, 0), origin="upper", zorder=3,
                                       interpolation="nearest")
            (line_p,) = ax_prob.plot([], [], lw=1.3, color="tab:blue", label="P(person)")
            ax_prob.axhline(presence.detector.threshold, ls="--", color="gray", lw=0.8,
                             label="threshold")
            ax_prob.set_xlim(-60, 0); ax_prob.set_ylim(-0.05, 1.05)
            ax_prob.set_xlabel("seconds ago"); ax_prob.set_ylabel("P(person)")
            ax_prob.set_title("CSI human detector (red band = ON, hatched = truth)", fontsize=9)
            ax_prob.legend(loc="upper left", fontsize=7)
        fig.tight_layout()

    source.start()
    if presence:
        presence.start()
    mt = presence.multitarget if presence else None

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
                    event_rows.append([f"{ev.t:.3f}", ev.kind, f"{ev.prob:.3f}",
                                        f"{x_m:.3f}", f"{y_m:.3f}", f"{pose.theta_deg:.1f}",
                                        "" if ev.truth is None else TRUTH_NAMES.get(ev.truth, ev.truth)])
                    print(f"[presence] {ev.kind:3s} p={ev.prob:.2f} robot=({x_m:.1f}, {y_m:.1f}) m"
                          + ("" if ev.truth is None else f" truth={TRUTH_NAMES.get(ev.truth, ev.truth)}"))
                if st.windows != last_windows:
                    last_windows = st.windows
                    trace_rows.append([f"{st.t:.3f}", f"{st.prob:.4f}", int(st.present),
                                        int(st.paused), "" if st.truth is None else st.truth,
                                        f"{x_m:.3f}", f"{y_m:.3f}", f"{pose.theta_deg:.1f}"])
                    if presence.pmap is not None and not st.paused and np.isfinite(st.prob):
                        presence.pmap.update(x_m, y_m, st.prob if st.present else 0.0)

            # ---- NEW: run localization ----
            tracks: List[dict] = []
            if mt is not None and st is not None:
                presence_on = bool(st.present) and not st.paused
                tracks = mt.on_scan(slam, pose, scan.t, presence_on)
                rx_m, ry_m = pose.x_mm / 1000.0, pose.y_mm / 1000.0
                for tk in tracks:
                    dist = float(np.hypot(tk["x"] - rx_m, tk["y"] - ry_m))
                    human_rows.append([
                        f"{scan.t:.3f}", tk["id"],
                        f"{tk['x']:.3f}", f"{tk['y']:.3f}",
                        f"{dist:.3f}", int(presence_on),
                    ])
                    print(f"[loc] t={scan.t:.1f} H{tk['id']:>2d} "
                          f"world=({tk['x']:.2f}, {tk['y']:.2f}) m  dist={dist:.2f} m")

            if not gui and n % 10 == 0:
                msg = (f"[slam] scan {n}: x={pose.x_mm/1000:.2f} y={pose.y_mm/1000:.2f} "
                       f"th={pose.theta_deg:.1f}")
                if st is not None:
                    msg += f" | human {'PRESENT' if st.present else 'no'} (p={st.prob:.2f})"
                if tracks:
                    msg += f" | {len(tracks)} tracked"
                print(msg)

            now = time.time()
            if gui and now - t_draw >= 1.0 / max(cfg.display_fps, 0.1):
                t_draw = now
                raw = slam.raw_map(copy=False)
                rx, ry = slam.mm_to_pixel(pose.x_mm, pose.y_mm)
                r0, r1 = max(int(ry - view_half), 0), min(int(ry + view_half) + 1, p)
                c0, c1 = max(int(rx - view_half), 0), min(int(rx + view_half) + 1, p)
                if r1 > r0 and c1 > c0:
                    crop = raw[r0:r1, c0:c1]
                    ext = (c0 - 0.5, c1 - 0.5, r1 - 0.5, r0 - 0.5)
                    raw_im.set_data(crop); raw_im.set_extent(ext)
                    grid_im.set_data(occupancy_display(crop, cfg.occupied_below, cfg.free_above))
                    grid_im.set_extent(ext)
                traj = np.asarray(slam.trajectory, dtype=float)
                if traj.size:
                    raw_traj.set_data(traj[:, 0] * px_per_mm, traj[:, 1] * px_per_mm)
                raw_robot.set_data([rx], [ry])
                grid_robot.set_data([rx], [ry])
                for ax in (ax_raw, ax_grid):
                    ax.set_xlim(rx - view_half, rx + view_half)
                    ax.set_ylim(ry + view_half, ry - view_half)

                # ---- NEW: draw human tracks ----
                alive = {tk["id"] for tk in tracks}
                for tid in list(track_artists.keys()):
                    if tid not in alive:
                        for art in track_artists[tid]:
                            try: art.remove()
                            except Exception: pass
                        del track_artists[tid]
                rx_m, ry_m = pose.x_mm / 1000.0, pose.y_mm / 1000.0
                for tk in tracks:
                    px, py = slam.mm_to_pixel(tk["x"] * 1000.0, tk["y"] * 1000.0)
                    dist = float(np.hypot(tk["x"] - rx_m, tk["y"] - ry_m))
                    if tk["id"] in track_artists:
                        mk, lbl = track_artists[tk["id"]]
                        mk.set_data([px], [py])
                        lbl.set_position((px + 8, py + 8))
                        lbl.set_text(f"H{tk['id']}\n{dist:.1f}m")
                    else:
                        mk, = ax_raw.plot([px], [py], "o", color="tab:orange", ms=10,
                                           markeredgecolor="black", markeredgewidth=1.5,
                                           zorder=5)
                        lbl = ax_raw.text(px + 8, py + 8, f"H{tk['id']}\n{dist:.1f}m",
                                           fontsize=8, fontweight="bold", color="darkorange",
                                           bbox=dict(facecolor="white", alpha=0.85, pad=2),
                                           zorder=6)
                        track_artists[tk["id"]] = [mk, lbl]

                half = cfg.map_size_meters * 500.0
                outside = abs(pose.x_mm - half) > half or abs(pose.y_mm - half) > half
                head = (f"SLAM | scans {n} | pose ({pose.x_mm/1000:.2f}, {pose.y_mm/1000:.2f}) m "
                        f"| heading {pose.theta_deg:.1f} deg")
                if outside:
                    head += " | WARNING: outside map"
                status.set_text(head)

                if presence and st is not None:
                    color = {"on": "tab:red", "off": "tab:green", "pause": "gray"}
                    if st.paused:
                        txt, c = "PAUSED (moving)", color["pause"]
                    elif np.isnan(st.prob):
                        txt, c = "CSI: warming up...", color["pause"]
                    elif st.present:
                        txt, c = f"HUMAN PRESENT  p={st.prob:.2f}", color["on"]
                    else:
                        txt, c = f"no human  p={st.prob:.2f}", color["off"]
                    if st.truth is not None:
                        txt += f"\ntruth: {TRUTH_NAMES.get(st.truth, st.truth)}"
                    cur = getattr(presence.source, "current", "")
                    if cur:
                        txt += f"   [{cur}]"
                    # ---- NEW: track list in banner ----
                    if mt is not None:
                        if not mt.calibrated:
                            txt += f"\nlocalizer: calibrating ({len(mt.calib_packets)})"
                        elif tracks:
                            lines = [f"\n{len(tracks)} tracked:"]
                            for tk in tracks[:3]:
                                d = float(np.hypot(tk["x"] - rx_m, tk["y"] - ry_m))
                                lines.append(f"  H{tk['id']} @ {d:.2f} m")
                            txt += "\n".join(lines)
                        else:
                            txt += "\nno tracks"
                    banner.set_text(txt)
                    banner.get_bbox_patch().set_facecolor(c)
                    raw_robot.set_color(color["on"] if st.present and not st.paused
                                        else "tab:blue")
                    t_arr, p_arr, on_arr, truth_arr = presence.tracker.trace_arrays()
                    if len(t_arr):
                        xs = t_arr - time.time()
                        line_p.set_data(xs, p_arr)
                        for art in (fill_on, fill_truth):
                            if art is not None:
                                art.remove()
                        fill_on = ax_prob.fill_between(xs, 0, 1, where=on_arr,
                                                        color="tab:red", alpha=0.18, step="post")
                        fill_truth = ax_prob.fill_between(xs, 0, 1, where=truth_arr > 0,
                                                            facecolor="none", edgecolor="black",
                                                            hatch="//", alpha=0.35, step="post",
                                                            linewidth=0)
                    if pm_im is not None:
                        lik = presence.pmap.likelihood()
                        rgba = np.zeros(lik.shape + (4,), np.float32)
                        rgba[..., 0] = 1.0
                        rgba[..., 3] = np.where(np.isnan(lik), 0.0,
                                                 0.55 * np.clip(lik, 0, 1))
                        pm_im.set_data(rgba)
                plt.pause(0.001)
    except KeyboardInterrupt:
        print("\n[slam] stopped")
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
                       ["t", "event", "prob", "robot_x_m", "robot_y_m",
                        "heading_deg", "truth"], event_rows)
            _write_csv(os.path.join(out_dir, "presence_trace.csv"),
                       ["t", "prob", "present", "paused", "truth",
                        "robot_x_m", "robot_y_m", "heading_deg"], trace_rows)
            if presence.pmap is not None:
                np.save(os.path.join(out_dir, "presence_likelihood.npy"),
                         presence.pmap.likelihood())
            print(f"[presence] {len(event_rows)} events, {len(trace_rows)} decisions")
        if mt is not None:
            _write_csv(os.path.join(out_dir, "human_tracks.csv"),
                       ["t", "track_id", "x_m", "y_m", "distance_m", "presence_on"],
                       human_rows)
            print(f"[multitarget] {len(human_rows)} track samples -> human_tracks.csv")
        if n:
            raw = slam.raw_map()
            grid = slam.occupancy_grid(raw)
            np.save(os.path.join(out_dir, "map_raw.npy"), raw)
            np.save(os.path.join(out_dir, "grid.npy"), grid)
            np.save(os.path.join(out_dir, "trajectory_mm.npy"),
                     np.asarray(slam.trajectory, dtype=np.float32))
            print(f"[slam] saved map_raw.npy, grid.npy, trajectory_mm.npy ({n} scans)")


def main() -> None:
    p = argparse.ArgumentParser(description="RPLIDAR SLAM + CSI presence + CSI localization")
    p.add_argument("--port", default="COM3")
    p.add_argument("--baud", type=int, default=115200)
    p.add_argument("--replay")
    p.add_argument("--speed", type=float, default=1.0)
    p.add_argument("--record")
    p.add_argument("--out", default="slam_out")
    p.add_argument("--no-gui", action="store_true")
    p.add_argument("--save-final-png")
    p.add_argument("--max-scans", type=int)
    p.add_argument("--map-pixels", type=int, default=2000)
    p.add_argument("--map-meters", type=float, default=100.0)
    p.add_argument("--grid", type=int, default=500,
                   help="SLAM grid size; keep 500 = 0.2 m/cell for multitarget.pt")
    p.add_argument("--view-meters", type=float, default=6.0)
    p.add_argument("--display-fps", type=float, default=8.0)
    p.add_argument("--min-samples", type=int, default=200)
    p.add_argument("--flip-angles", action="store_true")
    p.add_argument("--occupied-below", type=int, default=100)
    p.add_argument("--free-above", type=int, default=150)

    g = p.add_argument_group("human presence (CSI)")
    g.add_argument("--human-ckpt")
    g.add_argument("--csi-replay", metavar="3DO_ROOT")
    g.add_argument("--csi-script")
    g.add_argument("--csi-seconds", type=float)
    g.add_argument("--csi-speed", type=float, default=1.0)
    g.add_argument("--csi-serial", metavar="PORT")
    g.add_argument("--csi-baud", type=int, default=921600)
    g.add_argument("--presence-hop", type=int, default=25)
    g.add_argument("--presence-smooth", type=int, default=3)
    g.add_argument("--presence-threshold", type=float)
    g.add_argument("--confirm-on", type=int, default=2)
    g.add_argument("--confirm-off", type=int, default=3)
    g.add_argument("--gate-motion", type=float, default=0.0, metavar="M_PER_S")
    g.add_argument("--presence-map", action="store_true")
    g.add_argument("--presence-radius", type=float, default=4.0)
    g.add_argument("--models-dir")

    h = p.add_argument_group("human localization (CSI multi-target)")
    h.add_argument("--multitarget-ckpt", help="trained multitarget.pt")
    h.add_argument("--tx-pos", metavar="X,Y",
                   help="Tx position in SLAM map frame (metres). "
                        "Default: robot start + (5, 0)")
    h.add_argument("--calib-seconds", type=float, default=5.0,
                   help="Empty-room calibration at startup (seconds)")
    h.add_argument("--multitarget-thr", type=float, default=0.4,
                   help="Heatmap peak threshold")
    h.add_argument("--multitarget-gate", type=float, default=0.05,
                   help="Motion gate (m/s); inference skipped above this speed")
    h.add_argument("--virtual-room", metavar="RX_X,RX_Y,TX_X,TX_Y",
               help="Pin the 3DO CSI to a specific room in the map. "
                    "Coordinates in S3DIS metres.")




    args = p.parse_args()


    virtual_room = None
    if args.virtual_room:
        virtual_room = tuple(float(v) for v in args.virtual_room.split(","))
        if len(virtual_room) != 4:
            p.error("--virtual-room must be RX_X,RX_Y,TX_X,TX_Y")

    if args.map_pixels % args.grid:
        p.error("--map-pixels must be divisible by --grid")
    if args.view_meters <= 0 or args.map_meters <= 0:
        p.error("--view-meters and --map-meters must be positive")
    if (args.human_ckpt or args.multitarget_ckpt) and not (args.csi_replay or args.csi_serial):
        p.error("--human-ckpt / --multitarget-ckpt need --csi-replay or --csi-serial")
    if args.multitarget_ckpt and args.grid != 500:
        p.error("--multitarget-ckpt requires --grid 500 (0.2 m/cell to match model)")

    cfg = SlamConfig(port=args.port, baudrate=args.baud,
                     map_size_pixels=args.map_pixels, map_size_meters=args.map_meters,
                     grid_size=args.grid, min_samples=args.min_samples,
                     flip_angles=args.flip_angles, occupied_below=args.occupied_below,
                     free_above=args.free_above, display_fps=args.display_fps,
                     view_meters=args.view_meters)

    mt = None
    if args.multitarget_ckpt:
        tx = None
        if args.tx_pos:
            try:
                tx = tuple(float(v) for v in args.tx_pos.split(","))
                assert len(tx) == 2
            except Exception:
                p.error("--tx-pos must be 'X,Y' in metres")
        mt = MultiTargetRuntime(args.multitarget_ckpt, cfg, tx_xy=tx,
                                 calib_seconds=args.calib_seconds,
                                 det_thr=args.multitarget_thr,
                                 gate_speed=args.multitarget_gate,
                                 models_dir=args.models_dir)

    presence = None
    if args.human_ckpt or args.multitarget_ckpt:
        detector = args.human_ckpt or "variance"   # fallback for multitarget-only
        presence = PresenceRuntime(PresenceConfig(
            detector=detector, csi_root=args.csi_replay,
            csi_script=args.csi_script.split(",") if args.csi_script else None,
            csi_seconds=args.csi_seconds, csi_speed=args.csi_speed,
            csi_serial=args.csi_serial, csi_baud=args.csi_baud,
            hop=args.presence_hop, smooth=args.presence_smooth,
            threshold=args.presence_threshold, confirm_on=args.confirm_on,
            confirm_off=args.confirm_off, gate_speed_mps=args.gate_motion,
            presence_map=args.presence_map, presence_radius_m=args.presence_radius,
            models_dir=args.models_dir), cfg, multitarget=mt)

    source = (ReplayScanSource(args.replay, args.speed)
              if args.replay else RPLidarScanSource(cfg.port, cfg.baudrate))
    run(cfg, source, args.record, args.out, gui=not args.no_gui,
        presence=presence, save_png=args.save_final_png, max_scans=args.max_scans)


if __name__ == "__main__":
    main()