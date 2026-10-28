"""RPLIDAR A1M8 -> BreezySLAM -> robot-centred live views
   + CSI human presence + CSI human localization + LoS/NLoS determination using SLAM walls.
   Includes a --simulate-human mode to test LoS/NLoS against S3DIS walls.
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
# SLAM part
# ======================================================================================
@dataclass
class SlamConfig:
    port: str = "COM3"
    baudrate: int = 115200
    map_size_pixels: int = 2000
    map_size_meters: float = 100.0
    grid_size: int = 500           # 0.2 m/cell
    min_samples: int = 200
    flip_angles: bool = False
    occupied_below: int = 100
    free_above: int = 150
    random_seed: int = 9999
    display_fps: float = 8.0
    view_meters: float = 20.0      # Much larger view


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
# Human presence (CSI)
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
# Multi-target localization & LoS/NLoS runtime
# ======================================================================================
class MultiTargetRuntime:
    def __init__(self, ckpt, slam_cfg, tx_xy=None, calib_seconds=5.0,
                 det_thr=0.4, gate_speed=0.0, models_dir=None, simulate_human=False):
        _add_models_to_path(models_dir)
        try:
            from models.train_localization import MultiTargetLocalizer
        except ImportError as exc:
            raise RuntimeError(
                f"Cannot import MultiTargetLocalizer: {exc}\n"
                f"Ensure train_localization.py is in models/ and PyTorch is installed."
            ) from exc
        
        self.tx_xy_world = np.asarray(tx_xy, dtype=np.float32) if tx_xy is not None else None
        if self.tx_xy_world is not None:
            print(f"[multitarget] loaded {ckpt} (calib {calib_seconds}s), static Tx at {self.tx_xy_world}")
        else:
            print(f"[multitarget] loaded {ckpt} (calib {calib_seconds}s), dynamic Tx")

        self.loc = MultiTargetLocalizer(ckpt, det_thr=det_thr, gate_speed=gate_speed)
        self.loc.tracker.max_dist = 15.0
        self.loc.tracker.n_init = 1
        
        self.slam_cfg = slam_cfg
        self.calib_seconds = float(calib_seconds)
        self.calib_packets: List[np.ndarray] = []
        self.calibrated = False
        self.tracks: List[dict] = []
        self.last_infer_t = -1.0
        self.lock = threading.Lock()
        self._truth_seen = 0
        self._truth_positive = 0
        
        # Human Simulation Mode
        self.simulate_human = simulate_human
        if self.simulate_human:
            print("[multitarget] HUMAN SIMULATION MODE: Ignoring 3DO localization. Generating random walk.")
            self.sim_x = slam_cfg.map_size_meters / 2.0
            self.sim_y = slam_cfg.map_size_meters / 2.0
            self.sim_heading = np.random.uniform(0, 2*np.pi)

    @staticmethod
    def _dist_to_segment(p, a, b):
        ap = p - a
        ab = b - a
        t = np.dot(ap, ab) / (np.dot(ab, ab) + 1e-9)
        t = np.clip(t, 0.0, 1.0)
        projection = a + t * ab
        return np.linalg.norm(p - projection)

    @staticmethod
    def _is_wall_between(p0, p1, grid, cell_size=0.2):
        """Raycasts from p0 to p1 through the SLAM occupancy grid. Returns True if a wall is hit."""
        x0, y0 = p0
        x1, y1 = p1
        dist = np.hypot(x1 - x0, y1 - y0)
        if dist < 0.3:
            return False
        steps = int(dist / (cell_size * 0.5)) + 1
        for i in range(1, steps):
            t = i / steps
            x = x0 + (x1 - x0) * t
            y = y0 + (y1 - y0) * t
            c = int(x / cell_size)
            r = int(y / cell_size)
            if 0 <= r < grid.shape[0] and 0 <= c < grid.shape[1]:
                if grid[r, c] == 100:  # 100 = occupied
                    return True
        return False

    def on_scan(self, slam, pose, t, presence_on):
        with self.lock:
            if not self.calibrated:
                return []
            
            robot_xy = (pose.x_mm / 1000.0, pose.y_mm / 1000.0)
            tx_xy = tuple(float(v) for v in self.tx_xy_world) if self.tx_xy_world is not None else (robot_xy[0] + 5.0, robot_xy[1])
            
            self.loc.update_pose(robot_xy[0], robot_xy[1], t)
            
            if t - self.last_infer_t < 0.5:
                return self.tracks

            cell_mm = self.slam_cfg.map_size_meters * 1000.0 / self.slam_cfg.grid_size
            grid = slam.occupancy_grid()
            
            if self.simulate_human:
                # Move simulated human randomly in free space
                step = 0.15
                self.sim_heading += np.random.normal(0, 0.5)
                nx = self.sim_x + step * np.cos(self.sim_heading)
                ny = self.sim_y + step * np.sin(self.sim_heading)
                
                # Check if new pos is free in grid
                c, r = int(nx / (cell_mm/1000.0)), int(ny / (cell_mm/1000.0))
                if 0 <= r < grid.shape[0] and 0 <= c < grid.shape[1] and grid[r, c] != 100:
                    self.sim_x, self.sim_y = nx, ny
                else:
                    self.sim_heading += np.pi / 2 # bounce
                    
                tracks = []
                if presence_on:
                    tracks.append({
                        "id": 1, "x": self.sim_x, "y": self.sim_y,
                        "vx": 0.0, "vy": 0.0, "hits": 10, "lost": 0
                    })
            else:
                tracks = self.loc.localize(
                    grid=grid, robot_xy=robot_xy, tx_xy=tx_xy,
                    robot_rc=(int(robot_xy[1]*1000/cell_mm), int(robot_xy[0]*1000/cell_mm)),
                    presence_on=presence_on,
                )

            # Calculate LoS / NLoS
            tx_np = np.array(tx_xy)
            rx_np = np.array(robot_xy)
            for tk in tracks:
                human_pos = np.array([tk['x'], tk['y']])
                wall_hit = self._is_wall_between(rx_np, human_pos, grid, cell_size=cell_mm/1000.0)
                dist_link = self._dist_to_segment(human_pos, tx_np, rx_np)
                
                if wall_hit:
                    tk['link_status'] = "NLoS (Wall)"
                elif dist_link < 0.6:
                    tk['link_status'] = "NLoS (Blocked)"
                else:
                    tk['link_status'] = "LoS"

                tk['dist_to_link'] = dist_link
                tk['wall_hit'] = wall_hit

            self.tracks = tracks
            self.last_infer_t = t
            return self.tracks

    def on_csi(self, amp52: np.ndarray, truth: int, t: float) -> None:
        with self.lock:
            amp_2rx = np.stack([amp52, amp52], axis=0)
            if not self.calibrated:
                self.calib_packets.append(amp_2rx)
                need = int(self.calib_seconds * 100)
                if len(self.calib_packets) >= need:
                    self.loc.calibrate(np.stack(self.calib_packets, axis=0))
                    self.calibrated = True
                    print(f"[multitarget] calibrated with {len(self.calib_packets)} packets")
            else:
                self.loc.push_csi(amp_2rx)


# ======================================================================================
# Presence runtime
# ======================================================================================
class PresenceRuntime:
    def __init__(self, pcfg: PresenceConfig, slam_cfg: SlamConfig,
                 multitarget: Optional[MultiTargetRuntime] = None):
        _add_models_to_path(pcfg.models_dir)
        try:
            import models.human_presence as hp
        except ImportError:
            import human_presence as hp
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
# Live runner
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
    human_rows: list = []

    plt = fig = None
    track_artists: dict = {}
    if gui:
        import matplotlib.pyplot as plt_module
        plt = plt_module
        plt.ion()
        
        fig = plt.figure(figsize=(12, 10 if presence else 8))
        gs = fig.add_gridspec(2 if presence else 1, 1,
                              height_ratios=[4, 1.15] if presence else [1])
        ax_raw = fig.add_subplot(gs[0, 0])
        ax_prob = fig.add_subplot(gs[1, 0]) if presence else None

        if hasattr(fig.canvas.manager, "set_window_title"):
            fig.canvas.manager.set_window_title("Robot SLAM + CSI presence + human localization + LoS/NLoS")
                
        raw_im = ax_raw.imshow(np.full((2, 2), 127, np.uint8), cmap="gray",
                                vmin=0, vmax=255, origin="upper", interpolation="nearest")
        (raw_traj,) = ax_raw.plot([], [], "r-", lw=1.2, label="trajectory")
        (raw_robot,) = ax_raw.plot([], [], "o", color="tab:blue", ms=7, label="robot (Rx)")
        ax_raw.set_title("Raw SLAM map (robot-centred)")
        ax_raw.set_xlabel("x (pixels)"); ax_raw.set_ylabel("y (pixels)")
        ax_raw.legend(loc="upper right")

        status = fig.suptitle("Waiting for scans...")
        pm_im = banner = line_p = fill_on = fill_truth = None
        if presence:
            banner = ax_raw.text(0.02, 0.97, "", transform=ax_raw.transAxes, va="top",
                                  fontsize=11, fontweight="bold", color="white",
                                  bbox=dict(facecolor="gray", alpha=0.9, pad=4))
            (line_p,) = ax_prob.plot([], [], lw=1.3, color="tab:blue", label="P(person)")
            ax_prob.axhline(presence.detector.threshold, ls="--", color="gray", lw=0.8, label="threshold")
            ax_prob.set_xlim(-60, 0); ax_prob.set_ylim(-0.05, 1.05)
            ax_prob.set_xlabel("seconds ago"); ax_prob.set_ylabel("P(person)")
            ax_prob.set_title("CSI human detector", fontsize=9)
            ax_prob.legend(loc="upper left", fontsize=7)
        fig.tight_layout()

    source.start()
    if presence:
        presence.start()
    mt = presence.multitarget if presence else None

    tx_dot = line_tx_rx = None
    if gui and mt is not None and mt.tx_xy_world is not None:
        tx_x, tx_y = mt.tx_xy_world
        tx_px, tx_py = slam.mm_to_pixel(tx_x * 1000.0, tx_y * 1000.0)
        tx_dot, = ax_raw.plot(tx_px, tx_py, "^", color="magenta", ms=10, markeredgecolor="black", label="Tx (Anchor)", zorder=6)
        line_tx_rx, = ax_raw.plot([], [], "--", color="white", alpha=0.5, lw=2, zorder=4)
        ax_raw.legend(loc="upper right")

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
                if st.windows != last_windows:
                    last_windows = st.windows
                    trace_rows.append([f"{st.t:.3f}", f"{st.prob:.4f}", int(st.present),
                                        int(st.paused), "" if st.truth is None else st.truth,
                                        f"{x_m:.3f}", f"{y_m:.3f}", f"{pose.theta_deg:.1f}"])

            tracks: List[dict] = []
            if mt is not None and st is not None:
                presence_on = bool(st.present) and not st.paused
                tracks = mt.on_scan(slam, pose, scan.t, presence_on)
                rx_m, ry_m = pose.x_mm / 1000.0, pose.y_mm / 1000.0
                for tk in tracks:
                    dist = float(np.hypot(tk["x"] - rx_m, tk["y"] - ry_m))
                    human_rows.append([
                        f"{scan.t:.3f}", tk["id"], f"{tk['x']:.3f}", f"{tk['y']:.3f}",
                        f"{dist:.3f}", int(presence_on), tk.get("link_status", "Unknown"), f"{tk.get('dist_to_link', -1):.2f}"
                    ])

            if not gui and n % 10 == 0:
                msg = f"[slam] scan {n}: x={pose.x_mm/1000:.2f} y={pose.y_mm/1000:.2f} th={pose.theta_deg:.1f}"
                if st is not None:
                    msg += f" | human {'PRESENT' if st.present else 'no'} (p={st.prob:.2f})"
                if tracks:
                    for tk in tracks:
                        msg += f" | H{tk['id']} {tk.get('link_status')} (d={tk.get('dist_to_link', -1):.2f}m)"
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
                    
                traj = np.asarray(slam.trajectory, dtype=float)
                if traj.size:
                    raw_traj.set_data(traj[:, 0] * px_per_mm, traj[:, 1] * px_per_mm)
                    
                raw_robot.set_data([rx], [ry])
                ax_raw.set_xlim(rx - view_half, rx + view_half)
                ax_raw.set_ylim(ry + view_half, ry - view_half)

                if mt is not None and mt.tx_xy_world is not None and line_tx_rx is not None:
                    tx_x, tx_y = mt.tx_xy_world
                    tx_px, tx_py = slam.mm_to_pixel(tx_x * 1000.0, tx_y * 1000.0)
                    line_tx_rx.set_data([rx, tx_px], [ry, tx_py])

                alive = {tk["id"] for tk in tracks}
                for tid in list(track_artists.keys()):
                    if tid not in alive:
                        for art in track_artists[tid]:
                            try: art.remove()
                            except Exception: pass
                        del track_artists[tid]
                
                rx_m, ry_m = pose.x_mm / 1000.0, pose.y_mm / 1000.0
                anchor_px, anchor_py = rx, ry

                for tk in tracks:
                    px, py = slam.mm_to_pixel(tk["x"] * 1000.0, tk["y"] * 1000.0)
                    dist = float(np.hypot(tk["x"] - rx_m, tk["y"] - ry_m))
                    status_str = tk.get("link_status", "")
                    color = "red" if "NLoS" in status_str else "tab:orange"
                    line_color = "red" if "NLoS" in status_str else "lime"
                    
                    if tk["id"] in track_artists:
                        mk, lbl, ln = track_artists[tk["id"]]
                        mk.set_data([px], [py]); mk.set_color(color)
                        lbl.set_position((px + 8, py + 8))
                        lbl.set_text(f"H{tk['id']}\n{dist:.1f}m\n{status_str}")
                        ln.set_data([anchor_px, px], [anchor_py, py]); ln.set_color(line_color)
                    else:
                        mk, = ax_raw.plot([px], [py], "o", color=color, ms=10, markeredgecolor="black", markeredgewidth=1.5, zorder=5)
                        lbl = ax_raw.text(px + 8, py + 8, f"H{tk['id']}\n{dist:.1f}m\n{status_str}",
                                           fontsize=8, fontweight="bold", color=color,
                                           bbox=dict(facecolor="white", alpha=0.85, pad=2), zorder=6)
                        ln, = ax_raw.plot([anchor_px, px], [anchor_py, py], "-", color=line_color, lw=2, alpha=0.8, zorder=4)
                        track_artists[tk["id"]] = [mk, lbl, ln]

                half = cfg.map_size_meters * 500.0
                outside = abs(pose.x_mm - half) > half or abs(pose.y_mm - half) > half
                head = (f"SLAM | scans {n} | pose ({pose.x_mm/1000:.2f}, {pose.y_mm/1000:.2f}) m | heading {pose.theta_deg:.1f} deg")
                if outside: head += " | WARNING: outside map"
                status.set_text(head)

                if presence and st is not None:
                    color_bg = {"on": "tab:red", "off": "tab:green", "pause": "gray"}
                    if st.paused: txt, c = "PAUSED (moving)", color_bg["pause"]
                    elif np.isnan(st.prob): txt, c = "CSI: warming up...", color_bg["pause"]
                    elif st.present: txt, c = f"HUMAN PRESENT  p={st.prob:.2f}", color_bg["on"]
                    else: txt, c = f"no human  p={st.prob:.2f}", color_bg["off"]
                    
                    if mt is not None and mt.simulate_human:
                        txt += "\n[SIMULATED HUMAN]"
                        
                    banner.set_text(txt)
                    banner.get_bbox_patch().set_facecolor(c)
                    raw_robot.set_color(color_bg["on"] if st.present and not st.paused else "tab:blue")
                    t_arr, p_arr, on_arr, truth_arr = presence.tracker.trace_arrays()
                    if len(t_arr):
                        xs = t_arr - time.time()
                        line_p.set_data(xs, p_arr)
                        for art in (fill_on, fill_truth):
                            if art is not None: art.remove()
                        fill_on = ax_prob.fill_between(xs, 0, 1, where=on_arr, color="tab:red", alpha=0.18, step="post")
                        fill_truth = ax_prob.fill_between(xs, 0, 1, where=truth_arr > 0, facecolor="none", edgecolor="black", hatch="//", alpha=0.35, step="post", linewidth=0)
                plt.pause(0.001)
    except KeyboardInterrupt:
        print("\n[slam] stopped")
    finally:
        source.stop()
        if presence: presence.stop()
        os.makedirs(out_dir, exist_ok=True)
        if recorder: recorder.save(record_path)
        if gui and fig is not None and save_png:
            fig.savefig(save_png, dpi=110)
        if presence:
            _write_csv(os.path.join(out_dir, "presence_events.csv"), ["t", "event", "prob", "robot_x_m", "robot_y_m", "heading_deg", "truth"], event_rows)
            _write_csv(os.path.join(out_dir, "presence_trace.csv"), ["t", "prob", "present", "paused", "truth", "robot_x_m", "robot_y_m", "heading_deg"], trace_rows)
        if mt is not None:
            _write_csv(os.path.join(out_dir, "human_tracks.csv"), ["t", "track_id", "x_m", "y_m", "distance_m", "presence_on", "link_status", "dist_to_link"], human_rows)
        if n:
            raw = slam.raw_map()
            np.save(os.path.join(out_dir, "map_raw.npy"), raw)
            np.save(os.path.join(out_dir, "trajectory_mm.npy"), np.asarray(slam.trajectory, dtype=np.float32))


def main() -> None:
    p = argparse.ArgumentParser()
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
    p.add_argument("--grid", type=int, default=500)
    p.add_argument("--view-meters", type=float, default=20.0)
    p.add_argument("--display-fps", type=float, default=8.0)
    p.add_argument("--min-samples", type=int, default=200)
    p.add_argument("--flip-angles", action="store_true")
    p.add_argument("--occupied-below", type=int, default=100)
    p.add_argument("--free-above", type=int, default=150)

    g = p.add_argument_group("human presence (CSI)")
    g.add_argument("--human-ckpt")
    g.add_argument("--csi-replay")
    g.add_argument("--csi-script")
    g.add_argument("--csi-seconds", type=float)
    g.add_argument("--csi-speed", type=float, default=1.0)
    g.add_argument("--csi-serial")
    g.add_argument("--csi-baud", type=int, default=921600)
    g.add_argument("--presence-hop", type=int, default=25)
    g.add_argument("--presence-smooth", type=int, default=3)
    g.add_argument("--presence-threshold", type=float)
    g.add_argument("--confirm-on", type=int, default=2)
    g.add_argument("--confirm-off", type=int, default=3)
    g.add_argument("--gate-motion", type=float, default=0.0)
    g.add_argument("--presence-map", action="store_true")
    g.add_argument("--presence-radius", type=float, default=4.0)
    g.add_argument("--models-dir")

    h = p.add_argument_group("human localization (CSI multi-target)")
    h.add_argument("--multitarget-ckpt")
    h.add_argument("--tx-pos", metavar="X,Y", default=None)
    h.add_argument("--calib-seconds", type=float, default=5.0)
    h.add_argument("--multitarget-thr", type=float, default=0.4)
    h.add_argument("--multitarget-gate", type=float, default=0.0)
    h.add_argument("--simulate-human", action="store_true", 
                   help="Ignore 3DO coordinates, simulate human walking freely in S3DIS map")

    args = p.parse_args()
    if args.map_pixels % args.grid: p.error("--map-pixels must be divisible by --grid")
    
    cfg = SlamConfig(port=args.port, baudrate=args.baud, map_size_pixels=args.map_pixels,
                     map_size_meters=args.map_meters, grid_size=args.grid, min_samples=args.min_samples,
                     flip_angles=args.flip_angles, occupied_below=args.occupied_below,
                     free_above=args.free_above, display_fps=args.display_fps, view_meters=args.view_meters)

    mt = None
    if args.multitarget_ckpt:
        tx = None
        if args.tx_pos:
            tx = tuple(float(v) for v in args.tx_pos.split(","))
        else:
            tx = (cfg.map_size_meters / 2.0 + 5.0, cfg.map_size_meters / 2.0)
            
        mt = MultiTargetRuntime(args.multitarget_ckpt, cfg, tx_xy=tx,
                                 calib_seconds=args.calib_seconds, det_thr=args.multitarget_thr,
                                 gate_speed=args.multitarget_gate, models_dir=args.models_dir,
                                 simulate_human=args.simulate_human)

    presence = None
    if args.human_ckpt or args.multitarget_ckpt:
        presence = PresenceRuntime(PresenceConfig(
            detector=args.human_ckpt or "variance", csi_root=args.csi_replay,
            csi_script=args.csi_script.split(",") if args.csi_script else None,
            csi_seconds=args.csi_seconds, csi_speed=args.csi_speed, csi_serial=args.csi_serial,
            csi_baud=args.csi_baud, hop=args.presence_hop, smooth=args.presence_smooth,
            threshold=args.presence_threshold, confirm_on=args.confirm_on, confirm_off=args.confirm_off,
            gate_speed_mps=args.gate_motion, presence_map=args.presence_map,
            presence_radius_m=args.presence_radius, models_dir=args.models_dir), cfg, multitarget=mt)

    source = (ReplayScanSource(args.replay, args.speed) if args.replay else RPLidarScanSource(cfg.port, cfg.baudrate))
    run(cfg, source, args.record, args.out, gui=not args.no_gui, presence=presence, max_scans=args.max_scans)

if __name__ == "__main__":
    main()