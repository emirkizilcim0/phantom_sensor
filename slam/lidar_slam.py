"""RPLIDAR SLAM + CSI presence + localization + physics LoS/NLoS.
Fixes: Hard negative training support, periodic interference protection, dynamic Rx/Tx.
"""

from __future__ import annotations
import argparse, csv, os, queue, sys, threading, time
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

import numpy as np

@dataclass
class SlamConfig:
    port: str = "COM3"; baudrate: int = 115200
    map_size_pixels: int = 2000; map_size_meters: float = 100.0
    grid_size: int = 500; min_samples: int = 200
    flip_angles: bool = False
    occupied_below: int = 100; free_above: int = 150
    random_seed: int = 9999
    display_fps: float = 8.0; view_meters: float = 20.0

@dataclass
class Scan: angles_deg: np.ndarray; dists_mm: np.ndarray; t: float
@dataclass
class Pose: x_mm: float; y_mm: float; theta_deg: float

class RPLidarScanSource:
    def __init__(self, port, baudrate=115200, max_failures=5):
        self.port, self.baudrate, self.max_failures = port, baudrate, max_failures
        self._q = queue.Queue(maxsize=2); self._stop = threading.Event()
        self._thread = None; self.exhausted = False; self.error = None
    def start(self):
        self._thread = threading.Thread(target=self._reader, daemon=True); self._thread.start()
    def stop(self):
        self._stop.set()
        if self._thread: self._thread.join(timeout=5.0)
    def get(self, timeout=1.0):
        if self.error: raise RuntimeError(f"LiDAR failed: {self.error!r}")
        try: return self._q.get(timeout=timeout)
        except queue.Empty: return None
    def _put_latest(self, scan):
        try: self._q.put_nowait(scan)
        except queue.Full:
            try: self._q.get_nowait()
            except queue.Empty: pass
            try: self._q.put_nowait(scan)
            except queue.Full: pass
    def _reader(self):
        try: from rplidar import RPLidar
        except ImportError:
            self.error = RuntimeError("Install: pip install rplidar-roboticia")
            self.exhausted = True; return
        failures = 0
        while not self._stop.is_set():
            lidar = None
            try:
                lidar = RPLidar(self.port, baudrate=self.baudrate, timeout=3)
                try: print(f"[lidar] health: {lidar.get_health()}")
                except: pass
                first = True
                for raw in lidar.iter_scans():
                    if self._stop.is_set(): break
                    if first: first = False; continue
                    failures = 0
                    arr = np.asarray([(a, d) for _, a, d in raw], dtype=np.float32)
                    if arr.size: self._put_latest(Scan(arr[:, 0], arr[:, 1], time.time()))
            except Exception as exc:
                failures += 1
                print(f"[lidar] {type(exc).__name__}: {exc} ({failures}/{self.max_failures})")
                if failures >= self.max_failures:
                    self.error, self.exhausted = exc, True; return
            finally:
                if lidar:
                    for fn in (getattr(lidar, "stop", None), getattr(lidar, "stop_motor", None),
                               getattr(lidar, "disconnect", None)):
                        if fn:
                            try: fn()
                            except: pass
            if not self._stop.is_set(): time.sleep(1.0)

class ReplayScanSource:
    def __init__(self, path, speed=1.0):
        with np.load(path) as data:
            self._a, self._r = data["angles"], data["dists"]
            self._off, self._ts = data["offsets"], data["timestamps"]
        self._i = 0; self._speed = max(float(speed), 1e-3); self.exhausted = False
    def start(self): pass
    def stop(self): pass
    def get(self, timeout=1.0):
        if self._i >= len(self._ts): self.exhausted = True; return None
        if self._i > 0:
            delay = max(float(self._ts[self._i] - self._ts[self._i - 1]), 0.0) / self._speed
            time.sleep(min(delay, 1.0))
        lo, hi = int(self._off[self._i]), int(self._off[self._i + 1])
        scan = Scan(self._a[lo:hi].astype(np.float32), self._r[lo:hi].astype(np.float32),
                    float(self._ts[self._i]))
        self._i += 1
        return scan

def to_occupancy(raw, ocb, fa):
    occ = np.full(raw.shape, -1, dtype=np.int8)
    occ[raw >= fa] = 0; occ[raw <= ocb] = 100
    return occ

def downsample_occupancy(occ, gs, or_=0.18, fr_=0.55):
    p = occ.shape[0]; blk = p // gs
    blocks = (occ.reshape(gs, blk, gs, blk).transpose(0, 2, 1, 3).reshape(gs, gs, -1))
    cnt = blocks.shape[-1]
    of = np.count_nonzero(blocks == 100, axis=-1) / cnt
    ff = np.count_nonzero(blocks == 0, axis=-1) / cnt
    out = np.full((gs, gs), -1, dtype=np.int8)
    out[ff >= fr_] = 0; out[of >= or_] = 100
    return out

class LidarSlam:
    def __init__(self, cfg):
        try:
            from breezyslam.algorithms import RMHC_SLAM
            from breezyslam.sensors import RPLidarA1
        except ImportError as exc:
            raise RuntimeError("BreezySLAM is not installed.") from exc
        self.cfg = cfg
        self._slam = RMHC_SLAM(RPLidarA1(), cfg.map_size_pixels, cfg.map_size_meters, random_seed=cfg.random_seed)
        self._mapbytes = bytearray(cfg.map_size_pixels ** 2)
        self._prev = None
        c = cfg.map_size_meters * 500.0
        self.pose = Pose(c, c, 0.0); self.trajectory = []
    def update(self, scan):
        a, d = scan.angles_deg, scan.dists_mm
        ok = np.isfinite(a) & np.isfinite(d) & (d > 0)
        a, d = a[ok], d[ok]
        if self.cfg.flip_angles: a = (360.0 - a) % 360.0
        o = np.argsort(a); a, d = a[o], d[o]
        if len(d) >= self.cfg.min_samples:
            self._prev = (d.astype(int).tolist(), a.astype(float).tolist())
        elif self._prev is None: return None
        dists, angs = self._prev
        self._slam.update(dists, scan_angles_degrees=angs)
        x, y, th = self._slam.getpos()
        self.pose = Pose(float(x), float(y), float(th))
        self.trajectory.append((self.pose.x_mm, self.pose.y_mm))
        return self.pose
    def raw_map(self, copy=True):
        self._slam.getmap(self._mapbytes)
        p = self.cfg.map_size_pixels
        view = np.frombuffer(self._mapbytes, dtype=np.uint8).reshape(p, p)
        return view.copy() if copy else view
    def occupancy_grid(self, raw=None):
        if raw is None: raw = self.raw_map()
        return downsample_occupancy(to_occupancy(raw, self.cfg.occupied_below, self.cfg.free_above),
                                    self.cfg.grid_size)
    def mm_to_pixel(self, x_mm, y_mm):
        f = self.cfg.map_size_pixels / (self.cfg.map_size_meters * 1000.0)
        return x_mm * f, y_mm * f

@dataclass
class PresenceConfig:
    detector: str
    csi_root: Optional[str] = None
    csi_script: Optional[List[str]] = None
    csi_seconds: Optional[float] = None
    csi_speed: float = 1.0
    csi_serial: Optional[str] = None
    csi_baud: int = 921600
    hop: int = 25; smooth: int = 3
    threshold: Optional[float] = None
    confirm_on: int = 2; confirm_off: int = 10
    gate_speed_mps: float = 0.0
    models_dir: Optional[str] = None

def _add_models_to_path(models_dir):
    here = Path(__file__).resolve().parent
    for d in ([Path(models_dir)] if models_dir else []) + [
        here, here.parent, here.parent / "models", Path.cwd(), Path.cwd() / "models"
    ]:
        if d.is_dir() and str(d) not in sys.path: sys.path.append(str(d))

class SignalSimulator:
    REF_TX = np.array([0.0, 2.0]); REF_RX = np.array([6.0, 2.0]); REF_H = np.array([3.0, 2.0])
    ATTEN_CUTOFF = 0.30

    @staticmethod
    def count_walls(p0, p1, grid, cell=0.2):
        if grid is None: return 0
        x0, y0 = p0; x1, y1 = p1
        dist = np.hypot(x1 - x0, y1 - y0)
        if dist < 0.3: return 0
        steps = min(int(dist / (cell * 0.5)) + 1, 300)
        walls, prev = 0, False
        for i in range(1, steps):
            t = i / steps
            c, r = int((x0 + (x1 - x0) * t) / cell), int((y0 + (y1 - y0) * t) / cell)
            if 0 <= r < grid.shape[0] and 0 <= c < grid.shape[1]:
                is_wall = grid[r, c] == 100
                if is_wall and not prev: walls += 1
                prev = is_wall
        return walls

    @classmethod
    def attenuation(cls, rx, human, tx, grid, cell=0.2):
        rx, human, tx = np.array(rx), np.array(human), np.array(tx)
        d_tx_h = max(float(np.linalg.norm(tx - human)), 0.3)
        d_rx_h = max(float(np.linalg.norm(rx - human)), 0.3)
        s_world = 1.0 / (d_tx_h * d_rx_h)
        s_ref = 1.0 / (float(np.linalg.norm(cls.REF_TX - cls.REF_H))
                       * float(np.linalg.norm(cls.REF_RX - cls.REF_H)))
        walls = cls.count_walls(rx, human, grid, cell) + cls.count_walls(tx, human, grid, cell)
        return float(np.clip((s_world / s_ref) * (0.5 ** walls), 0.0, 1.0))

class MultiTargetRuntime:
    def __init__(self, ckpt, slam_cfg, tx_xy=None, bg=None,
                 det_thr=0.4, models_dir=None, simulate_human=False, fixed_room=None):
        _add_models_to_path(models_dir)
        
        from models.train_localization import MultiTargetLocalizer

        self.tx_xy_world = np.asarray(tx_xy, dtype=np.float32) if tx_xy is not None else None
        self.loc = MultiTargetLocalizer(ckpt, det_thr=det_thr, gate_speed=0.0)
        self.loc.tracker.max_dist = 15.0; self.loc.tracker.n_init = 1
        self.slam_cfg = slam_cfg
        self.tracks, self.last_infer_t = [], -1.0
        self.lock = threading.Lock()
        self.simulate_human, self.fixed_room = simulate_human, fixed_room
        self.true_human_pos = None
        self.sim_x = self.sim_y = 0.0
        self.sim_heading = 0.0
        self.calibrated = False

        if bg is not None:
            self.loc.set_bg(bg)
            self.calibrated = True
            print(f"[multitarget] bg set from disk (mean={np.asarray(bg).mean():.1f})")

        if simulate_human:
            print("[multitarget] SIMULATE-HUMAN (waits for first non-empty CSI to spawn)")
        elif fixed_room is not None:
            print(f"[multitarget] FIXED-ROOM at {fixed_room}")
        else:
            print("[multitarget] GHOST-ROOM (3DO room follows robot, no physics)")

    def get_true_human_pos(self): return self.true_human_pos

    def spawn_human_near(self, x, y):
        if self.simulate_human:
            self.sim_x = float(x); self.sim_y = float(y)
            self.sim_heading = np.random.uniform(0, 2*np.pi)
            self.true_human_pos = (self.sim_x, self.sim_y)
            print(f"[multitarget] ★ SPAWNED simulated human at ({x:.1f}, {y:.1f})")

    @staticmethod
    def _dist_to_segment(p, a, b):
        ap, ab = p - a, b - a
        t = np.clip(np.dot(ap, ab) / (np.dot(ab, ab) + 1e-9), 0, 1)
        return float(np.linalg.norm(p - (a + t*ab)))

    def on_scan(self, slam, pose, t, presence_on, det_prob=None, det_thr=None):
        with self.lock:
            if not self.calibrated: return []
            robot_xy = (pose.x_mm/1000.0, pose.y_mm/1000.0)
            tx_xy = tuple(float(v) for v in self.tx_xy_world) if self.tx_xy_world is not None \
                    else (robot_xy[0]+5.0, robot_xy[1])
            self.loc.update_pose(robot_xy[0], robot_xy[1], t)
            # Give the localizer the detector's PROBABILITY (a bare bool throws the score away).
            # det_prob is None while paused / warming up -> bool path (presence_on) is used instead.
            loc_presence_on = presence_on
            if det_prob is not None:
                self.loc.update_detector(prob=float(det_prob), thr=det_thr)
                loc_presence_on = None
            cell_mm = self.slam_cfg.map_size_meters*1000.0 / self.slam_cfg.grid_size
            grid = slam.occupancy_grid()

            if self.simulate_human:
                if self.true_human_pos is not None:
                    self.sim_heading += np.random.normal(0, 0.5)
                    nx = self.sim_x + 0.15*np.cos(self.sim_heading)
                    ny = self.sim_y + 0.15*np.sin(self.sim_heading)
                    c, r = int(nx/(cell_mm/1000.0)), int(ny/(cell_mm/1000.0))
                    if 0 <= r < grid.shape[0] and 0 <= c < grid.shape[1] and grid[r, c] != 100:
                        self.sim_x, self.sim_y = nx, ny
                    else:
                        self.sim_heading += np.pi/2
                    self.true_human_pos = (self.sim_x, self.sim_y)
            elif self.fixed_room is not None:
                raw = self.loc.localize(grid=None, robot_xy=(6.0,2.0), tx_xy=(0.0,2.0),
                                        robot_rc=None, presence_on=loc_presence_on)
                if raw:
                    self.true_human_pos = (self.fixed_room[0] + (raw[0]['x']-6.0),
                                            self.fixed_room[1] + (raw[0]['y']-2.0))

            if t - self.last_infer_t < 0.5: return self.tracks

            if self.simulate_human:
                tracks = []
                if presence_on and self.true_human_pos is not None:
                    tracks = [{"id": 1, "x": self.sim_x, "y": self.sim_y, "vx": 0, "vy": 0,
                               "hits": 10, "lost": 0}]
            elif self.fixed_room is not None:
                raw = self.loc.localize(grid=None, robot_xy=(6.0,2.0), tx_xy=(0.0,2.0),
                                        robot_rc=None, presence_on=loc_presence_on)
                tracks = [{"id": tk["id"],
                           "x": self.fixed_room[0] + (tk["x"]-6.0),
                           "y": self.fixed_room[1] + (tk["y"]-2.0),
                           "vx": 0, "vy": 0, "hits": 10, "lost": 0} for tk in raw]
            else:
                tracks = self.loc.localize(grid=grid, robot_xy=robot_xy, tx_xy=tx_xy,
                                            robot_rc=(int(robot_xy[1]*1000/cell_mm),
                                                      int(robot_xy[0]*1000/cell_mm)),
                                            presence_on=loc_presence_on)

            tx_np, rx_np = np.array(tx_xy), np.array(robot_xy)
            for tk in tracks:
                hp = np.array([tk["x"], tk["y"]])
                walls = SignalSimulator.count_walls(rx_np, hp, grid, cell_mm/1000.0)
                dl = self._dist_to_segment(hp, tx_np, rx_np)
                tk["link_status"] = ("NLoS (Wall)" if walls > 0
                                      else "NLoS (Blocked)" if dl < 0.6 else "LoS")
                tk["dist_to_link"] = dl
            self.tracks = tracks
            self.last_infer_t = t
            return self.tracks

    def on_csi(self, amp52, truth, t):
        with self.lock:
            if self.calibrated:
                self.loc.push_csi(np.stack([amp52, amp52], axis=0))

class PresenceRuntime:
    def __init__(self, pcfg, slam_cfg, multitarget=None):
        _add_models_to_path(pcfg.models_dir)
        import models.human_presence as hp
        
        self.pcfg = pcfg
        self.detector = hp.make_detector(pcfg.detector, hop=pcfg.hop,
                                          smooth=pcfg.smooth, threshold=pcfg.threshold)
        self.tracker = hp.PresenceTracker(self.detector, pcfg.confirm_on, pcfg.confirm_off)
        if pcfg.csi_serial:
            self.source = hp.SerialCsiSource(pcfg.csi_serial, pcfg.csi_baud)
        else:
            script = pcfg.csi_script or hp.default_script(pcfg.csi_root)
            print(f"[presence] CSI script: {', '.join(script)}")
            self.source = hp.CsiReplaySource(pcfg.csi_root, script,
                                              speed=pcfg.csi_speed, seconds=pcfg.csi_seconds)
        self._prev, self._moving_until = None, -1.0
        self.multitarget = multitarget
        self._pose_lock, self._latest_pose = threading.Lock(), None
        self._grid_lock, self._latest_grid = threading.Lock(), None
        self._last_log, self._last_attn = 0.0, 1.0
        self._spawned = False
        if multitarget is not None and multitarget.fixed_room is not None:
            self._mode = "fixed_room"
        elif multitarget is not None and multitarget.simulate_human:
            self._mode = "simulated"
        else:
            self._mode = "ghost"
        print(f"[presence] MODE = '{self._mode}' (physics={'ON' if self._mode == 'simulated' else 'OFF'})")

        self._trim_b_segments(max_seconds=3)

    def _trim_b_segments(self, max_seconds=3):
        if not hasattr(self.source, 'segments'): return
        for i, seg in enumerate(self.source.segments):
            name, amp, cls = seg
            short = name.split("/")[-1] if "/" in name else name
            if short.startswith("b"):
                max_n = min(int(max_seconds * 100), len(amp))
                if max_n < len(amp):
                    self.source.segments[i] = (name, amp[:max_n], cls[:max_n])
                    print(f"[presence] trimmed '{name}': {len(amp)} → {max_n} pkts ({max_seconds}s)")

    def update_pose(self, pose):
        with self._pose_lock: self._latest_pose = pose
    def update_grid(self, grid):
        with self._grid_lock: self._latest_grid = grid

    def _apply_physics(self, amp, truth, t):
        if self._mode != "simulated":
            return amp

        if truth > 0 and not self._spawned and self.multitarget is not None:
            with self._pose_lock: pose = self._latest_pose
            if pose is not None:
                rx, ry = pose.x_mm / 1000.0, pose.y_mm / 1000.0
                with self._grid_lock: grid = self._latest_grid
                for _ in range(30):
                    angle = np.random.uniform(0, 2*np.pi)
                    sx = rx + 2.0 * np.cos(angle)
                    sy = ry + 2.0 * np.sin(angle)
                    if grid is None: break
                    c, r = int(sx / 0.2), int(sy / 0.2)
                    if 0 <= r < grid.shape[0] and 0 <= c < grid.shape[1] and grid[r, c] != 100:
                        break
                self.multitarget.spawn_human_near(sx, sy)
                self._spawned = True
            return amp

        if truth == 0 or self.multitarget is None:
            return amp

        human = self.multitarget.get_true_human_pos()
        with self._pose_lock: pose = self._latest_pose
        if human is None or pose is None:
            return amp

        rx = (pose.x_mm/1000.0, pose.y_mm/1000.0)
        tx = tuple(float(v) for v in self.multitarget.tx_xy_world) \
             if self.multitarget.tx_xy_world is not None else (rx[0]+5.0, rx[1])
        with self._grid_lock: grid = self._latest_grid

        attn = SignalSimulator.attenuation(rx, human, tx, grid, cell=0.2)
        self._last_attn = attn

        if t - self._last_log > 1.0:
            d_rx = float(np.linalg.norm(np.array(rx)-np.array(human)))
            d_tx = float(np.linalg.norm(np.array(tx)-np.array(human)))
            walls = SignalSimulator.count_walls(rx, human, grid, 0.2)
            print(f"[physics] attn={attn:.3f} d_rx={d_rx:.1f}m d_tx={d_tx:.1f}m walls={walls}")
            self._last_log = t

        bg = self.multitarget.loc.bg
        if attn < SignalSimulator.ATTEN_CUTOFF:
            return bg.astype(np.float32) if bg is not None else amp

        eff = ((attn - SignalSimulator.ATTEN_CUTOFF)
                / (1.0 - SignalSimulator.ATTEN_CUTOFF)) ** 1.5
        if bg is None: return amp
        return (bg + (amp - bg) * eff).astype(np.float32)

    def start(self):
        def _on_csi(amp, truth, t):
            amp_mod = self._apply_physics(amp, truth, t)
            self.tracker.push(amp_mod, truth, t)
            if self.multitarget is not None:
                self.multitarget.on_csi(amp_mod, truth, t)
        self.source.start(_on_csi)

    def stop(self): self.source.stop()

    def on_scan(self, pose, scan_t):
        self.update_pose(pose)
        if self.pcfg.gate_speed_mps <= 0: return
        if self._prev is not None and scan_t > self._prev[2]:
            v = np.hypot(pose.x_mm-self._prev[0], pose.y_mm-self._prev[1])/1000.0/(scan_t-self._prev[2])
            if v > self.pcfg.gate_speed_mps: self._moving_until = scan_t + 1.5
        self._prev = (pose.x_mm, pose.y_mm, scan_t)
        self.tracker.set_paused(scan_t < self._moving_until)

TRUTH_NAMES = {0: "empty", 1: "human presence", 2: "human presence", 3: "human presence"}

def _write_csv(path, header, rows):
    with open(path, "w", newline="") as f:
        w = csv.writer(f); w.writerow(header); w.writerows(rows)

def run(cfg, source, record_path, out_dir, gui, presence=None, save_png=None, max_scans=None):
    slam = LidarSlam(cfg)
    recorder = None
    if record_path:
        class ScanRecorder:
            def __init__(self): self.angles, self.dists, self.timestamps = [], [], []
            def add(self, scan):
                self.angles.append(scan.angles_deg.copy()); self.dists.append(scan.dists_mm.copy()); self.timestamps.append(scan.t)
            def save(self, path):
                if not self.timestamps: return
                off = np.cumsum([0] + [len(a) for a in self.angles])
                np.savez_compressed(path, angles=np.concatenate(self.angles), dists=np.concatenate(self.dists),
                                    offsets=off, timestamps=np.asarray(self.timestamps, dtype=np.float64))
        recorder = ScanRecorder()

    p = cfg.map_size_pixels
    px_per_mm = p / (cfg.map_size_meters*1000.0)
    view_half = cfg.view_meters*500.0*px_per_mm
    trace_rows, event_rows, human_rows = [], [], []

    plt = fig = None; track_artists = {}
    if gui:
        import matplotlib.pyplot as plt_module
        plt = plt_module; plt.ion()
        fig = plt.figure(figsize=(12, 10 if presence else 8))
        gs = fig.add_gridspec(2 if presence else 1, 1,
                              height_ratios=[4, 1.15] if presence else [1])
        ax_raw = fig.add_subplot(gs[0, 0])
        ax_prob = fig.add_subplot(gs[1, 0]) if presence else None
        if hasattr(fig.canvas.manager, "set_window_title"):
            fig.canvas.manager.set_window_title("SLAM + CSI + Physics Attenuation")
        raw_im = ax_raw.imshow(np.full((2, 2), 127, np.uint8), cmap="gray",
                                vmin=0, vmax=255, origin="upper")
        (raw_traj,) = ax_raw.plot([], [], "r-", lw=1.2, label="trajectory")
        (raw_robot,) = ax_raw.plot([], [], "o", color="tab:blue", ms=7, label="robot (Rx)")
        ax_raw.set_title("SLAM map + CSI")
        ax_raw.legend(loc="upper right")
        status = fig.suptitle("Waiting...")
        banner = line_p = fill_on = fill_truth = None
        if presence:
            banner = ax_raw.text(0.02, 0.97, "", transform=ax_raw.transAxes, va="top",
                                  fontsize=11, fontweight="bold", color="white",
                                  bbox=dict(facecolor="gray", alpha=0.9, pad=4))
            (line_p,) = ax_prob.plot([], [], lw=1.3, color="tab:blue", label="P(person)")
            ax_prob.axhline(presence.detector.threshold, ls="--", color="gray", lw=0.8)
            ax_prob.set_xlim(-60, 0); ax_prob.set_ylim(-0.05, 1.05)
            ax_prob.set_xlabel("seconds ago"); ax_prob.set_ylabel("P(person)")
            ax_prob.set_title("CSI detector")
            ax_prob.legend(loc="upper left", fontsize=7)
        fig.tight_layout()

    source.start()
    if presence: presence.start()
    mt = presence.multitarget if presence else None

    tx_dot = line_tx_rx = None
    if gui and mt is not None and mt.tx_xy_world is not None:
        tx_x, tx_y = mt.tx_xy_world
        tx_px, tx_py = slam.mm_to_pixel(tx_x*1000.0, tx_y*1000.0)
        tx_dot, = ax_raw.plot(tx_px, tx_py, "^", color="magenta", ms=10,
                               markeredgecolor="black", label="Tx", zorder=6)
        line_tx_rx, = ax_raw.plot([], [], "--", color="white", alpha=0.5, lw=2, zorder=4)
        ax_raw.legend(loc="upper right")

    n, t_draw, last_windows = 0, 0.0, 0
    try:
        while True:
            if gui and fig is not None and not plt.fignum_exists(fig.number): break
            if max_scans and n >= max_scans: break
            scan = source.get(timeout=1.0)
            if scan is None:
                if getattr(source, "exhausted", False): break
                time.sleep(0.005) # YIELD TO OS
                continue
            if recorder: recorder.add(scan)
            pose = slam.update(scan); n += 1
            if pose is None: 
                time.sleep(0.005) # YIELD TO OS
                continue

            if presence:
                presence.on_scan(pose, scan.t)
                if n % 10 == 0: presence.update_grid(slam.occupancy_grid())

            st = None
            if presence:
                st = presence.tracker.snapshot()
                x_m, y_m = pose.x_mm/1000.0, pose.y_mm/1000.0
                for ev in presence.tracker.pop_events():
                    event_rows.append([f"{ev.t:.3f}", ev.kind, f"{ev.prob:.3f}",
                                        f"{x_m:.3f}", f"{y_m:.3f}", f"{pose.theta_deg:.1f}",
                                        "" if ev.truth is None else TRUTH_NAMES.get(ev.truth, ev.truth)])
                if st.windows != last_windows:
                    last_windows = st.windows
                    trace_rows.append([f"{st.t:.3f}", f"{st.prob:.4f}", int(st.present),
                                        int(st.paused), "" if st.truth is None else st.truth,
                                        f"{x_m:.3f}", f"{y_m:.3f}", f"{pose.theta_deg:.1f}"])

            tracks = []
            st_raw_prob = float(st.prob) if (st is not None and not np.isnan(st.prob)) else 0.0
            
            if mt is not None and st is not None:
                presence_on = bool(st.present) and not st.paused
                det_ok = (not st.paused) and not np.isnan(st.prob)
                tracks = mt.on_scan(slam, pose, scan.t, presence_on,
                                    det_prob=float(st.prob) if det_ok else None,
                                    det_thr=getattr(presence.detector, "threshold", None))

                # Override st.prob / st.present with the FUSED decision, so the banner
                # and prob graph reflect what the fused pipeline actually decided.
                # NOTE: `presence` lives on mt.loc (the MultiTargetLocalizer), not on mt.
                if mt.loc.presence:
                    fused_m = float(mt.loc.presence.get("margin", 0.0))
                    st.prob = float(1.0 / (1.0 + np.exp(-fused_m)))
                    st.present = bool(mt.loc.presence.get("present", st.present))

                rx_m, ry_m = pose.x_mm/1000.0, pose.y_mm/1000.0
                for tk in tracks:
                    d = float(np.hypot(tk["x"]-rx_m, tk["y"]-ry_m))
                    human_rows.append([f"{scan.t:.3f}", tk["id"], f"{tk['x']:.3f}", f"{tk['y']:.3f}",
                                        f"{d:.3f}", int(presence_on), tk.get("link_status","?"),
                                        f"{tk.get('dist_to_link',-1):.2f}"])

            if not gui and n % 10 == 0:
                if mt is not None and mt.loc.presence:
                    print(f"  [fusion] det={st_raw_prob:.2f}  p_loc={mt.loc.presence.get('p_loc', 0):.2f}"
                          f"  margin={mt.loc.presence.get('margin', 0):.2f}  "
                          f"mode={mt.loc.presence.get('mode', '?')}  present={mt.loc.presence.get('present')}")
                msg = f"[slam] scan {n}: pose=({pose.x_mm/1000:.1f},{pose.y_mm/1000:.1f})"
                if st is not None: msg += f" | human={'YES' if st.present else 'no'} p={st.prob:.2f}"
                if tracks:
                    for tk in tracks: msg += f" | H{tk['id']} {tk.get('link_status')}"
                print(msg)

            now = time.time()
            if gui and now - t_draw >= 1.0/max(cfg.display_fps, 0.1):
                t_draw = now
                raw = slam.raw_map(copy=False)
                rx, ry = slam.mm_to_pixel(pose.x_mm, pose.y_mm)
                r0, r1 = max(int(ry-view_half), 0), min(int(ry+view_half)+1, p)
                c0, c1 = max(int(rx-view_half), 0), min(int(rx+view_half)+1, p)
                if r1 > r0 and c1 > c0:
                    raw_im.set_data(raw[r0:r1, c0:c1])
                    raw_im.set_extent((c0-0.5, c1-0.5, r1-0.5, r0-0.5))
                traj = np.asarray(slam.trajectory, dtype=float)
                if traj.size: raw_traj.set_data(traj[:,0]*px_per_mm, traj[:,1]*px_per_mm)
                raw_robot.set_data([rx], [ry])
                ax_raw.set_xlim(rx-view_half, rx+view_half)
                ax_raw.set_ylim(ry+view_half, ry-view_half)

                if mt is not None and mt.tx_xy_world is not None and line_tx_rx is not None:
                    tx_x, tx_y = mt.tx_xy_world
                    tx_px, tx_py = slam.mm_to_pixel(tx_x*1000.0, tx_y*1000.0)
                    line_tx_rx.set_data([rx, tx_px], [ry, tx_py])

                alive = {tk["id"] for tk in tracks}
                for tid in list(track_artists.keys()):
                    if tid not in alive:
                        for art in track_artists[tid]:
                            try: art.remove()
                            except: pass
                        del track_artists[tid]

                rx_m, ry_m = pose.x_mm/1000.0, pose.y_mm/1000.0
                for tk in tracks:
                    px, py = slam.mm_to_pixel(tk["x"]*1000.0, tk["y"]*1000.0)
                    d = float(np.hypot(tk["x"]-rx_m, tk["y"]-ry_m))
                    ss = tk.get("link_status", "")
                    col = "red" if "NLoS" in ss else "tab:orange"
                    lcol = "red" if "NLoS" in ss else "lime"
                    if tk["id"] in track_artists:
                        mk, lbl, ln = track_artists[tk["id"]]
                        mk.set_data([px], [py]); mk.set_color(col)
                        lbl.set_position((px+8, py+8))
                        lbl.set_text(f"H{tk['id']}\n{d:.1f}m\n{ss}")
                        ln.set_data([rx, px], [ry, py]); ln.set_color(lcol)
                    else:
                        mk, = ax_raw.plot([px], [py], "o", color=col, ms=10,
                                           markeredgecolor="black", markeredgewidth=1.5, zorder=5)
                        lbl = ax_raw.text(px+8, py+8, f"H{tk['id']}\n{d:.1f}m\n{ss}",
                                           fontsize=8, fontweight="bold", color=col,
                                           bbox=dict(facecolor="white", alpha=0.85, pad=2), zorder=6)
                        ln, = ax_raw.plot([rx, px], [ry, py], "-", color=lcol, lw=2, alpha=0.8, zorder=4)
                        track_artists[tk["id"]] = [mk, lbl, ln]

                status.set_text(f"SLAM | scan {n} | pose ({rx_m:.2f},{ry_m:.2f})m")

                if presence and st is not None:
                    cb = {"on": "tab:red", "off": "tab:green", "pause": "gray"}
                    if st.paused: txt, c = "PAUSED", cb["pause"]
                    elif np.isnan(st.prob): txt, c = "warming up...", cb["pause"]
                    elif st.present: txt, c = f"HUMAN p={st.prob:.2f}", cb["on"]
                    else: txt, c = f"no human p={st.prob:.2f}", cb["off"]
                    
                    if mt is not None and mt.loc.presence:
                        txt += (f"\np_loc={mt.loc.presence.get('p_loc', 0):.2f}"
                                f"  det={st_raw_prob:.2f}"
                                f"  mode={mt.loc.presence.get('mode', '?')}")
                                
                    if st.truth is not None: txt += f"\ntruth: {TRUTH_NAMES.get(st.truth, st.truth)}"
                    txt += f"\nmode={presence._mode}"
                    if presence._mode == "simulated":
                        txt += f" attn={presence._last_attn:.2f}"
                        if not presence._spawned:
                            txt += "\n(waiting for first packet)"
                    banner.set_text(txt)
                    banner.get_bbox_patch().set_facecolor(c)
                    raw_robot.set_color(cb["on"] if st.present and not st.paused else "tab:blue")
                    t_arr, p_arr, on_arr, truth_arr = presence.tracker.trace_arrays()
                    if len(t_arr):
                        xs = t_arr - time.time()
                        line_p.set_data(xs, p_arr)
                        for art in (fill_on, fill_truth):
                            if art is not None: art.remove()
                        fill_on = ax_prob.fill_between(xs, 0, 1, where=on_arr, color="tab:red",
                                                        alpha=0.18, step="post")
                        fill_truth = ax_prob.fill_between(xs, 0, 1, where=truth_arr > 0,
                                                            facecolor="none", edgecolor="black",
                                                            hatch="//", alpha=0.35, step="post", linewidth=0)
                
                # CRITICAL FIX: Yield to the OS and flush the event queue
                fig.canvas.flush_events()
                plt.pause(0.01) # Increased from 0.001 to 0.01
    except KeyboardInterrupt:
        print("\n[slam] stopped")
    finally:
        source.stop()
        if presence: presence.stop()
        os.makedirs(out_dir, exist_ok=True)
        if recorder: recorder.save(record_path)
        if gui and fig is not None and save_png: fig.savefig(save_png, dpi=110)
        if presence:
            _write_csv(os.path.join(out_dir, "presence_events.csv"),
                       ["t", "event", "prob", "rx", "ry", "heading", "truth"], event_rows)
            _write_csv(os.path.join(out_dir, "presence_trace.csv"),
                       ["t", "prob", "present", "paused", "truth", "rx", "ry", "heading"], trace_rows)
        if mt is not None:
            _write_csv(os.path.join(out_dir, "human_tracks.csv"),
                       ["t", "track_id", "x_m", "y_m", "dist_m", "presence_on",
                        "link_status", "dist_to_link"], human_rows)
        if n:
            np.save(os.path.join(out_dir, "map_raw.npy"), slam.raw_map())
            np.save(os.path.join(out_dir, "trajectory_mm.npy"), np.asarray(slam.trajectory, dtype=np.float32))

def _load_bg_from_disk(csi_root, script, models_dir=None):
    _add_models_to_path(models_dir)
    
    from models.train_localization import load_calibration
    from models.csi_datasets import find_sequences, load_sequence

    if not script:
        return load_calibration(csi_root, day=1, seconds=10)
    first = script[0]
    if "/" in first:
        prefix, name = first.split("/", 1)
        day = int(prefix[1:]) if prefix.startswith("d") and prefix[1:].isdigit() else 1
        
        if name.startswith("b"):
            seqs = {s.name: s for s in find_sequences(csi_root)}
            if first in seqs:
                s = seqs[first]
                if s.amp is None: load_sequence(s)
                return s.amp[:1000].mean(0)
        
        return load_calibration(csi_root, day=day, seconds=10)
    return load_calibration(csi_root, day=1, seconds=10)

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--port", default="COM3"); p.add_argument("--baud", type=int, default=115200)
    p.add_argument("--replay"); p.add_argument("--speed", type=float, default=1.0)
    p.add_argument("--record"); p.add_argument("--out", default="slam_out")
    p.add_argument("--no-gui", action="store_true"); p.add_argument("--save-final-png")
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
    g = p.add_argument_group("presence (CSI)")
    g.add_argument("--human-ckpt"); g.add_argument("--csi-replay")
    g.add_argument("--csi-script"); g.add_argument("--csi-seconds", type=float)
    g.add_argument("--csi-speed", type=float, default=1.0); g.add_argument("--csi-serial")
    g.add_argument("--csi-baud", type=int, default=921600)
    g.add_argument("--presence-hop", type=int, default=25)
    g.add_argument("--presence-smooth", type=int, default=3)
    g.add_argument("--presence-threshold", type=float)
    g.add_argument("--confirm-on", type=int, default=2); g.add_argument("--confirm-off", type=int, default=10)
    g.add_argument("--gate-motion", type=float, default=0.0); g.add_argument("--models-dir")
    h = p.add_argument_group("localization")
    h.add_argument("--multitarget-ckpt"); h.add_argument("--tx-pos", metavar="X,Y", default=None)
    h.add_argument("--multitarget-thr", type=float, default=0.4)
    h.add_argument("--simulate-human", action="store_true")
    h.add_argument("--fixed-room", metavar="X,Y")
    args = p.parse_args()

    cfg = SlamConfig(port=args.port, baudrate=args.baud, map_size_pixels=args.map_pixels,
                     map_size_meters=args.map_meters, grid_size=args.grid,
                     min_samples=args.min_samples, flip_angles=args.flip_angles,
                     occupied_below=args.occupied_below, free_above=args.free_above,
                     display_fps=args.display_fps, view_meters=args.view_meters)

    fixed_room = tuple(float(v) for v in args.fixed_room.split(",")) if args.fixed_room else None
    script = args.csi_script.split(",") if args.csi_script else None

    bg = None
    if args.csi_replay and script:
        bg = _load_bg_from_disk(args.csi_replay, script, args.models_dir)
        print(f"[startup] bg pre-loaded from disk (mean={bg.mean():.1f})")

    mt = None
    if args.multitarget_ckpt:
        tx = tuple(float(v) for v in args.tx_pos.split(",")) \
             if args.tx_pos else (cfg.map_size_meters/2.0 + 5.0, cfg.map_size_meters/2.0)
        mt = MultiTargetRuntime(args.multitarget_ckpt, cfg, tx_xy=tx, bg=bg,
                                 det_thr=args.multitarget_thr, models_dir=args.models_dir,
                                 simulate_human=args.simulate_human, fixed_room=fixed_room)

    presence = None
    if args.human_ckpt or args.multitarget_ckpt:
        presence = PresenceRuntime(PresenceConfig(
            detector=args.human_ckpt or "variance", csi_root=args.csi_replay,
            csi_script=script, csi_seconds=args.csi_seconds, csi_speed=args.csi_speed,
            csi_serial=args.csi_serial, csi_baud=args.csi_baud,
            hop=args.presence_hop, smooth=args.presence_smooth,
            threshold=args.presence_threshold, confirm_on=args.confirm_on,
            confirm_off=args.confirm_off, gate_speed_mps=args.gate_motion,
            models_dir=args.models_dir), cfg, multitarget=mt)

    source = ReplayScanSource(args.replay, args.speed) \
             if args.replay else RPLidarScanSource(cfg.port, cfg.baudrate)
    run(cfg, source, args.record, args.out, gui=not args.no_gui,
        presence=presence, save_png=args.save_final_png, max_scans=args.max_scans)

if __name__ == "__main__":
    main()