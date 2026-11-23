"""Simulation core for the drivable robot-Rx simulator (the window is slam/robot_rx_pygame.py).

One fixed ESP32 Tx on a wall, one ESP32 Rx on the robot (0.8 m mast), a person walking on their own,
on an S3DIS floor plan.

    python slam/robot_rx_pygame.py          # start the simulator (this file is the engine behind it)

Sensing:
* LiDAR (5.5 Hz) -> scan-matching SLAM with wheel odometry -> person detection (LoS), always.
* CSI streams continuously whenever the robot is still: a separate worker process ray-traces the
  Tx -> robot-Rx channel 0.5 s at a time with Sionna; the models decide every 0.25 s on the latest
  4 s (3DO network + multi-room detector + fusion filter + motion check). Ray tracing is slower than
  real time, so the simulated clock follows the CSI stream while the robot is still.
  While the robot drives there is no CSI reading: a receiver that moves cannot be compared with an
  empty reference (measured: its own motion leaves 13x the noise floor, the person is invisible).
* Occlusion tracker: where the person can be, given where LiDAR last saw them and everything LiDAR
  currently sees as empty. While CSI senses a person, that is where the NLoS person is reported.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "slam"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from scan_matching_slam import ScanMatchingSlam  # noqa: E402
from robot_rx_slam import (HISTORY, HOP, CSI_MOTION_GATE, HOLD_S, HOLD_SPREAD_M, LOCAL_CELL,  # noqa: E402
                           OcclusionTracker, person_clusters, scaled)
from simulation import s3dis_robot_mission as sim  # noqa: E402

SCAN_DT = 1.0 / sim.SCAN_HZ
SPEED, TURN = 0.4, np.radians(40)          # m/s, rad/s
SEG = 50                                   # packets per ray-trace (0.5 s), as in the training data
STILL_S = 0.4                              # seconds without driving keys before CSI streaming starts


class PlanMap:
    """The floor plan as the robot's prior map (stands in for the map of an empty mapping run)."""

    def __init__(self, win):
        from scipy import ndimage

        self.win = win
        self.dist = ndimage.distance_transform_edt(~win.occ) * win.res

    def _rc(self, xy):
        r, c = self.win.to_cell(np.atleast_2d(xy))
        return np.clip(r, 0, self.win.occ.shape[0] - 1), np.clip(c, 0, self.win.occ.shape[1] - 1)

    def occupied(self, xy):
        return self.win.occupied(np.atleast_2d(xy))

    def clearance(self, xy):
        r, c = self._rc(xy)
        return self.dist[r, c]

    def known_free(self, xy):
        r, c = self._rc(xy)
        return self.win.floor[r, c] & ~self.win.occ[r, c]

    def visible(self, origin, points, step=0.05, max_range=10.0):
        points = np.atleast_2d(points)
        d = np.linalg.norm(points - origin, axis=1)
        out = np.zeros(len(points), bool)
        near = d <= max_range
        if not near.any():
            return out
        pts, dd = points[near], d[near]
        t = np.arange(step, dd.max(), step)
        ray = origin + (pts - origin)[:, None, :] * (t[None, :, None] / dd[:, None, None])
        valid = t[None, :] < (dd[:, None] - 0.3)
        blocked = (self.occupied(ray.reshape(-1, 2)).reshape(valid.shape) & valid).any(1)
        out[np.flatnonzero(near)] = ~blocked
        return out


# --------------------------------------------------------------------------- CSI worker process
def csi_worker(conn, area, window, tx, rays, depth, person):
    """Owns the Sionna scene. Protocol:
    in : ("start", spot_xy, k0, present) | ("stop",) | ("present", bool) | None (exit)
    out: ("ready",) | ("empty", [800, 52]) | ("seg", [50, 52]) | ("error", text)"""
    import warnings

    warnings.filterwarnings("ignore")
    from simulation.robot_testing import sionna_robot_experiment as rt

    win = sim.load_window(area, tuple(window))
    tmp = TemporaryDirectory(prefix="interactive_rt_", dir=str(ROOT / "datasets"))
    walls, furniture = sim.scene_boxes(win)
    scene, movers = sim.build_scene(rt, Path(tmp.name), win, walls, furniture, with_human=True)
    scene.add(rt.Transmitter(name="tx", position=[float(v) for v in tx]))
    rx = rt.Receiver(name="rx", position=[float(tx[0]) + 1.0, float(tx[1]), sim.RX_HEIGHT])
    scene.add(rx)
    robot, zr = movers["robot"]
    body, zh = movers["human"]
    solver = rt.PathSolver(deterministic=True)
    freqs = rt.subcarrier_frequencies(sim.SUBCARRIERS, sim.SPACING_HZ)
    rng = np.random.default_rng(0)

    def trace(steps):
        paths = solver(scene=scene, max_depth=depth, samples_per_src=rays, los=True, specular_reflection=True,
                       diffuse_reflection=False, refraction=True, seed=1)
        cfr = paths.cfr(frequencies=freqs, sampling_frequency=sim.FS, num_time_steps=steps, out_type="numpy")
        return np.abs(cfr[0, 0, 0, 0]).astype(np.float32)

    trace(1)                                                  # compile once
    conn.send(("ready",))
    pending = None
    while True:
        try:
            msg = pending if pending is not None else conn.recv()
        except (EOFError, OSError):
            return
        pending = None
        if msg is None:
            return
        if msg[0] != "start":
            continue
        _, spot, k, present = msg
        try:
            robot.position = [float(spot[0]), float(spot[1]), zr]
            rx.position = [float(spot[0]), float(spot[1]), sim.RX_HEIGHT]
            body.position = [0.0, 0.0, -50.0]
            empty = np.repeat(trace(1), 800, axis=0)              # the empty reference at this spot
            noise = 0.02 * float(empty.mean())
            conn.send(("empty", np.abs(empty + rng.normal(0, noise, empty.shape)).astype(np.float32)))
            while True:                                       # stream until told to stop
                command = None
                while conn.poll():
                    m = conn.recv()
                    if m is None:
                        return
                    if m[0] == "present":
                        present = bool(m[1])
                    elif m[0] in ("stop", "start"):
                        command = m
                        break
                if command is not None:
                    pending = command if command[0] == "start" else None
                    break
                h = person[k % len(person)]
                v = (person[(k + 10) % len(person)] - h) / 0.1
                if present:
                    body.position = [float(h[0]), float(h[1]), zh]
                    body.velocity = [float(v[0]), float(v[1]), 0.0]
                else:
                    body.position = [0.0, 0.0, -50.0]
                seg = trace(SEG)
                conn.send(("seg", np.abs(seg + rng.normal(0, noise, seg.shape)).astype(np.float32)))
                k += SEG
        except (EOFError, OSError):
            return
        except Exception as error:                            # report, keep serving
            conn.send(("error", repr(error)))


# --------------------------------------------------------------------------- simulator (no GUI)
class Simulator:
    def __init__(self, args, status=print):
        import multiprocessing as mp

        from models.domain_presence import DomainPresence
        from models.room_calibration import calibration_motion
        from models.train_presence_3do import SupervisedPresenceModel
        from models.transfer_room_detector import PresenceFilter

        self._DP, self._SP, self._PF, self._motion = DomainPresence, SupervisedPresenceModel, PresenceFilter, calibration_motion
        self.args = args
        status("Loading the building ...")
        self.win = sim.load_window(args.area, tuple(args.window))
        self.plan = PlanMap(self.win)
        free = sim.largest_component(sim.plan_grid(self.win, 0.15))
        cells = np.argwhere(free)
        xy = sim.cell_xy(self.win, cells)
        self.tx = np.r_[xy[np.argmin(np.linalg.norm(xy - np.asarray(args.tx, float), axis=1))], sim.TX_HEIGHT]
        robot_free = sim.largest_component(sim.plan_grid(self.win, 0.20))
        rc = np.argwhere(robot_free)
        self.pose = np.array([*sim.cell_xy(self.win, rc[np.argmin(np.linalg.norm(rc - rc.mean(0), axis=1))]), 0.0])
        self._origin = self.pose.copy()                       # the SLAM frame starts here
        status("Generating the person's walk ...")
        self.person = sim.human_walk(self.win, 1800, args.seed)
        self.present, self.t = True, 0.0
        self.slam = ScanMatchingSlam()
        self.rng = np.random.default_rng(args.seed)
        self.ckpt = Path(args.checkpoints)
        xs = np.arange(self.win.origin[0] + LOCAL_CELL / 2, self.win.origin[0] + self.win.size[0], LOCAL_CELL)
        ys = np.arange(self.win.origin[1] + LOCAL_CELL / 2, self.win.origin[1] + self.win.size[1], LOCAL_CELL)
        self.cells = np.column_stack([np.repeat(xs, len(ys)), np.tile(ys, len(xs))])
        free_cells = self.plan.known_free(self.cells) & (self.plan.clearance(self.cells) > 0.15)
        self.tracker = OcclusionTracker(self.cells, (len(xs), len(ys)), free_cells)
        self.lidar_track, self.last_seen, self.last_drive = [], -1e9, time.perf_counter()
        self._vis_at, self._visible = None, None
        self.csi = dict(state="starting", b=None, motion=None, p3=None, det=None, person=False, history=[])
        self.conn, child = mp.Pipe()
        self.worker = mp.Process(target=csi_worker, daemon=True,
                                 args=(child, args.area, list(args.window), self.tx.tolist(), args.rays, args.depth,
                                       self.person))
        self.worker.start()
        self.keys = set()
        self.step(0.0)

    # ---------------- frames: SLAM starts at the robot's first pose; the Tx is registered in the map frame
    def slam_to_map(self, xy):
        x0, y0, h0 = self._origin
        c, s = np.cos(h0), np.sin(h0)
        xy = np.atleast_2d(xy)
        return np.column_stack([x0 + c * xy[:, 0] - s * xy[:, 1], y0 + s * xy[:, 0] + c * xy[:, 1]])

    def map_to_slam(self, xy):
        x0, y0, h0 = self._origin
        c, s = np.cos(h0), np.sin(h0)
        d = np.atleast_2d(xy) - [x0, y0]
        return np.column_stack([c * d[:, 0] + s * d[:, 1], -s * d[:, 0] + c * d[:, 1]])

    # ---------------- CSI stream
    def set_present(self, present):
        self.present = present
        if self.csi["state"] == "streaming":
            self.conn.send(("present", present))

    def _start_stream(self):
        self.csi.update(state="streaming", spot=self.pose[:2].copy(), t0=self.t, packets=0, buffer=[], queue=[],
                        models=None, done=0, b=None, motion=None, person=False)
        self.conn.send(("start", self.pose[:2].copy(), int(self.t * sim.FS), self.present))

    def _stop_stream(self):
        if self.csi["state"] == "streaming":
            self.conn.send(("stop",))
        self.csi.update(state="idle", b=None, motion=None, person=False)

    def _poll_worker(self):
        if self.csi["state"] in ("starting", "streaming") and not self.worker.is_alive():
            self.csi.update(state="error", error="CSI worker stopped (see terminal); LiDAR keeps working")
            return
        while self.conn.poll():
            msg = self.conn.recv()
            kind = msg[0]
            if kind == "ready":
                self.csi["state"] = "idle"
            elif kind == "error":
                self.csi.update(state="error", error=msg[1])
            elif self.csi["state"] != "streaming":
                continue                                      # stale data from a stopped stream
            elif kind == "empty":
                empty = msg[1]
                self.csi["models"] = (self._SP(self.ckpt / "3do_presence.pt", empty_packets=empty),
                                      self._DP(self.ckpt / "domain_presence_erm.pt", empty), self._PF())
            elif kind == "seg":
                self.csi["queue"].append(msg[1])              # consumed when the simulated clock reaches it

    def _add_segment(self, seg):
        c = self.csi
        c["buffer"].append(seg)
        c["packets"] += len(seg)
        data = np.concatenate(c["buffer"])[-(HISTORY + 4 * SEG):]
        c["buffer"] = [data]
        p3, det, filt = c["models"]
        start = c["packets"] - len(data)
        for end in range(max(HISTORY, c["done"] + HOP), c["packets"] + 1, HOP):
            w = data[end - start - HISTORY:end - start]
            q1 = float(p3.predict_histories(w[None])[0][0])
            q2 = float(det.predict_history(w))
            b = filt.update([q1, q2], [float(p3.threshold), det.threshold])
            m = self._motion(w)
            c.update(b=b, motion=m, p3=scaled(q1, p3.threshold), det=scaled(q2, det.threshold),
                     person=b >= 0.5 and m > CSI_MOTION_GATE, done=end)
            c["history"].append((c["t0"] + end / sim.FS, b if m > CSI_MOTION_GATE else min(b, 0.49)))
        c["history"] = c["history"][-400:]

    # ---------------- one simulation step
    def step(self, dt):
        self._poll_worker()
        driving = bool(self.keys & {"w", "s", "a", "d"})
        if driving:
            self.last_drive = time.perf_counter()
            self._stop_stream()
        elif self.csi["state"] == "idle" and time.perf_counter() - self.last_drive > STILL_S:
            self._start_stream()
        streaming = self.csi["state"] == "streaming"
        if streaming:
            # Real-time pacing: the clock advances with wall time, but never past the CSI received so far
            # (if ray tracing falls behind, the clock waits for it).
            c = self.csi
            available = c["t0"] + (c["packets"] + SEG * len(c["queue"])) / sim.FS
            dt = max(0.0, min(available, self.t + dt) - self.t)
            target = self.t + dt
            while c["queue"] and c["models"] is not None and c["t0"] + (c["packets"] + SEG) / sim.FS <= target + 1e-9:
                self._add_segment(c["queue"].pop(0))
            if dt < SCAN_DT * 0.5 and hasattr(self, "out"):
                return self.out
        v = SPEED * (("w" in self.keys) - ("s" in self.keys))
        w = TURN * (("a" in self.keys) - ("d" in self.keys))
        old = self.pose.copy()
        self.t += dt
        self.pose[2] = (self.pose[2] + w * dt + np.pi) % (2 * np.pi) - np.pi
        nxt = self.pose[:2] + v * dt * np.array([np.cos(self.pose[2]), np.sin(self.pose[2])])
        if self.plan.clearance(nxt)[0] > 0.22:
            self.pose[:2] = nxt
        person = self.person[int(self.t * sim.FS) % len(self.person)]
        angles, dists = sim.lidar_scan(self.win, self.pose, person if self.present else None, rng=self.rng)
        dturn = (self.pose[2] - old[2] + np.pi) % (2 * np.pi) - np.pi
        odom = (np.linalg.norm(self.pose[:2] - old[:2]) * 1000 * (1 + self.rng.normal(0, 0.02)),
                np.degrees(dturn) + self.rng.normal(0, 0.05))
        spose = self.slam.update(angles, dists, odom)
        robot = self.slam_to_map(spose[:2])[0]
        heading = spose[2] + self._origin[2]
        pts, rng_m = self.slam.scan_points(spose, angles, dists)
        pts = self.slam_to_map(pts)
        people = person_clusters(pts, rng_m, self.plan, robot)
        self.lidar_track = (self.lidar_track + [min(people, key=lambda p: np.linalg.norm(p - robot)) if people else None])[-3:]
        seen = [p for p in self.lidar_track if p is not None]
        lidar_person = (self.lidar_track[-1] if self.lidar_track[-1] is not None and len(seen) >= 2
                        and np.linalg.norm(seen[-1] - seen[0]) < 1.0 else None)
        if self._vis_at is None or np.linalg.norm(robot - self._vis_at) > 0.05:
            self._visible, self._vis_at = self.plan.visible(robot, self.cells), robot.copy()
        belief = self.tracker.step(max(dt, 1e-3), self._visible, lidar_person)
        if lidar_person is not None:
            self.last_seen = self.t
        mean = belief @ self.cells
        spread = float(np.sqrt(belief @ np.sum((self.cells - mean) ** 2, axis=1)))
        status, source, est = "none", "", None
        if lidar_person is not None:
            status, source, est = "LoS", "LiDAR", lidar_person
        elif streaming and self.csi["person"]:                # CSI senses a person LiDAR cannot see
            status, source, est = "NLoS", "csi", mean
        elif (self.t - self.last_seen) <= HOLD_S and spread <= HOLD_SPREAD_M:
            status, source, est = "NLoS", "tracked", mean
        dist = None if est is None else float(np.linalg.norm(est - robot) if status == "LoS"
                                               else belief @ np.linalg.norm(self.cells - robot, axis=1))
        self.out = dict(robot=robot, heading=heading, pts=pts, status=status, source=source, est=est, dist=dist,
                        spread=spread, person=person, belief=belief, driving=driving)
        return self.out

    def close(self):
        try:
            self.conn.send(None)
        except Exception:
            pass


if __name__ == "__main__":
    print("This is the simulation engine. Start the simulator with:  python slam/robot_rx_pygame.py")
