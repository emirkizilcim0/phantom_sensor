"""Simulation core for the drivable robot-Rx simulator (the window is slam/robot_rx_pygame.py).

One fixed ESP32 Tx on a wall, one ESP32 Rx on the robot (0.8 m mast), a person walking on their own,
on an S3DIS floor plan.

    python slam/robot_rx_pygame.py          # start the simulator (this file is the engine behind it)

Sensing (slam/person_fusion.py, the same models and rules as the mission replay):
* LiDAR (5.5 Hz) -> scan-matching SLAM with wheel odometry. The person appears to the LiDAR as two
  walking legs, and a DR-SPAAM-style network (models/lidar_person_detector.py) finds them -> LoS.
* CSI streams continuously whenever the robot is still. A separate worker process ray-traces the
  Tx -> robot-Rx channel 0.5 s at a time with Sionna. The 3DO network and the multi-room detector
  feed the learned robot-link head, which decides every 0.25 s on the latest 4 s. Ray tracing is
  slower than real time, so the simulated clock follows the CSI stream while the robot is still.
  While the robot drives there is no CSI reading: a receiver that moves cannot be compared with an
  empty reference (measured: its own motion leaves 13x the noise floor, and the person is invisible).
* Decisions, every scan, by two recurrent networks over the map grid: the human presence network
  (nobody / LoS person / NLoS person) and the human localization network (heatmap of where the
  person is, also behind walls). The DR-SPAAM candidates and the CSI head are their inputs.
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
from person_fusion import HISTORY, HOP, PersonFusion, scaled  # noqa: E402  (no torch here: the CSI worker stays light)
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
    in : ("start", spot_xy, k0, present, stop_id) | ("stop",) | ("present", bool) | None
    out: ("ready",) | ("empty", stop_id, [800, 52]) | ("seg", stop_id, [50, 52]) | ("error", text)"""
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
        _, spot, k, present, stop_id = msg
        try:
            robot.position = [float(spot[0]), float(spot[1]), zr]
            rx.position = [float(spot[0]), float(spot[1]), sim.RX_HEIGHT]
            body.position = [0.0, 0.0, -50.0]
            empty = np.repeat(trace(1), 800, axis=0)              # the empty reference at this spot
            noise = 0.02 * float(empty.mean())
            conn.send(("empty", stop_id, np.abs(empty + rng.normal(0, noise, empty.shape)).astype(np.float32)))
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
                conn.send(("seg", stop_id, np.abs(seg + rng.normal(0, noise, seg.shape)).astype(np.float32)))
                k += SEG
        except (EOFError, OSError):
            return
        except Exception as error:                            # report, keep serving
            conn.send(("error", repr(error)))


# --------------------------------------------------------------------------- simulator (no GUI)
class Simulator:
    def __init__(self, args, status=print):
        import multiprocessing as mp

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
        # Gait for the LiDAR legs: walking direction and phase (one cycle per ~1.2 m walked).
        step = np.diff(self.person, axis=0, append=self.person[-1:])
        self.walk_heading = np.arctan2(*np.roll(step, 1, axis=1).T)
        for k in range(1, len(step)):                         # keep the last heading while standing
            if not step[k].any():
                self.walk_heading[k] = self.walk_heading[k - 1]
        self.walk_phase = 2 * np.pi * np.cumsum(np.linalg.norm(step, axis=1)) / 1.2
        self.present, self.t = True, 0.0
        self.slam = ScanMatchingSlam()
        self.rng = np.random.default_rng(args.seed)
        self.device = None                                      # simulated fan / motor / machine (F key)
        status("Loading the models (LiDAR DR-SPAAM, CSI head, presence + localization networks) ...")
        bounds = (*self.win.origin, *(np.asarray(self.win.origin) + self.win.size))
        # Zero prior: the networks know only where the robot starts and where the Tx is (no floor plan).
        self.fusion = PersonFusion(args.checkpoints, self.pose[:2], self.tx[:2])
        self.cells = self.fusion.cells
        self.presence_history = []                              # (t, P(person)) from both decision networks
        self.history = []                                       # every model's output + truth, per scan (plots)
        self.stop_id = 0
        self.last_drive = time.perf_counter()
        self.csi = dict(state="starting", history=[])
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
    def next_device(self):
        """F key: switch a simulated device near the link on, through the kinds, then off again. It changes
        only the Wi-Fi signal (a machine, not a person), as in models/csi_presence_free.py."""
        from models.csi_presence_free import DEVICE_KINDS, make_device

        kinds = (None,) + DEVICE_KINDS
        now = self.device["kind"] if self.device else None
        nxt = kinds[(kinds.index(now) + 1) % len(kinds)]
        self.device = None if nxt is None else make_device(self.rng, nxt)
        if self.device is not None:
            from models.csi_presence_free import FS, device_modulation

            self.device["depth"] = 0.1                      # clearly visible in the signal
            self.device["stream"] = device_modulation(self.device, int(600 * FS))   # 10 min, played in a loop
        return nxt

    def set_present(self, present):
        self.present = present
        if self.csi["state"] == "streaming":
            self.conn.send(("present", present))

    def _start_stream(self):
        self.stop_id += 1
        self.csi.update(state="streaming", t0=self.t, packets=0, buffer=[], queue=[], ready=False, done=0,
                        rx=self.out["robot"].copy())
        self.conn.send(("start", self.pose[:2].copy(), int(self.t * sim.FS), self.present, self.stop_id))

    def _stop_stream(self):
        if self.csi["state"] == "streaming":
            self.conn.send(("stop",))
            self.fusion.csi_stop()
        self.csi.update(state="idle")

    def _poll_worker(self):
        if self.csi["state"] in ("starting", "streaming") and not self.worker.is_alive():
            self.csi.update(state="error", error="CSI worker stopped (see terminal); LiDAR keeps working")
            self.fusion.csi_stop()
            return
        while self.conn.poll():
            msg = self.conn.recv()
            kind = msg[0]
            if kind == "ready":
                self.csi["state"] = "idle"
            elif kind == "error":
                self.csi.update(state="error", error=msg[1])
                self.fusion.csi_stop()
            elif self.csi["state"] != "streaming" or msg[1] != self.stop_id:
                continue                                      # stale data from a stopped stream
            elif kind == "empty":
                # The worker also renders an empty trace (old protocol); the networks do not use it.
                self.fusion.csi_start(self.csi["rx"])
                self.csi["ready"] = True
            elif kind == "seg":
                self.csi["queue"].append(msg[2])              # consumed when the simulated clock reaches it

    def _add_segment(self, seg):
        c = self.csi
        if self.device is not None:                         # continuous device signal, indexed by packet
            d = self.device["stream"]
            seg = np.asarray(seg) * d[(c["packets"] + np.arange(len(seg))) % len(d)]
        c["buffer"].append(seg)
        c["packets"] += len(seg)
        data = np.concatenate(c["buffer"])[-(HISTORY + 4 * SEG):]
        c["buffer"] = [data]
        start = c["packets"] - len(data)
        for end in range(max(HISTORY, c["done"] + HOP), c["packets"] + 1, HOP):
            t_end = c["t0"] + end / sim.FS
            score = self.fusion.csi_window(t_end, data[end - start - HISTORY:end - start])
            c["done"] = end
            c["history"].append((t_end, score))
        c["history"] = c["history"][-400:]

    def csi_view(self):
        """What the panel shows about CSI: state, the head's score and the two base models."""
        f = self.fusion.csi
        return dict(state=self.csi["state"], error=self.csi.get("error"), packets=self.csi.get("packets", 0),
                    score=None if f is None else f["score"], person=bool(f and f["person"]),
                    bands=None if f is None else f.get("bands"),

                    threshold=self.fusion.csi_net.threshold)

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
            while c["queue"] and c["ready"] and c["t0"] + (c["packets"] + SEG) / sim.FS <= target + 1e-9:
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
        k = int(self.t * sim.FS) % len(self.person)
        person = self.person[k]
        legs = [(c, r, 0) for c, r in sim.leg_circles(person, self.walk_heading[k], self.walk_phase[k])]
        angles, dists, hits = sim.lidar_scan(self.win, self.pose, bodies=legs if self.present else None, rng=self.rng,
                                             return_hits=True)
        # Ground truth as in training: LoS = at least one LiDAR beam hits the person (within 10 m).
        true_dist = float(np.linalg.norm(person - self.pose[:2]))
        visible = self.present and bool((hits == 0).any()) and true_dist <= 10.0
        truth = "none" if not self.present else ("LoS" if visible else "NLoS")
        dturn = (self.pose[2] - old[2] + np.pi) % (2 * np.pi) - np.pi
        odom = (np.sign(v) * np.linalg.norm(self.pose[:2] - old[:2]) * 1000 * (1 + self.rng.normal(0, 0.02)),
                np.degrees(dturn) + self.rng.normal(0, 0.05))
        spose = self.slam.update(angles, dists, odom)
        robot = self.slam_to_map(spose[:2])[0]
        heading = spose[2] + self._origin[2]
        pts, _ = self.slam.scan_points(spose, angles, dists)
        pts = self.slam_to_map(pts)
        self.fusion.scan(self.t, dt, angles, dists, robot, heading, driving)
        rep = self.fusion.report(self.t, robot)
        self.out = dict(robot=robot, heading=heading, pts=pts, person=person, driving=driving,
                        lidar_score=self.fusion.detection_score, belief=self.fusion.belief, truth=truth,
                        true_dist=true_dist if self.present else None, **rep)
        f = self.fusion.csi
        self.history = (self.history + [dict(
            t=self.t, vote=float(rep["p_person"]), presence=float(rep["p_presence_net"]),
            localization=float(rep["p_localization_net"]), visible=float(rep["p_visible"]),
            lidar=float(self.fusion.detection_score or 0.0),
            wifi=None if f is None or f["score"] is None else float(f["score"]),
            status=rep["status"], dist=rep["dist"], truth=truth, true_dist=true_dist if self.present else None)])[-600:]
        # Rescaled so 0.5 is the presence network's report threshold (as the other curves).
        p_person = scaled(float(rep['p_person']), self.fusion.threshold)
        self.presence_history = (self.presence_history + [(self.t, p_person)])[-400:]
        return self.out

    def close(self):
        try:
            self.conn.send(None)
        except Exception:
            pass


if __name__ == "__main__":
    print("This is the simulation engine. Start the simulator with:  python slam/robot_rx_pygame.py")
