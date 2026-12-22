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
from simulation import lidar_conditions as lc  # noqa: E402

SCAN_DT = 1.0 / sim.SCAN_HZ
CONDITIONS = ("clear", "fog_light", "smoke_medium", "smoke_dense", "stress")   # C key cycles them
COND_WORD = dict(clear="clear air", fog_light="light fog (visibility 15 m)", smoke_medium="smoke (visibility 5 m)",
                 smoke_dense="dense smoke (visibility 2 m)", stress="glass, mirrors, dark surfaces, sun, dirty sensor")
SPEED, TURN = 0.4, np.radians(40)          # m/s, rad/s
SEG = 50                                   # packets per ray-trace (0.5 s), as in the training data
# Listening pauses (12 Dec): the robot drives as in every training mission, stopping to let the Wi-Fi listen.
LISTEN_EVERY_M = 2.5                       # metres driven between listening stops (training: --sense-every 2.5)
LISTEN_PACKETS = 600                       # a stop is complete after 6 s of CSI: the 4 s window + 8 decisions
UNCONFIRMED_S = 8.0                        # also stop when a reported hidden person has no fresh Wi-Fi for this long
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
def csi_worker(conn, area, window, tx, rays, depth, people, *, packet_schedule=None):
    """Owns the Sionna scene (one body per person; ``people`` = list of walks at 100 Hz). Protocol:
    in : ("start", spot_xy, k0, present, stop_id) | ("stop",) | ("present", mask) | None
         (present / mask: one bool per person, or one bool for everyone)
    out: ("ready",) | ("empty", stop_id, [800, 52]) | ("seg", stop_id, [50, 52]) | ("error", text)"""
    import warnings

    warnings.filterwarnings("ignore")
    from simulation.robot_testing import sionna_robot_experiment as rt

    win = sim.load_window(area, tuple(window))
    # Generated OBJ files are transient. The dataset tree may be read-only.
    tmp = TemporaryDirectory(prefix="interactive_rt_")
    walls, furniture = sim.scene_boxes(win)
    if isinstance(people, np.ndarray) and people.ndim == 2:
        people = [people]
    K = len(people)
    scene, movers = sim.build_scene(rt, Path(tmp.name), win, walls, furniture, with_human=K)
    scene.add(rt.Transmitter(name="tx", position=[float(v) for v in tx]))
    rx = rt.Receiver(name="rx", position=[float(tx[0]) + 1.0, float(tx[1]), sim.RX_HEIGHT])
    scene.add(rx)
    robot, zr = movers["robot"]
    bodies = [movers[name] for name in sim.human_names(K)]

    def mask(v):
        return [bool(x) for x in v] if np.ndim(v) else [bool(v)] * K

    def hide_all():
        for body, zh in bodies:
            body.position = [0.0, 0.0, -50.0]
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
        _, spot, k, present, stop_id = msg[:5]
        segments = iter(packet_schedule) if packet_schedule is not None else None
        if len(msg)>5:
            for slot,cycle in msg[5].items():
                people[slot]=np.resize(cycle,people[slot].shape)
        present = mask(present)
        try:
            robot.position = [float(spot[0]), float(spot[1]), zr]
            rx.position = [float(spot[0]), float(spot[1]), sim.RX_HEIGHT]
            hide_all()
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
                        present = mask(m[1])
                    elif m[0] in ("stop", "start"):
                        command = m
                        break
                if command is not None:
                    pending = command if command[0] == "start" else None
                    break
                size = SEG if segments is None else next(segments)
                if size < 1:
                    raise ValueError("A segment must contain at least one packet")
                for (body, zh), walk, here in zip(bodies, people, present):
                    h = walk[k % len(walk)]
                    if segments is None:
                        v = (walk[(k + 10) % len(walk)] - h) / 0.1
                    else:
                        # Avoid reading beyond the current listen or into the next walk.
                        step = min(10, size - 1) if size > 1 else -1
                        v = (walk[(k + step) % len(walk)] - h) * (sim.FS / step)
                    if here:
                        body.position = [float(h[0]), float(h[1]), zh]
                        body.velocity = [float(v[0]), float(v[1]), 0.0]
                    else:
                        body.position = [0.0, 0.0, -50.0]
                        body.velocity = [0.0, 0.0, 0.0]
                seg = trace(size)
                payload = ("seg", stop_id, np.abs(seg + rng.normal(0, noise, seg.shape)).astype(np.float32))
                conn.send(payload if segments is None else (*payload, k))
                k += size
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
        scripted = getattr(args, "walks", None)          # demo: ready-made paths (slam/demo_scenario.py)
        self.K = len(scripted) if scripted is not None else max(1, int(getattr(args, "people", 1)))
        status(f"Generating the walks of {self.K} {'person' if self.K == 1 else 'people'} ...")
        self.walks = (list(scripted) if scripted is not None else
                      [sim.human_walk(self.win, 1800, args.seed + 100 * j) for j in range(self.K)])
        self.person = self.walks[0]
        # Gait for the LiDAR legs: walking direction and phase (one cycle per ~1.2 m walked), per person.
        self.gait = []
        for walk in self.walks:
            step = np.diff(walk, axis=0, append=walk[-1:])
            heading = np.arctan2(*np.roll(step, 1, axis=1).T)
            for k in range(1, len(step)):                     # keep the last heading while standing
                if not step[k].any():
                    heading[k] = heading[k - 1]
            self.gait.append((heading, 2 * np.pi * np.cumsum(np.linalg.norm(step, axis=1)) / 1.2))
        self.walk_heading, self.walk_phase = self.gait[0]
        # Who is on the field: P everyone away / back; 0-4 keys (or N) how many; R come-and-go (each person enters
        # and leaves on their own schedule: in the area 25-120 s, away 15-80 s, as in the training missions).
        on_field = getattr(args, "on_field", None)
        self.present, self.t = True, 0.0
        self.active = min(self.K, max(0, int(self.K if on_field is None else on_field)))
        self.come_and_go = bool(getattr(args, "come_and_go", False))
        sched_rng = np.random.default_rng(args.seed + 11)
        self.schedules = (list(args.schedules) if getattr(args, "schedules", None) is not None else
                          [sim.presence_schedule(len(w), sched_rng) for w in self.walks])
        self._sent_mask = None
        self.manual_slots=None
        self.behaviors=['Walk']*self.K
        self.path_edits={}
        self.cond_name = "clear"
        self.cond_rng = np.random.default_rng(args.seed + 5)
        self.surf = lc.Surfaces(self.win, {}, self.cond_rng, people=self.K)
        self.odo_heading = 0.0                                  # wheel-odometry heading (the scan cleaner aligns scans)
        self.slam = ScanMatchingSlam()
        self.rng = np.random.default_rng(args.seed)
        self.device = None                                      # simulated fan / motor / machine (F key)
        self.route, self.plan_info = None, None                 # active sensing: waypoints to the chosen stop
        status("Loading the models (LiDAR DR-SPAAM, CSI head, presence + localization networks) ...")
        bounds = (*self.win.origin, *(np.asarray(self.win.origin) + self.win.size))
        # Zero prior: the networks know only where the robot starts and where the Tx is (no floor plan).
        self.multi = getattr(args, "system", "multi") == "multi" and (Path(args.checkpoints) / "fusion_mp.pt").is_file()
        if self.multi:
            from person_fusion_mp import MultiPersonFusion
            self.fusion = MultiPersonFusion(args.checkpoints, self.pose[:2], self.tx[:2],
                                            csi_checkpoint=getattr(args, "csi", None))
        else:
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
                                       self.walks))
        self.worker.start()
        self.keys = set()
        self.since_listen, self.last_listen_t, self.listen_hint = 0.0, 0.0, False
        self.t5 = None                                          # opt-in Transfer 05 temporal Wi-Fi locator (experimental)
        self.walk_assist = None
        if self.multi and getattr(args, "walk_assist", False) and not getattr(args, "t5_locator", False):
            from models.walk_sensing import HOME
            if all((HOME / name).is_file() for name in ("policy.json", "search.pt", "listen.pt", "interference.pt")):
                from walk_assist import WalkAssist
                try:
                    mode=getattr(args, "search_model", "default")
                    try:
                        self.walk_assist = WalkAssist(self.tx, mode,compare=getattr(args,'compare_search',False))
                    except (OSError,RuntimeError) as exc:
                        status(f"Comparison unavailable ({exc}), using original search")
                        self.walk_assist = WalkAssist(self.tx)
                    status(f"Walking assistance enabled ({self.walk_assist.mode} search regions)")
                except FileNotFoundError as exc:
                    status(f"Search weights missing ({exc.filename}), continuing with the classic tracker")
            else:
                status("Walking checkpoints absent, continuing with the classic tracker")
        if getattr(args, "t5_locator", False):
            status("Loading the Transfer 05 temporal Wi-Fi locator (experimental) ...")
            from t5_locator import T5Locator
            self.t5 = T5Locator(self.tx[:2])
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
    def look(self):
        """G key / active sensing: plan the stop whose Wi-Fi zone checks the uncertain area, then drive there."""
        from active_sensing import plan_stop

        info = plan_stop(self.fusion, self.out["robot"])
        self.plan_info = info
        self.route = [p for p in info["path"]] if info is not None and len(info["path"]) else None
        return info

    def _need_listen(self):
        """Listening pause due: driven 2.5 m since the last complete stop, or a hidden person is reported without
        fresh Wi-Fi for 8 s. A robot-driving rule (when to stand still), not a decision about people."""
        hidden = any(q["status"] == "NLoS" for q in self.out.get("people", []))
        return self.since_listen >= LISTEN_EVERY_M or (hidden and self.t - self.last_listen_t > UNCONFIRMED_S)

    def _autopilot(self):
        """Follow self.route with the robot's own pose estimate (SLAM): turn towards the next waypoint, then go.
        Pauses to listen with the Wi-Fi when due (returns None: the robot stands, CSI streams, then it goes on)."""
        if self._need_listen():
            return None
        robot, heading = self.out["robot"], self.out["heading"]
        while self.route and np.linalg.norm(self.route[0] - robot) < 0.3:
            self.route.pop(0)
        if not self.route:
            self.route = None
            return None
        d = self.route[0] - robot
        err = (np.arctan2(d[1], d[0]) - heading + np.pi) % (2 * np.pi) - np.pi
        w = float(np.clip(2.0 * err, -TURN, TURN))
        v = SPEED if abs(err) < 0.4 else 0.0
        return v, w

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

    def mask(self):
        """Who is in the area now (one bool per person)."""
        k = int(self.t * sim.FS) % len(self.person)
        return [bool(self.present and (j < self.active if self.manual_slots is None else j in self.manual_slots)
                     and (not self.come_and_go or self.schedules[j][k]))
                for j in range(self.K)]

    def scene_changed(self):
        if self.csi['state']=='streaming':
            self._stop_stream()
        if self.walk_assist is not None:
            self.walk_assist.clear_scene()
            # The next inference may arrive after the next display frame.
            out=getattr(self,'out',None)
            if out is not None and out.pop('walk',{}).get('active'):
                out['funnel']=None
        self.last_drive=time.perf_counter()

    def edit_person(self,slot,xy=None,behavior='Still'):
        """Edit simulator truth only. Restart the radio stream before using the edited scene."""
        if not 0<=slot<self.K or getattr(self.args,'demo',False):
            raise ValueError('Person editing unavailable')
        active={i for i,on in enumerate(self.mask()) if on}
        if xy is None:
            active.discard(slot)
        else:
            from scene_editor import make_cycle
            xy=np.asarray(xy,float)
            k=int(self.t*sim.FS)%len(self.person)
            if any(np.linalg.norm(self.walks[i][k]-xy)<.7 for i in active-{slot}):
                raise ValueError('Too close to another person')
            cycle=make_cycle(self,xy,behavior,[self.walks[i] for i in active-{slot}],k)
            cycle=np.roll(cycle,k%len(cycle),axis=0)
            self.path_edits[slot]=cycle
            self.walks[slot]=np.resize(cycle,self.walks[slot].shape)
            step=np.roll(self.walks[slot],-1,axis=0)-self.walks[slot]
            heading=np.arctan2(step[:,1],step[:,0])
            phase=2*np.pi*np.cumsum(np.linalg.norm(step,axis=1))/1.2
            if behavior!='Walk':
                heading.fill(0);phase.fill(0)
            self.gait[slot]=(heading,phase)
            self.person=self.walks[0]
            self.walk_heading,self.walk_phase=self.gait[0]
            self.behaviors[slot]=behavior
            active.add(slot)
        self.present=True
        self.come_and_go=False
        self.manual_slots=active
        self.active=len(active)
        self.scene_changed()

    def _send_mask(self):
        """Tell the radio simulation who is in the area (only when it changed)."""
        m = self.mask()
        if self.csi["state"] == "streaming" and m != self._sent_mask:
            self.conn.send(("present", m))
            self._sent_mask = m

    def set_present(self, present):
        self.present = present
        self._send_mask()

    def next_people(self):
        """N key: 1, 2, ... K people on the field, then 1 again."""
        self.manual_slots=None
        self.active = self.active % self.K + 1
        self._send_mask()
        return self.active

    def set_people(self, n):
        """0-4 keys: exactly n people on the field (0 = nobody; at most the people generated at start)."""
        self.manual_slots=None
        self.active = min(self.K, max(0, int(n)))
        self._send_mask()
        return self.active

    def toggle_come_and_go(self):
        """R key: people enter and leave on their own (random schedule) or stay on the field."""
        self.come_and_go = not self.come_and_go
        self._send_mask()
        return self.come_and_go

    def on_field(self):
        """How many people are on the field right now."""
        return int(sum(self.mask()))

    def set_condition(self, name):
        """Demo: one LiDAR condition by name (as the C key, without cycling)."""
        if name != self.cond_name:
            self.cond_name = name
            self.surf = lc.Surfaces(self.win, lc.TEST_CONDITIONS[name], self.cond_rng, people=self.K)
        return self.cond_name

    def next_condition(self):
        """C key: the LiDAR condition (clear, fog, smoke, dense smoke, stress mix)."""
        self.cond_name = CONDITIONS[(CONDITIONS.index(self.cond_name) + 1) % len(CONDITIONS)]
        self.surf = lc.Surfaces(self.win, lc.TEST_CONDITIONS[self.cond_name], self.cond_rng, people=self.K)
        return self.cond_name

    def _start_stream(self):
        self.stop_id += 1
        self.csi.update(state="streaming", t0=self.t, packets=0, buffer=[], queue=[], ready=False, done=0,
                        rx=self.out["robot"].copy())
        self._sent_mask = self.mask()
        msg=("start", self.pose[:2].copy(), int(self.t * sim.FS), self._sent_mask, self.stop_id)
        self.conn.send(msg+(self.path_edits,) if self.path_edits else msg)
        self.path_edits.clear()
        if self.t5 is not None:                                 # SLAM pose and heading, never the true pose
            self.t5.listen_start(self.stop_id, self.t, self.out["robot"], self.out["heading"])

    def _stop_stream(self):
        if self.walk_assist is not None:
            self.walk_assist.reset()
        if self.csi["state"] == "streaming":
            self.conn.send(("stop",))
            self.fusion.csi_stop()
            if self.t5 is not None:
                self.t5.listen_stop()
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
        if self.t5 is not None:
            self.t5.segment(self.stop_id, seg)
        c["buffer"].append(seg)
        c["packets"] += len(seg)
        data = np.concatenate(c["buffer"])[-(HISTORY + 4 * SEG):]
        if self.walk_assist is not None:
            self.walk_assist.segment(data)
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
        auto = self._autopilot() if self.route and not self.keys and hasattr(self, "out") else None
        driving = bool(self.keys & {"w", "s", "a", "d"}) or auto is not None
        if driving:
            self.last_drive = time.perf_counter()
            self._stop_stream()
        elif (hasattr(self, "out") and self.csi["state"] == "idle"
              and time.perf_counter() - self.last_drive > STILL_S):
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
        if auto is not None:
            v, w = auto
        old = self.pose.copy()
        self.t += dt
        self.pose[2] = (self.pose[2] + w * dt + np.pi) % (2 * np.pi) - np.pi
        nxt = self.pose[:2] + v * dt * np.array([np.cos(self.pose[2]), np.sin(self.pose[2])])
        if self.plan.clearance(nxt)[0] > 0.22:
            self.since_listen += float(np.linalg.norm(nxt - self.pose[:2]))
            self.pose[:2] = nxt
        if self.csi["state"] == "streaming" and self.csi.get("packets", 0) >= LISTEN_PACKETS:
            self.since_listen, self.last_listen_t = 0.0, self.t          # a complete listening stop
        self.listen_hint = self.since_listen >= LISTEN_EVERY_M
        k = int(self.t * sim.FS) % len(self.person)
        here = self.mask()
        self._send_mask()                                       # come-and-go: the radio follows who is here
        bodies = []
        for j in range(self.K):
            if here[j]:
                hd, ph = self.gait[j]
                bodies += [(c, r, j) for c, r in sim.leg_circles(self.walks[j][k], hd[k], ph[k])]
        # The LiDAR in the chosen condition (simulation/lidar_conditions.py plays the world: smoke, glass, ...)
        cond = lc.TEST_CONDITIONS[self.cond_name]
        r0, lab, hxy = lc.raycast(self.win, self.pose, bodies, self.surf, self.rng)
        r0 = np.where(r0 < lc.MAX_RANGE, np.clip(r0 + self.rng.normal(0, 0.01, lc.BEAMS), 0.12, lc.MAX_RANGE - 0.01), r0)
        rr, beam_truth, plab = lc.degrade(r0, lab, hxy, cond, self.surf, self.rng, cond.get("visibility", np.inf))
        angles, dists = lc.to_rplidar(rr)
        # Ground truth as in training: seen = at least one LiDAR beam hits that person (within 10 m).
        people_truth = []
        for j in range(self.K):
            if here[j]:
                xy = self.walks[j][k]
                d = float(np.linalg.norm(xy - self.pose[:2]))
                people_truth.append(dict(slot=j,xy=xy, dist=d, status="LoS" if (plab == j).any() and d <= 10.0 else "NLoS"))
        people_truth.sort(key=lambda q: q["dist"])
        person = people_truth[0]["xy"] if people_truth else self.person[k]
        truth = people_truth[0]["status"] if people_truth else "none"
        true_dist = people_truth[0]["dist"] if people_truth else None
        dturn = (self.pose[2] - old[2] + np.pi) % (2 * np.pi) - np.pi
        odom = (np.sign(v) * np.linalg.norm(self.pose[:2] - old[:2]) * 1000 * (1 + self.rng.normal(0, 0.02)),
                np.degrees(dturn) + self.rng.normal(0, 0.05))
        self.odo_heading += np.radians(odom[1])
        raw_pts = None
        if self.multi:                                         # the scan cleaner network, before SLAM
            raw_angles, raw_dists = angles, dists
            angles, dists = self.fusion.clean(angles, dists, self.odo_heading)
        spose = self.slam.update(angles, dists, odom)
        robot = self.slam_to_map(spose[:2])[0]
        heading = spose[2] + self._origin[2]
        pts, _ = self.slam.scan_points(spose, angles, dists)
        pts = self.slam_to_map(pts)
        if self.multi and self.fusion.last_removed is not None and self.fusion.last_removed.any():
            gone = raw_dists.copy()
            keep = np.zeros(len(gone), bool)
            keep[np.flatnonzero(self.fusion.last_removed)] = True
            gone[~keep] = 0
            raw_pts = self.slam_to_map(self.slam.scan_points(spose, raw_angles, gone)[0])
        self.fusion.scan(self.t, dt, angles, dists, robot, heading, driving)
        if self.t5 is not None:                                 # SLAM-registered returns only (causal map)
            self.t5.scan(robot, pts)
        rep = self.fusion.report(self.t, robot)
        if self.walk_assist is not None:
            if self.csi["state"] != "streaming":
                self.walk_assist.reset()
            self.walk_assist.update(self.t, dists, heading, robot, self.fusion, rep)
        rep.setdefault("people", [] if rep["est"] is None else [dict(id=1, xy=rep["est"], status=rep["status"],
                                                                     dist=rep["dist"], p_visible=rep["p_visible"])])
        self.out = dict(robot=robot, heading=heading, pts=pts, removed_pts=raw_pts, person=person, driving=driving,
                        lidar_score=self.fusion.detection_score, belief=self.fusion.belief, truth=truth,
                        true_dist=true_dist, people_truth=people_truth, cond=self.cond_name,
                        fake_share=float((beam_truth > 0).mean()), **rep)
        if self.t5 is not None:
            self.out["t5"] = self.t5.view(self.t)
        f = self.fusion.csi
        self.history = (self.history + [dict(
            t=self.t, vote=float(rep["p_person"]), presence=float(rep["p_presence_net"]),
            localization=float(rep["p_localization_net"]), visible=float(rep["p_visible"]),
            lidar=float(self.fusion.detection_score or 0.0),
            wifi=None if f is None or f["score"] is None else float(f["score"]),
            status=rep["status"], dist=rep["dist"], truth=truth, true_dist=true_dist,
            count=len(rep["people"]), true_count=len(people_truth))])[-600:]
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
