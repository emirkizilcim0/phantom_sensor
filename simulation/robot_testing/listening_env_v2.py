"""Corrected active-sensing environment, v2 (13 Dec 2026). Replaces listening_policy.py's closed loop for all NEW work;
listening_policy.py and its results are kept unchanged. Nothing here is a deployed model.

Fixes for the audited problems (slam_out/listening/audit.json):
  * navigation   A* on the robot's ONLINE LiDAR map only (seen-free cells; unknown counts as blocked), 0.25 m clearance
                 from seen obstacles AND unknown space, 8-connected without corner cutting; the full path is executed and
                 charged by its real length at 0.4 m/s. The TRUE map is used only by the environment to validate the
                 executed path (collision / clearance violations are logged and the move is refused).
  * candidates   reachable cells of the online map (0.5 m lattice, path length <= 6 m) that leave time for at least one
                 listen; computed from causally available information only.
  * LiDAR        one scan every 1/5.5 s for the WHOLE mission (listening and driving), with the person at its
                 breathing / micro-motion position; every scan updates the online map and the visibility log.
  * visibility   per episode: first visible time, visible scans, person returns, visible duration; class
                 A never seen | B seen, then hidden | C visible at the end | D empty.
  * budgets      setting "A": listening + driving <= budget; setting "B": listening <= budget, driving reported apart.
  * listening    durations 4 / 7 / 10 s (actions); observation providers:
                   SionnaProvider  renders the CSI at the robot (GPU; 200k rays like all training data),
                   BankProvider    looks up pre-rendered observations (slam_out/active/README: bank format),
                   DryProvider     SYNTHETIC, NON-PHYSICAL numbers for CPU plumbing tests only.
Policies get: online map, robot pose, Tx position, candidate list, history of their own observations, remaining
time. Never: true map, person position, visibility.

    python simulation/robot_testing/listening_env_v2.py selftest     (CPU: DryProvider, all baseline policies)
"""
from __future__ import annotations

import heapq
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from simulation import s3dis_robot_mission as sim  # noqa: E402

RES, CLEAR, SPEED, SCAN_HZ = 0.1, 0.25, 0.4, 5.5
DURATIONS = (4.0, 7.0, 10.0)
OUT = ROOT / "slam_out/active"


# =========================================================================== online map + navigation
class OnlineMap:
    def __init__(self, win):
        self.origin, self.res = win.origin, RES
        self.H, self.W = int(win.occ.shape[0] * win.res / RES), int(win.occ.shape[1] * win.res / RES)
        self.free_n = np.zeros((self.H, self.W), np.int32)
        self.hit_n = np.zeros((self.H, self.W), np.int32)

    def cell(self, xy):
        xy = np.atleast_2d(xy)
        return ((xy[:, 1] - self.origin[1]) / RES).astype(int), ((xy[:, 0] - self.origin[0]) / RES).astype(int)

    def add_scan(self, pose, ang_deg, dist_mm):
        x, y, hd = pose
        rays = hd + np.radians(360.0 - ang_deg)
        r = dist_mm / 1000.0
        steps = np.arange(0.12, 12.0, RES * 0.7)
        m = steps[:, None] < r[None]
        px = (x + steps[:, None] * np.cos(rays)[None])[m]
        py = (y + steps[:, None] * np.sin(rays)[None])[m]
        rr, cc = self.cell(np.c_[px, py])
        ok = (rr >= 0) & (rr < self.H) & (cc >= 0) & (cc < self.W)
        np.add.at(self.free_n, (rr[ok], cc[ok]), 1)
        e = r < 11.9
        rr, cc = self.cell(np.c_[x + r[e] * np.cos(rays[e]), y + r[e] * np.sin(rays[e])])
        ok = (rr >= 0) & (rr < self.H) & (cc >= 0) & (cc < self.W)
        np.add.at(self.hit_n, (rr[ok], cc[ok]), 1)
        # the robot's own footprint (inside the LiDAR's 0.12 m minimum range) is known free space
        g = np.arange(-0.35, 0.351, RES)
        gx, gy = np.meshgrid(g, g)
        m = np.hypot(gx, gy) <= 0.35
        rr, cc = self.cell(np.c_[x + gx[m], y + gy[m]])
        ok = (rr >= 0) & (rr < self.H) & (cc >= 0) & (cc < self.W)
        np.add.at(self.free_n, (rr[ok], cc[ok]), 1)

    def layers(self):
        occ = (self.hit_n >= 1) & (self.hit_n * 3 >= self.free_n)
        free = (self.free_n > 0) & ~occ
        return free, occ, ~free & ~occ                     # seen free, seen occupied, unknown

    def traversable(self):
        from scipy import ndimage
        free, occ, unk = self.layers()
        blocked = occ | unk
        return free & (ndimage.distance_transform_edt(~blocked) * RES >= CLEAR)

    def plan(self, start_xy, max_m=6.0):
        """Dijkstra from the robot over traversable online cells: (dist m, parent) dictionaries."""
        trav = self.traversable()
        s = tuple(int(v) for v in np.ravel(self.cell(start_xy)))
        if not (0 <= s[0] < self.H and 0 <= s[1] < self.W):
            return {}, {}
        trav[s] = True                                         # the robot's own cell
        dist, parent, heap = {s: 0.0}, {}, [(0.0, s)]
        moves = [(1, 0, 1.0), (-1, 0, 1.0), (0, 1, 1.0), (0, -1, 1.0), (1, 1, 1.414), (1, -1, 1.414), (-1, 1, 1.414), (-1, -1, 1.414)]
        while heap:
            d, cur = heapq.heappop(heap)
            if d > dist.get(cur, np.inf) or d * RES > max_m:
                continue
            for dr, dc, w in moves:
                n = (cur[0] + dr, cur[1] + dc)
                if not (0 <= n[0] < self.H and 0 <= n[1] < self.W) or not trav[n]:
                    continue
                if dr and dc and not (trav[cur[0] + dr, cur[1]] and trav[cur[0], cur[1] + dc]):
                    continue                                   # no corner cutting
                if d + w < dist.get(n, np.inf):
                    dist[n], parent[n] = d + w, cur
                    heapq.heappush(heap, (d + w, n))
        return {k: v * RES for k, v in dist.items()}, parent

    def xy(self, rc):
        return self.origin + (np.array(rc[::-1], float) + 0.5) * RES


def path_to(parent, start_rc, goal_rc):
    path, cur = [goal_rc], goal_rc
    while cur != start_rc:
        cur = parent[cur]
        path.append(cur)
    return path[::-1]


# =========================================================================== observation providers
class DryProvider:
    """SYNTHETIC numbers for CPU plumbing tests ONLY (not physics, not for any result): P rises when the robot is
    near the person, plus noise."""
    name = "dry (synthetic, non-physical)"

    def __call__(self, env, xy, duration):
        rng = env.rng
        if env.person is None:
            p = rng.beta(2, 5)
        else:
            d = np.linalg.norm(env.person - xy)
            p = float(np.clip(0.75 * np.exp(-d / 4) + rng.normal(0, 0.12), 0.01, 0.99))
        return dict(p=float(p), emb=rng.normal(0, 0.3, 8).astype(np.float32), duration=duration)


class SionnaProvider:
    """Renders `duration` seconds of CSI at the robot with the person's micro-motion (GPU), judged by a frozen
    Wi-Fi network: mean P and mean embedding over its 4 s windows. 200k rays (as all training data)."""
    name = "sionna"

    def __init__(self, wifi_ck, rays=200000):
        import torch

        from models import csi_presence_free as cf
        self.cf, self.torch = cf, torch
        self.net = cf.ReferenceFreeCSI(wifi_ck)
        self.dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.rays = rays
        self.scene = None

    def setup(self, env):
        from tempfile import TemporaryDirectory

        from simulation.robot_testing import sionna_robot_experiment as rt
        self.rt = rt
        self._tmp = TemporaryDirectory(prefix="envv2_", dir="D:/kiroshi_cache")
        walls, furn = sim.scene_boxes(env.win)
        self.scene, movers = sim.build_scene(rt, Path(self._tmp.name), env.win, walls, furn, with_human=1,
                                             wall_material=env.room.get("wall_material", "plasterboard"))
        self.scene.add(rt.Transmitter(name="tx", position=[float(env.tx[0]), float(env.tx[1]), sim.TX_HEIGHT]))
        self.rx = rt.Receiver(name="rx", position=[0.0, 0.0, sim.RX_HEIGHT])
        self.scene.add(self.rx)
        self.body, self.zb = movers[sim.human_names(1)[0]]
        self.robot, self.zr = movers["robot"]
        self.solver = rt.PathSolver(deterministic=True)
        self.freqs = rt.subcarrier_frequencies(sim.SUBCARRIERS, sim.SPACING_HZ)

    def __call__(self, env, xy, duration):
        if self.scene is None:
            self.setup(env)
        n = int(duration * 100)
        self.robot.position = [float(xy[0]), float(xy[1]), self.zr]
        self.rx.position = [float(xy[0]), float(xy[1]), sim.RX_HEIGHT]
        amp = np.zeros((n, 52), np.float32)
        for j in range(0, n, 50):
            k = env.packet + j
            if env.person is None:
                far = env.win.origin + env.win.size / 2 + np.array([sim.AWAY, 0.0])
                self.body.position, self.body.velocity = [float(far[0]), float(far[1]), self.zb], [0.0, 0.0, 0.0]
            else:
                h = env.person + env.micro[k]
                v = (env.micro[k + 10] - env.micro[k]) / 0.1
                self.body.position, self.body.velocity = [float(h[0]), float(h[1]), self.zb], [float(v[0]), float(v[1]), 0.0]
            m = min(50, n - j)
            paths = self.solver(scene=self.scene, max_depth=5, samples_per_src=self.rays, los=True, specular_reflection=True,
                                diffuse_reflection=False, refraction=True, seed=1)
            amp[j:j + m] = np.abs(paths.cfr(frequencies=self.freqs, sampling_frequency=100, num_time_steps=m, out_type="numpy")[0, 0, 0, 0])
        amp = np.abs(amp + env.rng.normal(0, 0.02 * float(amp.mean()), amp.shape))
        ends = list(range(400, n + 1, 50))
        p, feat = self.net.batch([amp[e - 400:e] for e in ends])
        return dict(p=float(np.mean(p)), emb=feat.mean(0)[1:].astype(np.float32), duration=duration)


# =========================================================================== environment
@dataclass
class Episode:
    log: list = field(default_factory=list)
    obs: list = field(default_factory=list)
    vis: dict = field(default_factory=lambda: dict(scans=0, visible_scans=0, person_returns=0, first_visible_s=None))
    violations: int = 0
    listen_s: float = 0.0
    drive_s: float = 0.0
    drive_m: float = 0.0


class Env:
    def __init__(self, room, tx_key, person, seed, provider, setting="A", budget=60.0, start=None):
        self.room, self.provider, self.setting, self.budget = room, provider, setting, budget
        self.win = sim.load_window(room["area"], room["window"])
        from scipy import ndimage
        self.true_clear = ndimage.distance_transform_edt(~self.win.occ) * self.win.res     # environment only
        self.tx = np.asarray(room["tx"][tx_key], float)
        self.person = None if person is None else np.asarray(person, float)
        self.rng = np.random.default_rng(seed)
        self.micro = sim.micro_motion(int((budget * 3 + 60) * 100), np.random.default_rng(seed + 1), 0.01)
        self.robot = np.asarray(start if start is not None else room["stops"][0], float)
        self.heading = 0.0
        self.t, self.packet = 0.0, 0
        self.map = OnlineMap(self.win)
        self.ep = Episode()
        self._scan()

    # ---- sensing / bookkeeping
    def _scan(self):
        body = None if self.person is None else self.person + self.micro[min(self.packet, len(self.micro) - 1)]
        bodies = [] if body is None else [(body, sim.HUMAN_LIDAR_RADIUS, 0)]
        ang, dist, lab = sim.lidar_scan(self.win, (self.robot[0], self.robot[1], self.heading), bodies=bodies,
                                        rng=self.rng, return_hits=True)
        self.map.add_scan((self.robot[0], self.robot[1], self.heading), ang, dist)
        self.ep.vis["scans"] += 1
        k = int((lab == 0).sum())
        if k:
            self.ep.vis["visible_scans"] += 1
            self.ep.vis["person_returns"] += k
            if self.ep.vis["first_visible_s"] is None:
                self.ep.vis["first_visible_s"] = round(self.t, 2)
        self.ep.vis["visible_now"] = bool(k)

    def _advance(self, seconds, path_xy=None):
        n = max(1, int(round(seconds * SCAN_HZ)))
        for i in range(n):
            if path_xy is not None:
                f = (i + 1) / n
                idx = min(int(f * (len(path_xy) - 1)), len(path_xy) - 1)
                nxt = path_xy[min(idx + 1, len(path_xy) - 1)]
                self.robot = path_xy[idx]
                if np.linalg.norm(nxt - self.robot) > 1e-6:
                    self.heading = float(np.arctan2(*(nxt - self.robot)[::-1]))
            self.t += seconds / n
            self.packet += int(round(100 * seconds / n))
            self._scan()

    def remaining(self):
        used = self.ep.listen_s + (self.ep.drive_s if self.setting == "A" else 0.0)
        return self.budget - used

    # ---- what a policy may see
    def candidates(self, spacing=0.5, max_m=6.0):
        dist, parent = self.map.plan(self.robot, max_m)
        self._parent, self._start = parent, tuple(int(v) for v in np.ravel(self.map.cell(self.robot)))
        out = [dict(rc=self._start, xy=self.robot.copy(), path_m=0.0)]
        k = max(1, int(round(spacing / RES)))
        for rc, d in dist.items():
            if rc == self._start or rc[0] % k or rc[1] % k:
                continue
            drive = d / SPEED if self.setting == "A" else 0.0
            if self.remaining() - drive >= min(DURATIONS):
                out.append(dict(rc=rc, xy=self.map.xy(rc), path_m=d))
        return out

    def observation_for_policy(self):
        free, occ, unk = self.map.layers()
        return dict(map_free=free, map_occ=occ, map_unknown=unk, origin=self.map.origin, res=RES, robot=self.robot.copy(),
                    heading=self.heading, tx=self.tx.copy(), history=list(self.ep.obs), remaining_s=self.remaining(), t=self.t)

    # ---- actions
    def step(self, cand, duration):
        """Drive to a candidate (from candidates()) along its planned path, then listen for `duration` s."""
        if cand["rc"] != self._start:
            rcs = path_to(self._parent, self._start, cand["rc"])
            xy = np.array([self.map.xy(rc) for rc in rcs])
            r, c = self.win.to_cell(xy)
            ok = (r >= 0) & (r < self.win.occ.shape[0]) & (c >= 0) & (c < self.win.occ.shape[1])
            true_clear = np.where(ok, self.true_clear[np.clip(r, 0, None), np.clip(c, 0, None)] if ok.all() else 0.0, 0.0)
            if (true_clear < CLEAR * 0.6).any():                  # the online map was wrong: refuse, log
                self.ep.violations += 1
                self.ep.log.append(dict(kind="refused_move", to=[round(float(v), 2) for v in cand["xy"]]))
                return False
            length = float(np.linalg.norm(np.diff(xy, axis=0), axis=1).sum())
            secs = length / SPEED
            if self.setting == "A" and self.remaining() - secs < duration - 1e-6:
                return False
            self._advance(secs, xy)
            self.ep.drive_s += secs
            self.ep.drive_m += length
            self.ep.log.append(dict(kind="drive", planned_m=round(cand["path_m"], 3), executed_m=round(length, 3),
                                    seconds=round(secs, 2), path=[[round(float(a), 2), round(float(b), 2)] for a, b in xy[::5]]))
        if self.remaining() < duration - 1e-6:
            return False
        start_packet = self.packet
        o = self.provider(self, self.robot.copy(), duration)
        self._advance(duration)
        self.ep.listen_s += duration
        o.update(xy=[round(float(v), 2) for v in self.robot], t_end=round(self.t, 2), start_packet=start_packet)
        self.ep.obs.append(o)
        self.ep.log.append(dict(kind="listen", xy=o["xy"], duration=duration, p=round(o["p"], 4), t_end=o["t_end"]))
        return True

    def episode_class(self):
        if self.person is None:
            return "D empty"
        v = self.ep.vis
        if v["visible_scans"] == 0:
            return "A never seen"
        return "C visible at the end" if v.get("visible_now") else "B seen, then hidden"


# =========================================================================== baseline policies (no learning)
def run(env, policy, max_steps=40):
    steps = 0
    while env.remaining() >= min(DURATIONS) - 1e-6 and steps < max_steps:
        cands = env.candidates()
        act = policy(env.observation_for_policy(), cands, env.rng)
        if act is None:
            break
        ok = env.step(*act)
        steps += 1
        if not ok:                                         # refused or no time: listen here instead, else stop
            if env.remaining() >= min(DURATIONS) and not env.step(cands[0], min(DURATIONS)):
                break
    return env


def pol_stay(obs, cands, rng):
    return cands[0], 10.0


def pol_random(obs, cands, rng):
    return cands[int(rng.integers(len(cands)))], 10.0


def make_patrol(stops):
    state = {"i": 0}

    def pol(obs, cands, rng):
        state["i"] += 1
        goal = np.asarray(stops[[0, 1, 2, 1][state["i"] % 4]], float)
        best = min(cands, key=lambda c: np.linalg.norm(c["xy"] - goal))
        return best, 10.0
    return pol


def selftest():
    plan = json.loads((ROOT / "slam_out/spatial/plan.json").read_text())
    rooms = plan["dev"][:4]
    rows = []
    for room in rooms:
        for sname, tk, person in (("person", "robot_side", room["pL"]), ("empty", "robot_side", None)):
            for pname, mk in (("stay", lambda r: pol_stay), ("patrol", lambda r: make_patrol(r["stops"])), ("random", lambda r: pol_random)):
                for setting in ("A", "B"):
                    env = run(Env(room, tk, person, seed=7, provider=DryProvider(), setting=setting), mk(room))
                    drives = [x for x in env.ep.log if x["kind"] == "drive"]
                    rows.append(dict(room=room["name"], scenario=sname, policy=pname, setting=setting, listens=len(env.ep.obs),
                                     listen_s=env.ep.listen_s, drive_s=round(env.ep.drive_s, 1), drive_m=round(env.ep.drive_m, 2),
                                     violations=env.ep.violations, refused=sum(x["kind"] == "refused_move" for x in env.ep.log),
                                     budget_ok=(env.ep.listen_s + (env.ep.drive_s if setting == "A" else 0)) <= 60 + 1e-6,
                                     planned_vs_executed=round(float(np.median([d["executed_m"] / max(d["planned_m"], 1e-6) for d in drives])), 3) if drives else None,
                                     visibility=env.episode_class(), visible_scans=env.ep.vis["visible_scans"], scans=env.ep.vis["scans"]))
                    print(json.dumps(rows[-1]), flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "env_v2_selftest.json").write_text(json.dumps(rows, indent=1) + "\n")
    print("budget violations:", sum(not r["budget_ok"] for r in rows), "| collisions refused:", sum(r["refused"] for r in rows),
          "| missions:", len(rows))


if __name__ == "__main__":
    {"selftest": selftest}[sys.argv[1]]()
