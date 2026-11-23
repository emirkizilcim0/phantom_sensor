"""Robot-carried receiver: LiDAR SLAM + CSI person sensing with robot->person distance and LoS / NLoS.

A fixed ESP32 transmitter (Tx) is on a wall; the robot carries the LiDAR and an ESP32 receiver (Rx).
The mission file comes from ``python -m simulation.s3dis_robot_mission`` (S3DIS floor plan, Sionna
CSI, simulated RPLIDAR scans + wheel odometry). The runtime only uses what a real robot has: scans,
odometry, CSI and the Tx position registered on the map. The ground truth in the file is used only
for the comparison overlay and the metrics.

    python slam/robot_rx_slam.py                                   # live robot-centred view
    python slam/robot_rx_slam.py --frame heading                    # robot at (0,0) facing up
    python slam/robot_rx_slam.py --no-gui --out slam_out/robot_rx  # metrics + CSV only

Pipeline (same models as the unseen-room work):

1. Mapping run (calibration; the building is empty). slam/scan_matching_slam.py builds the map from
   LiDAR + wheel odometry. At each patrol stop the robot records 8 s of Tx -> robot-Rx CSI: that
   stop's empty-room reference, checked with models.room_calibration's motion test. The finished map
   is the static prior for the patrol, and the Tx position is registered on it.
2. Patrol. The robot drives the same route (SLAM keeps mapping) and stops at every patrol stop.
   * LiDAR, always on: scan points in free space of the prior map are dynamic; a compact cluster is a
     person in line of sight -> **LoS**, distance measured by LiDAR.
   * CSI, only while stopped (a moving receiver has no valid empty reference): the 3DO presence
     network and the multi-link detector (``domain_presence_erm.pt``, here one link: Tx -> robot) are
     fused by the same temporal filter as before. A person sensed by CSI but not seen by LiDAR is
     behind a wall or obstacle -> **NLoS**.
   * NLoS position and distance: the multi-link cell scorer (``domain_localizer.pt``) scores 0.5 m
     cells for the Tx -> robot link on the occupancy map; cells LiDAR currently sees as empty are
     removed (the person cannot be there), and a grid tracker integrates over the stop.
3. Display: the live SLAM map around the robot with the robot at (0, 0).
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "slam"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from scan_matching_slam import ScanMatchingSlam  # noqa: E402
from models.domain_localizer import CellScorer, link_features  # noqa: E402
from models.domain_presence import DomainPresence  # noqa: E402
from models.room_calibration import MOTION_LIMIT, calibration_motion  # noqa: E402
from models.train_presence_3do import SupervisedPresenceModel  # noqa: E402
from models.transfer_room_detector import PresenceFilter  # noqa: E402
from models.transfer_room_localizer import CELL_M, GridTracker, empty_reference  # noqa: E402

HISTORY, HOP = 400, 25
CSI_MOTION_GATE = 1.3            # CSI motion ratio a person must cause (empty 4 s windows: <= 0.84)
HOLD_S, HOLD_SPREAD_M = 5.0, 2.5


def scaled(p, threshold):
    """Model score re-expressed so 0.5 is that model's own decision threshold (for the graph)."""
    p, t = np.clip(p, 1e-6, 1 - 1e-6), np.clip(threshold, 1e-6, 1 - 1e-6)
    return float(1 / (1 + np.exp(-(np.log(p / (1 - p)) - np.log(t / (1 - t)))))) # keep a lost LiDAR track as "NLoS (tracked)" this long / this compact
WAVELENGTH_M = 3e8 / 2.4e9
LIDAR_MAX_M = 10.0               # dynamic-object search range
LOCAL_CELL = CELL_M              # 0.5 m localizer cells


# --------------------------------------------------------------------------- frames
def fit_transform(src, dst):
    """Least-squares rigid transform (reflection allowed) mapping src [N,2] -> dst [N,2]."""
    best = None
    for reflect in (False, True):
        s = src * [1, -1] if reflect else src
        ms, md = s.mean(0), dst.mean(0)
        u, _, vt = np.linalg.svd((s - ms).T @ (dst - md))
        rot = u @ vt
        if np.linalg.det(rot) < 0:
            continue
        err = np.linalg.norm((s - ms) @ rot + md - dst, axis=1)
        if best is None or err.mean() < best["err"].mean():
            best = dict(reflect=reflect, rot=rot, ms=ms, md=md, err=err)
    return best


class Frame:
    """SLAM frame (starts at the robot's first pose) <-> map frame used for the Tx, models and display.

    On hardware the map frame is the SLAM frame with the Tx marked on it. In simulation it is aligned
    with the floor plan using the mapping run, so the overlay of the ground truth is comparable."""

    def __init__(self, fit):
        self.f = fit

    def to_map(self, xy):
        s = np.atleast_2d(xy) * ([1, -1] if self.f["reflect"] else [1, 1])
        return (s - self.f["ms"]) @ self.f["rot"] + self.f["md"]

    def to_slam(self, xy):
        s = (np.atleast_2d(xy) - self.f["md"]) @ self.f["rot"].T + self.f["ms"]
        return s * ([1, -1] if self.f["reflect"] else [1, 1])

    def heading(self, pose):
        a = self.to_map(np.array([pose[:2], pose[:2] + 0.5 * np.array([np.cos(pose[2]), np.sin(pose[2])])]))
        return float(np.arctan2(*(a[1] - a[0])[::-1]))


class Occupancy:
    """A snapshot of the SLAM occupancy grid, queried in map-frame metres."""

    def __init__(self, slam, frame):
        from scipy import ndimage

        self.slam, self.frame = slam, frame
        raw = slam.raw_map()
        # Static obstacles: occupied now, or returned LiDAR hits repeatedly during the mapping run. Thin
        # furniture edges get carved "free" by rays grazing past them while the robot stands still.
        static = slam.hits >= 3
        self.occ = (raw < 100) | static
        self.free = (raw > 150) & ~static
        self.dist_m = ndimage.distance_transform_edt(~self.occ) * slam.res

    def pixel(self, xy_map):
        return self.slam.pixel(self.frame.to_slam(xy_map))

    def occupied(self, xy):
        r, c = self.pixel(xy)
        return self.occ[r, c]

    def known_free(self, xy):
        r, c = self.pixel(xy)
        return self.free[r, c]

    def clearance(self, xy):
        r, c = self.pixel(xy)
        return self.dist_m[r, c]

    def visible(self, origin, points, step=0.05, max_range=LIDAR_MAX_M):
        """Line of sight from ``origin`` to each point (the last 0.3 m before the point ignored), vectorized."""
        points = np.atleast_2d(points)
        d = np.linalg.norm(points - origin, axis=1)
        out = np.zeros(len(points), bool)
        near = d <= max_range
        if not near.any():
            return out
        pts, dd = points[near], d[near]
        t = np.arange(step, dd.max(), step)                               # metres along each ray
        ray = origin + (pts - origin)[:, None, :] * (t[None, :, None] / dd[:, None, None])
        valid = t[None, :] < (dd[:, None] - 0.3)
        r, c = self.pixel(ray.reshape(-1, 2))
        blocked = (self.occ[r, c].reshape(valid.shape) & valid).any(1)
        out[np.flatnonzero(near)] = ~blocked
        return out


# --------------------------------------------------------------------------- localizer on a raster
class _Grid:
    """FloorGrid stand-in for GridTracker over an arbitrary rectangle of cells."""

    def __init__(self, cells, shape):
        self.cells, self.shape, self.cell = cells, shape, LOCAL_CELL

    def transition(self, sigma):
        steps = []
        for count in self.shape:
            offset = (np.arange(count)[:, None] - np.arange(count)[None, :]) * self.cell
            step = np.exp(-offset ** 2 / (2 * sigma ** 2))
            steps.append(step / step.sum(axis=0, keepdims=True))
        return steps

    def diffuse(self, belief, steps):
        return (steps[0] @ belief.reshape(self.shape) @ steps[1].T).ravel()

    def mean(self, belief):
        return belief @ self.cells


class RasterLocalizer:
    """domain_localizer's cell scorer for one Tx -> robot link on a building occupancy map."""

    def __init__(self, checkpoint, occupancy, bounds):
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        self.net = CellScorer(int(state["width"])).eval()
        self.net.load_state_dict(state["weights"])
        self.mean, self.scale = state["mean"], state["scale"]
        self.power = float(state.get("tracker_power", 1.0))
        self.sigma = float(state.get("tracker_motion_sigma", 0.35))
        x0, y0, x1, y1 = bounds
        xs = np.arange(x0 + LOCAL_CELL / 2, x1, LOCAL_CELL)
        ys = np.arange(y0 + LOCAL_CELL / 2, y1, LOCAL_CELL)
        self.shape = (len(xs), len(ys))
        self.cells = np.column_stack([np.repeat(xs, len(ys)), np.tile(ys, len(xs))])
        self.occ = occupancy
        self.free = occupancy.known_free(self.cells) & (occupancy.clearance(self.cells) > 0.15)

    def features(self, tx, rx):
        """The 13 per-cell geometry features the scorer was trained with, computed on the raster map."""
        cells = self.cells
        length = max(np.linalg.norm(rx - tx), 0.5)
        unit = (rx - tx) / length
        delta = cells - tx
        along = delta @ unit / length
        across_m = np.abs(delta @ np.array([-unit[1], unit[0]]))
        d_tx, d_rx = np.linalg.norm(delta, axis=1), np.linalg.norm(cells - rx, axis=1)
        excess = np.maximum(d_tx + d_rx - length, 0)
        wall = self.occ.clearance(cells)
        vis_tx = self.occ.visible(tx, cells, max_range=1e9)
        vis_rx = self.occ.visible(rx, cells, max_range=1e9)
        f = np.column_stack([along, across_m / length, d_tx / length, d_rx / length, excess / length, wall / length,
                             across_m / 3.0, np.sqrt(excess / WAVELENGTH_M) / 6.0, np.log1p(excess),
                             np.minimum(wall, 3.0) / 3.0, np.minimum(wall, 3.0) / 3.0, ~vis_tx, ~vis_rx])
        return torch.from_numpy(f.astype(np.float32))

    def start_stop(self, tx, rx, empty_packets):
        self.reference = empty_reference(np.asarray(empty_packets))[None]
        with torch.no_grad():
            self.embedding = self.net.cell(self.features(tx, rx))
        self.tracker = GridTracker(_Grid(self.cells, self.shape), self.free.astype(float), self.sigma)

    def update(self, history, allowed):
        """One 0.25 s step: heatmap x allowed-cells mask -> tracked belief over the cells."""
        x = torch.from_numpy(link_features(np.asarray(history)[None, :, None], self.reference))
        x = ((x - self.mean) / self.scale).clamp(-5, 5)
        with torch.no_grad():
            logits = self.net.link_scores(x[:, 0], None, self.embedding)[0]
        mask = self.free & allowed
        if not mask.any():
            mask = self.free
        heat = torch.softmax(logits.masked_fill(~torch.from_numpy(mask), -torch.inf), 0).numpy() ** self.power
        self.tracker.update(heat / heat.sum())
        self.tracker.belief *= mask
        self.tracker.belief /= max(self.tracker.belief.sum(), 1e-12)
        return self.tracker.belief


# --------------------------------------------------------------------------- person tracker (LiDAR + negative information)
class OcclusionTracker:
    """Where can the person be? A Bayes filter over 0.5 m floor cells, updated every LiDAR scan.

    * LiDAR sees the person: the belief collapses around the measured position (sigma 0.3 m).
    * LiDAR sees nobody: cells the robot can currently see (within LiDAR range) are ruled out
      (negative information), and the rest spreads at walking speed between scans.
    Long after the last sighting this relaxes to "anywhere LiDAR cannot see" (the uniform estimate).
    The CSI decision says *whether* a person is there; this belief says *where* they can be."""

    def __init__(self, cells, shape, free, speed=0.9, mix=0.002):
        self.cells, self.shape, self.free = cells, shape, free.astype(float)
        self.speed, self.mix = speed, mix
        self.belief = self.free / self.free.sum()

    def step(self, dt, visible, seen_xy=None):
        from scipy import ndimage

        if seen_xy is not None:
            b = np.exp(-0.5 * (np.linalg.norm(self.cells - seen_xy, axis=1) / 0.3) ** 2) * self.free
        else:
            sigma = self.speed * dt / LOCAL_CELL
            b = ndimage.gaussian_filter(self.belief.reshape(self.shape), sigma, mode="constant").ravel()
            b = (1 - self.mix) * b + self.mix * self.free / self.free.sum()
            b = b * self.free * ~visible                      # nobody where LiDAR can see
        total = b.sum()
        self.belief = b / total if total > 1e-12 else self.free * ~visible / max((self.free * ~visible).sum(), 1e-12)
        return self.belief


# --------------------------------------------------------------------------- LiDAR person detection
def person_clusters(points, ranges, prior, robot_xy):
    """Dynamic points (known-free in the prior map, >= 0.25 m from any obstacle) grouped into person-sized blobs."""
    near = ranges < LIDAR_MAX_M - 0.1
    dyn = near & (prior.clearance(points) > 0.25) & prior.known_free(points)
    idx = np.flatnonzero(dyn)
    clusters, current = [], []
    for i in idx:
        if current and np.linalg.norm(points[i] - points[current[-1]]) > 0.35:
            clusters.append(current)
            current = []
        current.append(i)
    if current:
        clusters.append(current)
    if len(clusters) > 1 and np.linalg.norm(points[clusters[0][0]] - points[clusters[-1][-1]]) < 0.35:
        clusters[0] = clusters.pop() + clusters[0]           # the scan wraps around at 360 degrees
    people = []
    for c in clusters:
        pts = points[c]
        if len(c) >= 2 and np.linalg.norm(pts.max(0) - pts.min(0)) < 0.9:
            centre = pts.mean(0)
            away = (centre - robot_xy) / max(np.linalg.norm(centre - robot_xy), 1e-6)
            people.append(centre + 0.1 * away)               # body surface -> body centre
    return people


# --------------------------------------------------------------------------- ground truth (metrics only)
class Mission:
    def __init__(self, path):
        z = np.load(path, allow_pickle=False)
        self.z = {k: z[k] for k in z.files}
        self.res, self.origin = float(self.z["res"]), self.z["origin"]
        self.tx_world = self.z["tx"][:2]
        self.fs = int(self.z["fs"])
        self.stops = self.z["stops_patrol"]

    def truth_los(self, robot_xy, person_xy):
        """Ground-truth line of sight on the floor plan (static obstacles only)."""
        occ = self.z["occ"]
        d = np.linalg.norm(person_xy - robot_xy)
        n = max(2, int(d / (self.res * 0.5)))
        pts = robot_xy + (person_xy - robot_xy) * np.linspace(0, 1, n)[1:-1, None]
        pts = pts[np.linalg.norm(pts - person_xy, axis=1) > 0.25]
        c = np.floor((pts[:, 0] - self.origin[0]) / self.res).astype(int)
        r = np.floor((pts[:, 1] - self.origin[1]) / self.res).astype(int)
        ok = (r >= 0) & (r < occ.shape[0]) & (c >= 0) & (c < occ.shape[1])
        return not occ[r[ok], c[ok]].any()


def near_link(tx, rx, p, excess_m=1.5):
    """In the link's sensing zone: the Tx -> person -> Rx detour is at most ``excess_m`` longer than the
    direct link (an ellipse with the Tx and the robot's Rx as foci; it covers both antenna ends)."""
    return bool(np.linalg.norm(p - tx) + np.linalg.norm(p - rx) - np.linalg.norm(rx - tx) <= excess_m)


# --------------------------------------------------------------------------- main loop
def run(args):
    mission = Mission(args.mission)
    z = mission.z
    slam = ScanMatchingSlam()
    view = Viewer(args, mission, None, slam) if args.gui else None   # open the window right away

    # ---------------- 1. mapping run (calibration), cached next to the mission file
    cache = Path(args.mission).with_suffix(".slam_cache.npz")
    n_map = len(z["mapping_angles"])
    if cache.is_file() and cache.stat().st_mtime > Path(args.mission).stat().st_mtime:
        with np.load(cache) as c:
            slam.logodds, slam.pose, slam.scans = c["logodds"], c["pose"], int(c["scans"])
            slam.hits = c["hits"]
            slam.trajectory, est = list(c["trajectory"]), list(c["est"])
        slam._refresh_field()
        print(f"Mapping run loaded from {cache}", flush=True)
    else:
        est = []
        for k, (a, r, o) in enumerate(zip(z["mapping_angles"], z["mapping_dists"], z["mapping_odom"])):
            est.append(slam.update(a, r, o))
            if k % 100 == 0:
                print(f"  mapping run: scan {k}/{n_map}", flush=True)
            if view is not None and k % 25 == 0:
                view.progress(f"Mapping run (calibration): scan {k}/{n_map} - building the map, "
                              "recording empty CSI at the stops")
        np.savez_compressed(cache, logodds=slam.logodds, hits=slam.hits, pose=slam.pose, scans=slam.scans,
                            trajectory=np.array(slam.trajectory), est=np.array(est))
    frame = Frame(fit_transform(np.array(est)[:, :2], z["mapping_pose"][:, :2]))
    if view is not None:
        view.frame = frame
    prior = Occupancy(slam, frame)
    slam_err = frame.f["err"]
    print(f"Mapping run: {len(est)} scans; SLAM pose error {slam_err.mean() * 100:.1f} cm mean, "
          f"{np.percentile(slam_err, 95) * 100:.1f} cm p95", flush=True)
    tx = mission.tx_world                          # the Tx as registered on the map
    # Per stop / sensing pause: the empty CSI recorded there during the mapping run (variable lengths).
    cal_len = z.get("cal_len", np.full(len(z["empty_csi"]), z["empty_csi"].shape[1]))
    sense_len = z.get("sense_len", np.full(len(z["sense_csi"]), z["sense_csi"].shape[1]))
    kinds = z.get("stop_kind", np.zeros(len(z["empty_csi"]), int))
    refs = [z["empty_csi"][s][:cal_len[s]] for s in range(len(cal_len))]
    motion = [calibration_motion(refs[s]) for s in range(len(refs))]
    bad = [s for s, m in enumerate(motion) if m > MOTION_LIMIT]
    print(f"Stop calibrations: motion ratios {np.round(motion, 2).tolist()} (limit {MOTION_LIMIT})"
          + (f"; NOT usable at stops {bad}" if bad else ""), flush=True)
    w = z["window"]
    localizer = RasterLocalizer(Path(args.checkpoints) / "domain_localizer.pt", prior, (w[0], w[1], w[2], w[3]))
    tracker = OcclusionTracker(localizer.cells, localizer.shape, localizer.free)
    scan_dt = 1.0 / float(z["scan_hz"])


    # ---------------- 2. patrol
    rows, state, lidar_track = [], dict(stop=None), []
    last_seen = -1e9
    if view is not None:
        view.progress("Patrol starting")

    def stop_at(t):
        for s, (a, b, *_rest) in enumerate(mission.stops):
            if a <= t < b:
                return s, a
        return None, None

    for i, t in enumerate(z["patrol_times"]):
        pose = slam.update(z["patrol_angles"][i], z["patrol_dists"][i], z["patrol_odom"][i])
        robot = frame.to_map(pose[:2])[0]
        pts, rng_m = slam.scan_points(pose, z["patrol_angles"][i], z["patrol_dists"][i])
        pts = frame.to_map(pts)
        people = person_clusters(pts, rng_m, prior, robot)
        # Confirm a LiDAR person when seen in 2 of the last 3 scans near the same place.
        lidar_track = (lidar_track + [min(people, key=lambda p: np.linalg.norm(p - robot)) if people else None])[-3:]
        seen = [p for p in lidar_track if p is not None]
        lidar_person = (lidar_track[-1] if lidar_track[-1] is not None and len(seen) >= 2
                        and np.linalg.norm(seen[-1] - seen[0]) < 1.0 else None)
        visible_now = prior.visible(robot, localizer.cells)
        track_belief = tracker.step(scan_dt, visible_now, lidar_person)
        if lidar_person is not None:
            last_seen = t
        track_mean = track_belief @ localizer.cells
        track_spread = float(np.sqrt(track_belief @ np.sum((localizer.cells - track_mean) ** 2, axis=1)))

        # ---- CSI while stopped
        s, t_a = stop_at(t)
        sensing = False
        if s is not None and s not in bad:
            if state.get("stop") != s:                 # new stop: models use that stop's own reference
                state = dict(stop=s, filt=PresenceFilter(), scores=[], csi_b=0.0, belief=None, done=0,
                             presence=SupervisedPresenceModel(Path(args.checkpoints) / "3do_presence.pt",
                                                              empty_packets=refs[s]),
                             detector=DomainPresence(Path(args.checkpoints) / "domain_presence_erm.pt", refs[s]))
                localizer.start_stop(tx, robot, refs[s])
                state["visible"] = prior.visible(robot, localizer.cells)    # robot is still: once per stop
            k = int((t - t_a) * mission.fs)
            ends = np.arange(HISTORY, min(k, int(sense_len[s])) + 1, HOP)
            for end in ends[state["done"]:]:          # every new 0.25 s CSI window since the last scan
                window_csi = z["sense_csi"][s][end - HISTORY:end]
                state["motion"] = calibration_motion(window_csi)       # did anything move in this window?
                p1 = float(state["presence"].predict_histories(window_csi[None])[0][0])
                p2 = float(state["detector"].predict_history(window_csi))
                b = state["filt"].update([p1, p2], [float(state["presence"].threshold), state["detector"].threshold])
                state["scores"].append((t_a + end / mission.fs, scaled(p1, state["presence"].threshold),
                                        scaled(p2, state["detector"].threshold), b))
                # LiDAR sees nobody in the cells it can see, so the person must be in an occluded cell.
                allowed = ~state["visible"] if lidar_person is None else np.ones(len(localizer.cells), bool)
                state["belief"] = localizer.update(window_csi, allowed)
                state["csi_b"] = b
            state["done"] = len(ends)
            sensing = len(ends) > 0
        elif s is None and state.get("stop") is not None:
            state = dict(stop=None)

        # ---- fusion: LoS from LiDAR; NLoS from CSI (stopped) or from a just-lost LiDAR track
        status, source, est_xy = "none", "", None
        robot_csi = sensing and state["csi_b"] >= 0.5 and state.get("motion", 0) > CSI_MOTION_GATE
        recently_lost = (t - last_seen) <= HOLD_S and track_spread <= HOLD_SPREAD_M
        if lidar_person is not None:
            status, source, est_xy = "LoS", "lidar", lidar_person
        elif robot_csi or recently_lost:
            status = "NLoS"
            source = "csi" if robot_csi else "tracked"
            if args.nlos_estimator == "track":
                nlos_belief = track_belief
            elif args.nlos_estimator == "occluded":
                nlos_belief = localizer.free * ~visible_now / max((localizer.free * ~visible_now).sum(), 1e-12)
            else:
                nlos_belief = state["belief"] if state.get("belief") is not None else track_belief
            state["nlos_belief"] = nlos_belief
            est_xy = nlos_belief @ localizer.cells
        robot_true = z["patrol_pose"][i][:2]
        person_true = z["patrol_human_xy"][i]
        present = bool(z["patrol_human_present"][i])
        rows.append(dict(
            t=float(t), stop=-1 if s is None else int(s), sensing=bool(sensing),
            robot_x=float(robot[0]), robot_y=float(robot[1]), robot_heading=frame.heading(pose), status=status,
            source=source, stop_kind=-1 if s is None else int(kinds[s]),
            still_s=None if s is None else float(t - t_a), csi_motion=float(state["motion"]) if sensing and "motion" in state else None,
            est_x=None if est_xy is None else float(est_xy[0]), est_y=None if est_xy is None else float(est_xy[1]),
            dist=None if est_xy is None else float(
                np.linalg.norm(est_xy - robot) if status == "LoS"
                else state["nlos_belief"] @ np.linalg.norm(localizer.cells - robot, axis=1)),
            csi_b=float(state["csi_b"]) if sensing else None, present=present,
            csi_final=None if not sensing else float(state["csi_b"] if robot_csi else min(state["csi_b"], 0.49)),
            true_x=float(person_true[0]), true_y=float(person_true[1]),
            true_dist=float(np.linalg.norm(person_true - robot_true)) if present else None,
            true_los=bool(mission.truth_los(robot_true, person_true)) if present else None,
            near_link=near_link(tx, robot_true, person_true) if present else None))
        # The CSI decision ("Human (final)"): the robot Rx senses only while the robot is still.
        csi_final = (state["csi_b"] if robot_csi else min(state["csi_b"], 0.49)) if sensing else np.nan
        if view is not None:
            view.add_scan(t, csi_final, s is None, s is not None and not sensing)
            try:
                if not view.draw(i, t, pose, robot, pts, rows[-1], state, localizer, sensing):
                    break
            except Exception:                         # never let a drawing error kill the run
                import traceback

                log = Path(args.out) / "viewer_error.log"
                log.parent.mkdir(parents=True, exist_ok=True)
                with log.open("a", encoding="utf-8") as f:
                    f.write(f"scan {i}, t={t:.2f}\n{traceback.format_exc()}\n")
                view.errors += 1
                print(f"Viewer error at scan {i} (details in {log})", flush=True)
                if view.errors > 20:
                    print("Too many viewer errors; continuing without the window", flush=True)
                    view = None
    return rows, dict(slam_err_mean_m=float(slam_err.mean()), slam_err_p95_m=float(np.percentile(slam_err, 95)),
                      calibration_motion=[float(m) for m in motion])


# --------------------------------------------------------------------------- metrics
def summarize(rows):
    def frac(mask, cond):
        m = np.asarray(mask, bool)
        return None if not m.any() else round(float(np.mean(np.asarray(cond, bool)[m])), 4)

    st = np.array([r["status"] for r in rows])
    present = np.array([r["present"] for r in rows])
    los = np.array([bool(r["true_los"]) for r in rows])
    sensing = np.array([r["sensing"] for r in rows])
    near = np.array([bool(r["near_link"]) for r in rows])
    tdist = np.array([np.nan if r["true_dist"] is None else r["true_dist"] for r in rows])
    dist = np.array([np.nan if r["dist"] is None else r["dist"] for r in rows])
    err = np.abs(dist - tdist)
    out = dict(scans=len(rows), share_of_time_person_in_los=frac(present, los))
    out["lidar_person_detected_when_los_within_10m"] = frac(present & los & (tdist <= LIDAR_MAX_M), st == "LoS")
    out["lidar_false_person_rate"] = frac(~(present & los), st == "LoS")
    out["los_distance_median_abs_error_m"] = None if not ((st == "LoS") & present).any() else round(
        float(np.nanmedian(err[(st == "LoS") & present])), 3)
    src = np.array([r.get("source", "") for r in rows])
    out["nlos_reported_when_truth_nlos"] = frac(present & ~los, st == "NLoS")
    out["nlos_reported_when_truth_nlos_by_tracking"] = frac(present & ~los, (st == "NLoS") & (src == "tracked"))
    out["share_of_time_csi_sensing"] = round(float(sensing.mean()), 4)
    out["nlos_reported_when_truth_nlos_by_csi_while_sensing"] = frac(sensing & present & ~los, (st == "NLoS") & (src == "csi"))
    out["csi_says_person_when_present_while_sensing"] = frac(sensing & present, np.array([r["csi_final"] >= 0.5 if r["csi_final"] is not None else False for r in rows]))
    out["csi_nlos_sensed_in_link_zone"] = frac(sensing & present & ~los & near, (st == "NLoS") & (src == "csi"))
    out["false_report_when_nobody_present"] = frac(~present, st != "none")
    out["false_report_when_nobody_present_during_stops"] = frac(sensing & ~present, st != "none")
    reported = (st != "none") & present
    out["los_nlos_label_correct_when_reported"] = frac(reported, (st == "LoS") == los)
    nl = (st == "NLoS") & present
    out["nlos_distance_median_abs_error_m"] = None if not nl.any() else round(float(np.nanmedian(err[nl])), 3)
    out["nlos_position_median_error_m"] = None if not nl.any() else round(float(np.median(
        [np.hypot(r["est_x"] - r["true_x"], r["est_y"] - r["true_y"]) for r in rows
         if r["status"] == "NLoS" and r["present"]])), 3)
    return out


# --------------------------------------------------------------------------- viewer
class Viewer:
    def __init__(self, args, mission, frame, slam):
        import matplotlib.pyplot as plt

        self.plt, self.args, self.m, self.frame, self.slam = plt, args, mission, frame, slam
        self.fig = plt.figure(figsize=(12.5, 9))
        gs = self.fig.add_gridspec(2, 2, height_ratios=[3.2, 1], width_ratios=[3, 1.25])
        self.ax = self.fig.add_subplot(gs[0, 0])
        self.info = self.fig.add_subplot(gs[0, 1])
        self.info.axis("off")
        self.prob = self.fig.add_subplot(gs[1, :])
        v = args.view
        heading_up = args.frame == "heading"
        self.ax.set(xlim=(-v, v), ylim=(-v, v), aspect="equal",
                    xlabel="right of robot (m)" if heading_up else "x relative to robot (m)",
                    ylabel="ahead of robot (m)" if heading_up else "y relative to robot (m)")
        self.ax.grid(alpha=0.25)
        self.img = self.ax.imshow(np.zeros((10, 10)), cmap="gray", vmin=0, vmax=255, origin="lower",
                                  extent=(-v, v, -v, v), zorder=0)
        self.heat = self.ax.imshow(np.zeros((10, 10)), cmap="Oranges", vmin=0, vmax=1.0, origin="lower", alpha=0.0,
                                   extent=(-v, v, -v, v), zorder=1)
        self.scan, = self.ax.plot([], [], ".", ms=2, color="#2a9df4", zorder=2, label="LiDAR scan")
        self.traj, = self.ax.plot([], [], "-", lw=1, color="#7a7a7a", zorder=2, label="robot path (SLAM)")
        self.ax.plot([0], [0], "o", ms=11, color="#1f4e9c", zorder=6, label="robot + Rx at (0, 0)")
        self.heading, = self.ax.plot([0, 0], [0, 0.7], "-", color="#1f4e9c", lw=2.5, zorder=6)
        self.tx, = self.ax.plot([], [], "^", ms=11, color="#b0329f", markeredgecolor="k", zorder=6, label="Tx (fixed)")
        self.link, = self.ax.plot([], [], ":", color="#b0329f", lw=1.2, zorder=3, label="Tx -> robot link")
        self.est, = self.ax.plot([], [], "o", ms=14, markerfacecolor="none", markeredgewidth=2.5, zorder=7,
                                 label="person (pipeline)")
        self.est_line, = self.ax.plot([], [], "-", lw=2, zorder=5)
        self.true, = self.ax.plot([], [], "o", ms=8, color="#16a34a", alpha=0.55, zorder=7, label="person (truth)")
        self.label = self.ax.text(0, 0, "", fontsize=10, fontweight="bold", zorder=8,
                                  bbox=dict(facecolor="white", alpha=0.88, pad=2))
        self.ax.legend(loc="upper left", fontsize=7, framealpha=0.85)
        self.text = self.info.text(0.0, 1.0, "", va="top", family="monospace", fontsize=9)
        self.prob.set(ylim=(-0.03, 1.05), xlabel="mission time (s)",
                      ylabel="score (0.5 = each model's threshold)")
        self.prob.grid(alpha=0.25)
        self.prob.set_title("CSI models (LiDAR results are on the map)", fontsize=9)
        self.l1, = self.prob.plot([], [], color="#3259ba", lw=1.0, label="3DO network")
        self.l2, = self.prob.plot([], [], color="#d18a11", lw=1.0, label="multi-room detector")
        self.l3, = self.prob.plot([], [], color="#0ea5e9", lw=1.2, ls="--",
                                  label="fused score before the motion check")
        self.l0, = self.prob.plot([], [], color="#087f69", lw=2.6, label="Human (final): CSI decision")
        self.prob.axhline(0.5, ls=":", color="#526175", lw=1)
        self.prob.fill_between([], [], [], color="#9ca3af", alpha=0.25, label="robot driving: Rx moving, no CSI reading")
        self.prob.legend(loc="upper left", fontsize=7, ncol=3)
        self.prob.set_ylim(-0.03, 1.3)
        self.history, self.scan_t, self.scan_ev, self.scan_drive, self.scan_collect = [], [], [], [], []
        from matplotlib.patches import Polygon
        # Grid display (as in the unseen-room viewer): most likely 1 m cell solid, two runners-up dashed.
        self.cells_patch = [Polygon(np.zeros((4, 2)), closed=True, fill=False, lw=2 if k == 0 else 1,
                                    ls="-" if k == 0 else "--", ec="#dc2626", visible=False, zorder=7) for k in range(3)]
        for patch in self.cells_patch:
            self.ax.add_patch(patch)
        self.prob.fill_between([], [], [], color="#fde68a", alpha=0.5, label="robot still: collecting 4 s of CSI")
        self.shade, self.errors = None, 0
        self.fig.tight_layout()
        plt.ion()
        plt.show(block=False)
        self.progress("Starting...")

    def add_scan(self, t, evidence, driving, collecting=False):
        """Called on every scan (also skipped frames) so the graph is continuous."""
        self.scan_t.append(t)
        self.scan_ev.append(evidence)
        self.scan_drive.append(driving)
        self.scan_collect.append(collecting)

    def progress(self, message):
        """Show a status line and let the window process events (keeps it responsive)."""
        if self.plt.fignum_exists(self.fig.number):
            self.ax.set_title(message, fontsize=10)
            self.fig.canvas.draw_idle()
            self.plt.pause(0.001)

    def _rot(self, heading):
        if self.args.frame == "map":
            return np.eye(2)
        a = np.pi / 2 - heading                        # robot heading -> +y (up)
        return np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])

    @staticmethod
    def rel(xy, robot, R):
        return (np.atleast_2d(xy) - robot) @ R.T

    def draw(self, i, t, pose, robot, pts, row, state, localizer, sensing):
        if not self.plt.fignum_exists(self.fig.number):
            return False
        if i % max(1, int(self.args.speed)) and row["status"] == "none":
            self.fig.canvas.flush_events()          # skipped frame: still let Windows see the window is alive
            return True
        R = self._rot(row["robot_heading"])
        v, n = self.args.view, 260
        g = np.linspace(-v, v, n)
        gx, gy = np.meshgrid(g, g)
        world = np.column_stack([gx.ravel(), gy.ravel()]) @ R + robot      # display -> map frame
        r, c = self.slam.pixel(self.frame.to_slam(world))
        self.img.set_data(self.slam.raw_map()[r, c].reshape(n, n))
        scan = self.rel(pts, robot, R)
        self.scan.set_data(scan[:, 0], scan[:, 1])
        traj = np.asarray(self.slam.trajectory[-500:], float)
        if len(traj):
            tr = self.rel(self.frame.to_map(traj), robot, R)
            self.traj.set_data(tr[:, 0], tr[:, 1])
        fwd = (np.array([[np.cos(row["robot_heading"]), np.sin(row["robot_heading"])]]) @ R.T)[0] * 0.8
        self.heading.set_data([0, fwd[0]], [0, fwd[1]])
        tx = self.rel(self.m.tx_world, robot, R)[0]
        self.tx.set_data([tx[0]], [tx[1]])
        self.link.set_data([0, tx[0]], [0, tx[1]])
        if row["status"] == "NLoS" and state.get("nlos_belief") is not None:
            from scipy import ndimage

            cells = self.rel(localizer.cells, robot, R)
            img = np.zeros(n * n)
            idx = np.clip(((cells + v) / (2 * v) * n).astype(int), 0, n - 1)
            np.maximum.at(img, idx[:, 1] * n + idx[:, 0], state["nlos_belief"] / max(state["nlos_belief"].max(), 1e-12))
            size = max(1, int(n * LOCAL_CELL / (2 * v)))
            heat = ndimage.grey_dilation(img.reshape(n, n), size=(size, size))
            self.heat.set_data(np.ma.masked_where(heat < 0.05, heat))        # only likely cells are tinted
            self.heat.set_alpha(0.65)
        else:
            self.heat.set_alpha(0.0)
        for patch in self.cells_patch:
            patch.set_visible(False)
        if row["status"] != "none":
            if row["status"] == "NLoS" and state.get("nlos_belief") is not None:
                keys = np.floor(localizer.cells).astype(int)               # pool 0.5 m belief into 1 m cells
                uniq, inv = np.unique(keys, axis=0, return_inverse=True)
                mass = np.bincount(inv.ravel(), state["nlos_belief"], minlength=len(uniq))
                top = uniq[np.argsort(-mass)[:3]]
            else:
                top = np.floor([[row["est_x"], row["est_y"]]]).astype(int)
            for patch, (cx, cy) in zip(self.cells_patch, top):
                corners = np.array([[cx, cy], [cx + 1, cy], [cx + 1, cy + 1], [cx, cy + 1]], float)
                patch.set_xy(self.rel(corners, robot, R))
                patch.set_edgecolor("#16a34a" if row["status"] == "LoS" else "#dc2626")
                patch.set_visible(True)
        if row["present"]:
            tp = self.rel([row["true_x"], row["true_y"]], robot, R)[0]
            self.true.set_data([tp[0]], [tp[1]])
        else:
            self.true.set_data([], [])
        if row["status"] != "none":
            ep = self.rel([row["est_x"], row["est_y"]], robot, R)[0]
            col = "#16a34a" if row["status"] == "LoS" else "#dc2626"
            self.est.set_data([ep[0]], [ep[1]])
            self.est.set_color(col)
            self.est_line.set_data([0, ep[0]], [0, ep[1]])
            self.est_line.set_color(col)
            self.label.set_position((ep[0] + 0.3, ep[1] + 0.3))
            self.label.set_text(f"{row['status']}{' (' + row['source'] + ')' if row['status'] == 'NLoS' else ''}  {row['dist']:.1f} m")
            self.label.set_color(col)
        else:
            self.est.set_data([], [])
            self.est_line.set_data([], [])
            self.label.set_text("")
        truth = ("nobody in the area" if not row["present"] else
                 f"{'LoS' if row['true_los'] else 'NLoS'}  {row['true_dist']:.1f} m"
                 + ("\n  (near Tx-robot link)" if row["near_link"] else ""))
        mode = ("driving" if row["stop"] < 0 else
                "at patrol stop" if row.get("stop_kind", 0) == 0 else "sensing pause")
        pipeline = ("no person" if row["status"] == "none" else f"{row['status']}  {row['dist']:.2f} m  ({row['source']})")
        lidar_text = "person seen" if row["status"] == "LoS" else "nobody visible"
        robot_text = ("no reading (Rx moving)" if row["stop"] < 0 else
                      f"collecting still CSI {min(row['still_s'] or 0, 4.0):.1f}/4.0 s" if row["csi_b"] is None else
                      f"{row['csi_b']:.2f} " + ("PERSON" if row["csi_b"] >= 0.5 and (row["csi_motion"] or 0) > CSI_MOTION_GATE
                                                else "ignored: nothing moving" if row["csi_b"] >= 0.5 else "no"))
        self.text.set_text(
            f"PATROL   t = {t:6.1f} s   robot {mode}\n"
            f"robot (SLAM map): {robot[0]:6.2f}, {robot[1]:6.2f}\n\n"
            f"SENSORS\n  LiDAR (always):   {lidar_text}\n  CSI (Tx->robot):  {robot_text}\n\n"
            f"FUSED RESULT\n  {pipeline}\n\n"
            f"TRUTH\n  {truth}\n\n"
            "LoS       = LiDAR sees the person\n"
            "NLoS      = person behind wall/obstacle\n"
            " csi      : CSI senses a moving person\n"
            "            (robot still: stop or pause)\n"
            " tracked  : LiDAR lost them < 5 s ago")
        self.ax.set_title(f"Robot-centred SLAM map ({'map axes' if self.args.frame == 'map' else 'heading up'})"
                          "  ·  robot at (0, 0)")
        if state.get("scores"):
            self.history += state["scores"]
            state["scores"] = []
        self.history = [h for h in self.history if h[0] > t - 60]
        if self.history:
            h = np.array(self.history)
            gaps = np.flatnonzero(np.diff(h[:, 0]) > 1.0) + 1                # CSI paused while driving: break the lines
            h = np.insert(h, gaps, np.nan, axis=0)
            self.l3.set_data(h[:, 0], h[:, 3])
            self.l1.set_data(h[:, 0], h[:, 1])
            self.l2.set_data(h[:, 0], h[:, 2])
        st, ev, dr, co = (np.array(a[-400:]) for a in (self.scan_t, self.scan_ev, self.scan_drive, self.scan_collect))
        if len(st):
            self.l0.set_data(st, ev)
            for art in self.shade or []:
                art.remove()
            self.shade = [self.prob.fill_between(st, -0.03, 1.05, where=dr.astype(bool), color="#9ca3af",
                                                 alpha=0.25, step="post", linewidth=0),
                          self.prob.fill_between(st, -0.03, 1.05, where=co.astype(bool), color="#fde68a",
                                                 alpha=0.5, step="post", linewidth=0)]
        self.prob.set_xlim(max(0, t - 60), max(60, t))
        if self.args.snapshot_dir and i in self.args.snapshot_scans:
            self.fig.savefig(Path(self.args.snapshot_dir) / f"robot_rx_{i:05d}.png", dpi=80)
        self.plt.pause(0.001)
        return True


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mission", type=Path, default=Path("datasets/robot_rx/area1_mission.npz"))
    parser.add_argument("--checkpoints", type=Path, default=Path("slam_out"))
    parser.add_argument("--out", type=Path, default=Path("slam_out/robot_rx"))
    parser.add_argument("--no-gui", dest="gui", action="store_false")
    parser.add_argument("--frame", choices=("map", "heading"), default="map",
                        help="map: robot at (0,0) with map axes; heading: robot at (0,0) facing up")
    parser.add_argument("--view", type=float, default=9.0, help="half-width of the robot-centred view (m)")
    parser.add_argument("--speed", type=float, default=2.0, help="draw every n-th scan (larger = faster)")
    parser.add_argument("--nlos-estimator", choices=("track", "occluded", "localizer"), default="track",
                        help="where an NLoS person is: LiDAR track + occlusion (default), uniform over occluded cells, "
                             "or the room-trained cell scorer (does not transfer to building scale)")
    parser.add_argument("--snapshot-dir", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--snapshot-scans", type=int, nargs="*", default=[], help=argparse.SUPPRESS)
    args = parser.parse_args()
    if not args.mission.is_file():
        parser.error(f"{args.mission} missing: run python -m simulation.s3dis_robot_mission first")
    torch.set_num_threads(2)
    rows, info = run(args)
    summary = summarize(rows)
    summary.update(info)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "metrics.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    with (args.out / "timeline.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps(summary, indent=2))
    print(f"Saved {args.out / 'metrics.json'} and {args.out / 'timeline.csv'}")
    if args.gui:
        import matplotlib.pyplot as plt

        if plt.get_fignums():                     # patrol finished: keep the last frame open
            plt.ioff()
            plt.show()


if __name__ == "__main__":
    main()
