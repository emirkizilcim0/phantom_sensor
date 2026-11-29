"""Robot-carried receiver: LiDAR SLAM + CSI person sensing with robot->person distance and LoS / NLoS.

A fixed ESP32 transmitter (Tx) is on a wall; the robot carries the LiDAR and an ESP32 receiver (Rx).
The mission file comes from ``python -m simulation.s3dis_robot_mission`` (S3DIS floor plan, Sionna
CSI, simulated RPLIDAR scans + wheel odometry). The runtime only uses what a real robot has: scans,
odometry, CSI and the Tx position registered on the map. The ground truth in the file is used only
for the comparison overlay and the metrics.

    python slam/robot_rx_slam.py                                   # live robot-centred view
    python slam/robot_rx_slam.py --frame heading                    # robot at (0,0) facing up
    python slam/robot_rx_slam.py --no-gui --out slam_out/robot_rx  # metrics + CSV only

Pipeline (slam/person_fusion.py, shared with the drivable simulator slam/robot_rx_pygame.py), with
ZERO PRIOR: no floor plan, no earlier mapping run, no empty-building recording. The only setup inputs
are the robot's start pose and the Tx (laptop) position.

1. SLAM (slam/scan_matching_slam.py) starts with the first scan and maps while the robot patrols.
2. Every scan:
   * a DR-SPAAM-style network (models/lidar_person_detector.py) proposes person candidates;
   * the human presence network (models/human_presence_net.py) decides whether someone is there;
   * the human localization network (models/human_localization_net.py) decides where, and whether the
     LiDAR can see them there -> LoS or NLoS.
   Both decision networks see a live map built from this robot's own scans, the current scan, the
   candidates, the robot, the Tx and the Wi-Fi input.
3. While the robot stands still (stops and short sensing pauses): the reference-free Wi-Fi network
   (models/csi_presence_free.py) turns the latest 4 s of Tx -> robot CSI into P(person) and an
   embedding every 0.25 s. A moving receiver cannot sense, so there is no Wi-Fi input while driving.
4. Display: the live SLAM map around the robot with the robot at (0, 0).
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
from models.room_calibration import MOTION_LIMIT, calibration_motion  # noqa: E402
from models.transfer_room_localizer import CELL_M, GridTracker, empty_reference  # noqa: E402
from person_fusion import HISTORY, HOP, PersonFusion, scaled  # noqa: E402,F401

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


# --------------------------------------------------------------------------- LiDAR person detection
def person_clusters(points, ranges, prior, robot_xy):
    """The previous hand-made rule, kept as the baseline for models/lidar_person_detector.py's evaluation.
    Dynamic points (known-free in the prior map, >= 0.25 m from any obstacle) grouped into person-sized blobs."""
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


class StartFrame:
    """SLAM frame = the robot's start pose; map frame = the frame the start pose and the Tx are given in.
    The only setup knowledge: where the robot starts (and where the Tx is)."""

    def __init__(self, start_pose):
        self.x0, self.y0, self.h0 = (float(v) for v in start_pose)
        self.c, self.s = np.cos(self.h0), np.sin(self.h0)

    def to_map(self, xy):
        xy = np.atleast_2d(xy)
        return np.column_stack([self.x0 + self.c * xy[:, 0] - self.s * xy[:, 1], self.y0 + self.s * xy[:, 0] + self.c * xy[:, 1]])

    def to_slam(self, xy):
        d = np.atleast_2d(xy) - [self.x0, self.y0]
        return np.column_stack([self.c * d[:, 0] + self.s * d[:, 1], -self.s * d[:, 0] + self.c * d[:, 1]])

    def heading(self, pose):
        return float((pose[2] + self.h0 + np.pi) % (2 * np.pi) - np.pi)


# --------------------------------------------------------------------------- mapping run (training data only)
def mapping_run(mission_path, z, slam=None, view=None):
    """Mapping run (calibration; the building is empty), cached next to the mission file.
    Returns the SLAM object and the SLAM -> map frame. Also used to build the networks' training inputs."""
    slam = slam or ScanMatchingSlam()
    cache = Path(mission_path).with_suffix(".slam_cache.npz")
    n_map = len(z["mapping_angles"])
    cached = cache.is_file() and cache.stat().st_mtime > Path(mission_path).stat().st_mtime
    if cached:
        with np.load(cache) as c:
            cached = {"hits", "pose", "logodds", "scans", "trajectory", "est"} <= set(c.files)
    if cached:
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
    return slam, Frame(fit_transform(np.array(est)[:, :2], z["mapping_pose"][:, :2]))


# --------------------------------------------------------------------------- main loop
def run(args):
    mission = Mission(args.mission)
    z = mission.z
    slam = ScanMatchingSlam()
    view = Viewer(args, mission, None, slam) if args.gui else None   # open the window right away

    # ---------------- zero prior: no mapping run, no floor plan, no empty recording. SLAM starts with the
    # patrol; the only setup inputs are where the robot starts and where the Tx (laptop) is.
    frame = StartFrame(z["patrol_pose"][0])
    if view is not None:
        view.frame = frame
    tx = mission.tx_world
    sense_len = z.get("sense_len", np.full(len(z["sense_csi"]), z["sense_csi"].shape[1]))
    kinds = z.get("stop_kind", np.zeros(len(z["sense_csi"]), int))
    bad, slam_err = [], []
    fusion = PersonFusion(args.checkpoints, z["patrol_pose"][0][:2], tx)
    scan_dt = 1.0 / float(z["scan_hz"])

    # ---------------- 2. patrol
    rows, at = [], dict(stop=None, done=0, scores=[])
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
        heading = frame.heading(pose)
        pts, _ = slam.scan_points(pose, z["patrol_angles"][i], z["patrol_dists"][i])
        pts = frame.to_map(pts)
        fwd_mm, turn_deg = z["patrol_odom"][i][:2]                    # wheel odometry: is the robot moving?
        moving = abs(fwd_mm) > 4 or abs(turn_deg) > 0.3

        # ---- CSI first (so this scan's network step sees the newest CSI), then the networks
        s, t_a = stop_at(t)
        sensing = False
        if s is not None and s not in bad:
            if at["stop"] != s:
                at = dict(stop=s, done=0, scores=[])
                fusion.csi_start(robot)
            k = int((t - t_a) * mission.fs)
            ends = np.arange(HISTORY, min(k, int(sense_len[s])) + 1, HOP)
            for end in ends[at["done"]:]:
                score = fusion.csi_window(float(t_a + end / mission.fs), z["sense_csi"][s][end - HISTORY:end])
                at["scores"].append((t_a + end / mission.fs, score, np.nan, score))
            at["done"] = len(ends)
            sensing = len(ends) > 0
        elif at["stop"] is not None:
            fusion.csi_stop()
            at = dict(stop=None, done=0, scores=[])
        fusion.scan(float(t), scan_dt, z["patrol_angles"][i], z["patrol_dists"][i], robot, heading, moving)


        rep = fusion.report(float(t), robot)
        est_xy = rep["est"]
        robot_true = z["patrol_pose"][i][:2]
        slam_err.append(float(np.linalg.norm(robot - robot_true)))
        person_true = z["patrol_human_xy"][i]
        present = bool(z["patrol_human_present"][i])
        score = fusion.csi["score"] if sensing else None
        rows.append(dict(
            t=float(t), stop=-1 if s is None else int(s), sensing=bool(sensing),
            robot_x=float(robot[0]), robot_y=float(robot[1]), robot_heading=heading, status=rep["status"],
            source=rep["source"], stop_kind=-1 if s is None else int(kinds[s]),
            still_s=None if s is None else float(t - t_a),
            est_x=None if est_xy is None else float(est_xy[0]), est_y=None if est_xy is None else float(est_xy[1]),
            dist=rep["dist"], spread=rep["spread"], lidar_score=fusion.detection_score,
            p_nobody=float(rep["probs"][0]), p_los=float(rep["probs"][1]), p_nlos=float(rep["probs"][2]),
            p_visible=float(rep["p_visible"]), p_person=float(rep["p_person"]),
            csi_b=score, csi_final=score, present=present,
            true_x=float(person_true[0]), true_y=float(person_true[1]),
            true_dist=float(np.linalg.norm(person_true - robot_true)) if present else None,
            true_los=bool(mission.truth_los(robot_true, person_true)) if present else None,
            near_link=near_link(tx, robot_true, person_true) if present else None))
        if view is not None:
            view.add_scan(t, np.nan if score is None else score, s is None, s is not None and not sensing,
                          scaled(float(rep["p_person"]), fusion.threshold))
            try:
                if not view.draw(i, t, robot, pts, rows[-1], fusion, at):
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
        if i % 250 == 0:
            print(f"  patrol: scan {i}/{len(z['patrol_times'])}", flush=True)
    slam_err = np.asarray(slam_err)
    return rows, dict(slam_err_mean_m=float(slam_err.mean()), slam_err_p95_m=float(np.percentile(slam_err, 95)),
                      zero_prior=True)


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
    out["nlos_reported_when_truth_nlos"] = frac(present & ~los, st == "NLoS")
    out["share_of_time_csi_sensing"] = round(float(sensing.mean()), 4)
    out["nlos_reported_when_truth_nlos_while_sensing"] = frac(sensing & present & ~los, st == "NLoS")
    out["nlos_reported_when_truth_nlos_while_driving"] = frac(~sensing & present & ~los, st == "NLoS")
    out["person_reported_when_present"] = frac(present, st != "none")
    called = np.array([r["csi_final"] is not None and r["csi_final"] >= 0.5 for r in rows])
    out["csi_says_person_when_present_while_sensing"] = frac(sensing & present, called)
    out["csi_says_person_when_nobody_while_sensing"] = frac(sensing & ~present, called)
    out["csi_says_person_when_near_link_while_sensing"] = frac(sensing & present & near, called)
    out["nlos_reported_in_link_zone_while_sensing"] = frac(sensing & present & ~los & near, st == "NLoS")
    out["false_report_when_nobody_present"] = frac(~present, st != "none")
    out["false_report_when_nobody_present_during_stops"] = frac(sensing & ~present, st != "none")
    reported = (st != "none") & present
    out["los_nlos_label_correct_when_reported"] = frac(reported, (st == "LoS") == los)
    nl = (st == "NLoS") & present
    out["nlos_distance_median_abs_error_m"] = None if not nl.any() else round(float(np.nanmedian(err[nl])), 3)
    out["nlos_position_median_error_m"] = None if not nl.any() else round(float(np.median(
        [np.hypot(r["est_x"] - r["true_x"], r["est_y"] - r["true_y"]) for r in rows
         if r["status"] == "NLoS" and r["present"]])), 3)
    for name, when in (("while_sensing", True), ("while_driving", False)):
        err = [np.hypot(r["est_x"] - r["true_x"], r["est_y"] - r["true_y"]) for r in rows
               if r["status"] == "NLoS" and r["present"] and bool(r["sensing"]) == when]
        out[f"nlos_position_median_error_m_{name}"] = round(float(np.median(err)), 3) if err else None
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
        self.prob.set_title("Presence network (green) and the CSI models feeding it", fontsize=9)
        self.l1, = self.prob.plot([], [], color="#3259ba", lw=1.0, label="_nolegend_")
        self.l2, = self.prob.plot([], [], color="#d18a11", lw=1.0, label="_nolegend_")
        self.l0, = self.prob.plot([], [], color="#8b5cf6", lw=1.4, label="reference-free Wi-Fi network")
        self.l3, = self.prob.plot([], [], color="#087f69", lw=2.6, label="Human (final): presence network P(person)")
        self.prob.axhline(0.5, ls=":", color="#526175", lw=1)
        self.prob.fill_between([], [], [], color="#9ca3af", alpha=0.25, label="robot driving: Rx moving, no CSI reading")
        self.prob.legend(loc="upper left", fontsize=7, ncol=3)
        self.prob.set_ylim(-0.03, 1.3)
        self.history, self.scan_t, self.scan_ev, self.scan_drive, self.scan_collect = [], [], [], [], []
        self.scan_person = []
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

    def add_scan(self, t, evidence, driving, collecting=False, person=np.nan):
        """Called on every scan (also skipped frames) so the graph is continuous."""
        self.scan_person.append(person)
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

    def draw(self, i, t, robot, pts, row, fusion, at):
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
        tracker = fusion
        for patch in self.cells_patch:
            patch.set_visible(False)
        if row["status"] == "NLoS":
            from scipy import ndimage

            belief = tracker.belief
            cells = self.rel(tracker.cells, robot, R)
            img = np.zeros(n * n)
            idx = np.clip(((cells + v) / (2 * v) * n).astype(int), 0, n - 1)
            np.maximum.at(img, idx[:, 1] * n + idx[:, 0], belief / max(belief.max(), 1e-12))
            size = max(1, int(n * tracker.cell / (2 * v)))
            heat = ndimage.grey_dilation(img.reshape(n, n), size=(size, size))
            self.heat.set_data(np.ma.masked_where(heat < 0.05, heat))        # only likely cells are tinted
            self.heat.set_alpha(0.65)
            mass = np.bincount(tracker.region_index, weights=belief, minlength=len(tracker.regions))
            top = tracker.regions[np.argsort(-mass)[:3]]
        else:
            self.heat.set_alpha(0.0)
            top = np.floor([[row["est_x"], row["est_y"]]]).astype(int) if row["status"] == "LoS" else []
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
            unc = f" +-{row['spread']:.1f}" if row["status"] == "NLoS" else ""
            self.label.set_text(f"{row['status']} ({row['source']})  {row['dist']:.1f}{unc} m")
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
        pipeline = ("no person" if row["status"] == "none" else
                    f"{row['status']}  {row['dist']:.2f} m  ({row['source']})")
        lidar_text = ("no candidate" if row["lidar_score"] is None else f"best candidate {row['lidar_score']:.2f}")
        nets = (f"P(person) {row['p_person']:.2f}   P(visible at position) {row['p_visible']:.2f}")
        robot_text = ("no reading (Rx moving)" if row["stop"] < 0 else
                      f"collecting still CSI {min(row['still_s'] or 0, 4.0):.1f}/4.0 s" if row["csi_b"] is None else
                      f"{row['csi_b']:.2f} " + ("PERSON" if row["csi_b"] >= 0.5 else "no moving person"))
        self.text.set_text(
            f"PATROL   t = {t:6.1f} s   robot {mode}\n"
            f"robot (SLAM map): {robot[0]:6.2f}, {robot[1]:6.2f}\n\n"
            f"INPUT MODELS\n  LiDAR DR-SPAAM:  {lidar_text}\n  Wi-Fi network:   {robot_text}\n\n"
            f"PRESENCE + LOCALIZATION NETWORKS\n  {nets}\n\n"
            f"FUSED RESULT\n  {pipeline}\n\n"
            f"TRUTH\n  {truth}\n\n"
            "person / none: presence network\n"
            "where + LoS/NLoS: localization network\n"
            "zero prior: no floor plan, no survey\n"
            "orange = its heatmap (NLoS)\n"
            "+- = spread of the heatmap")
        self.ax.set_title(f"Robot-centred SLAM map ({'map axes' if self.args.frame == 'map' else 'heading up'})"
                          "  ·  robot at (0, 0)")
        if at.get("scores"):
            self.history += at["scores"]
            at["scores"] = []
        self.history = [h for h in self.history if h[0] > t - 60]
        if self.history:
            h = np.array(self.history, float)
            gaps = np.flatnonzero(np.diff(h[:, 0]) > 1.0) + 1                # CSI paused while driving: break the lines
            h = np.insert(h, gaps, np.nan, axis=0)
            self.l1.set_data(h[:, 0], h[:, 1])
            self.l2.set_data(h[:, 0], h[:, 2])
        st, ev, dr, co, pp = (np.array(a[-400:]) for a in (self.scan_t, self.scan_ev, self.scan_drive,
                                                           self.scan_collect, self.scan_person))
        if len(st):
            self.l0.set_data(st, ev)
            self.l3.set_data(st, pp)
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
