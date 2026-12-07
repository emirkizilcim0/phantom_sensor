"""Person sensing for one fixed Tx, one robot-carried Rx and the robot's LiDAR, with nothing known about
the building beforehand: every decision by a network.

The mission replay (slam/robot_rx_slam.py) and the drivable simulator (slam/robot_rx_interactive.py,
the window is slam/robot_rx_pygame.py) both use this module. Nothing here reads the ground truth, and
nothing needs a floor plan, an earlier mapping run or an empty-building recording. The only setup
inputs are where the robot starts and where the Tx (the laptop) is.

Models, all trained in this repository:

Evidence
    DR-SPAAM-style LiDAR network (models/lidar_person_detector.py, after
    RWTHVision/2D_lidar_person_detection): person candidates with scores in every scan.
    Reference-free Wi-Fi network (models/csi_presence_free.py): while the robot stands still, P(person)
    and an 8-value embedding from the latest 4 s of Tx -> robot CSI alone, every 0.25 s.

Decisions
    Human presence network (models/human_presence_net.py): every scan, P(someone in the area).
    Human localization network (models/human_localization_net.py): every scan, a heatmap over 0.25 m
    cells plus a "nobody" score (where, and P(someone)), a sub-cell offset, and P(visible) per cell:
    LoS or NLoS at the person's position.
    Presence = the two networks' P(someone) averaged (an ensemble of both decision networks), against a
    threshold chosen on the validation missions (slam_out/presence_fusion.json).
    Post-processing (models/post_filter.py), used when slam_out/post_filter.json exists (installed only if
    models/post_gate.py found it better): several trained copies of each network averaged, a tracking
    filter on the heatmap (a person walks, cannot be inside a wall) and a smoothed vote.

Both decision networks see a 20 m x 20 m grid around the start: a live map built from this robot's own
scans so far, the current scan, the DR-SPAAM candidates, robot, Tx and link, plus the Wi-Fi vector.
Their ConvGRU memory (as in Deep Tracking) keeps people the LiDAR no longer sees. Arithmetic on the
outputs gives the distance to the robot and the heatmap's spread (the "+-").
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from models.tracking_common import (CANVAS, CELL, MAX_CANDIDATES, Grid, frame_grid, idle_vector, lidar_planes,
                                    live_map, place)

HISTORY, HOP = 400, 25      # Wi-Fi decision: the latest 4 s (100 Hz), every 0.25 s
EXTENT = 20.0               # metres: the grid around the robot's start position
SOURCE = "AI"               # every report comes from the presence and localization networks
FUSION = "presence_fusion.json"   # ensemble threshold and visible-person rule, chosen on validation
POST = "post_filter.json"         # optional: copies + tracking filter + smoothed vote (models/post_gate.py)


def scaled(p, threshold):
    """A score re-expressed so that 0.5 is that model's own decision threshold (for plots)."""
    p, t = np.clip(p, 1e-6, 1 - 1e-6), np.clip(threshold, 1e-6, 1 - 1e-6)
    return float(1 / (1 + np.exp(-(np.log(p / (1 - p)) - np.log(t / (1 - t))))))


class PersonFusion:
    """Call ``scan`` for every LiDAR scan, ``csi_start`` / ``csi_window`` / ``csi_stop`` around each still
    period, and ``report`` for the result."""

    def __init__(self, checkpoints, start_xy, tx_xy):
        from models.csi_presence_free import ReferenceFreeCSI
        from models.human_localization_net import HumanLocalization
        from models.human_presence_net import HumanPresence
        from models.lidar_person_detector import LidarPersonDetector

        ck = Path(checkpoints)
        self.tx = np.asarray(tx_xy, float)[:2]
        self.lidar_model = LidarPersonDetector(ck / "lidar_person.pt")
        self.csi_net = ReferenceFreeCSI(ck / "csi_presence_free.pt")
        self.presence = HumanPresence(ck / "human_presence_net.pt")
        self.localization = HumanLocalization(ck / "human_localization_net.pt")
        rule = json.loads((ck / FUSION).read_text(encoding="utf-8")) if (ck / FUSION).is_file() else {}
        self.threshold = float(rule.get("threshold", 0.5))
        self.visible_report = float(rule.get("visible_report", 1.01))
        self.post = None
        if (ck / POST).is_file():
            from models.post_filter import TrackFilter
            cfg = json.loads((ck / POST).read_text(encoding="utf-8"))
            self.presence_copies = [HumanPresence(Path(p)) for p in cfg["presence"]]
            self.localization_copies = [HumanLocalization(Path(p)) for p in cfg["localization"]]
            self.post = TrackFilter(cfg["lam"], cfg["blur_cells"], cfg["radius_m"], cfg["ema"],
                                    drop_k=cfg.get("drop_k", 1), drop_a=cfg.get("drop_a", 0.0))
            self.threshold, self.visible_report = float(cfg["threshold"]), float(cfg["visible_report"])
        self.p_person = self.p_presence_net = self.p_localization_net = 0.0
        sx, sy = np.asarray(start_xy, float)[:2]
        self.grid = Grid((sx - EXTENT / 2, sy - EXTENT / 2, sx + EXTENT / 2, sy + EXTENT / 2))
        h, w = self.grid.shape
        self.canvas = max(CANVAS, int(np.ceil(max(h, w) / 8) * 8))
        self.crop = ((self.canvas - h) // 2, (self.canvas - w) // 2, h, w)
        self.cells, self.cell = self.grid.centres.reshape(-1, 2), CELL
        self.regions, self.region_index = np.unique(np.floor(self.cells).astype(int), axis=0, return_inverse=True)
        self.region_index = self.region_index.ravel()
        self.hits = np.zeros(self.grid.shape, np.int32)               # the live map: LiDAR hits per cell
        self.free = np.zeros(self.grid.shape, np.int32)               # and beams passing through
        self.csi, self.detection_score, self.best_candidate = None, None, None
        self.probs = np.array([1.0, 0.0, 0.0])
        self.belief = np.full(len(self.cells), 1 / len(self.cells))
        self.position, self.spread, self.p_visible = self.cells[len(self.cells) // 2], np.inf, 0.0

    # ------------------------------------------------------------------ every LiDAR scan
    def scan(self, t, dt, angles, dists, robot, heading, moving):
        from models.human_localization_net import decode
        from models.lidar_person_detector import to_world

        robot = np.asarray(robot, float)
        xy, scores = self.lidar_model.candidates(angles, dists, heading)
        world = to_world(xy, robot, heading)[:MAX_CANDIDATES]
        cands = np.c_[world, scores[:MAX_CANDIDATES]] if len(world) else np.zeros((0, 3))
        self.detection_score = float(scores[0]) if len(scores) else None
        self.best_candidate = world[0].copy() if len(world) else None     # where that most person-like shape is
        lidar = lidar_planes(self.grid, robot, heading, angles, dists)
        self.free += lidar[0]
        self.hits += lidar[1]
        streaming = self.csi is not None
        grid = frame_grid(self.grid, live_map(self.hits, self.free), lidar, cands, robot, self.tx,
                          self.csi["rx"] if streaming else None)
        if streaming and self.csi["vec"] is not None:
            vec = self.csi["vec"].copy()
            vec[-1] = float(moving)
        else:
            vec = idle_vector(moving)
        g = place(grid, self.canvas, self.crop[0], self.crop[1])
        if self.post is not None:
            self._post_step(g, vec)
            return
        self.probs = self.presence.step(g, vec)
        heat, off, vis, p_loc = self.localization.step(g, vec, self.crop)
        self.position, p, self.spread, self.p_visible = decode(heat, off, vis, self.grid.origin)
        self.belief = p.ravel()
        self.p_presence_net, self.p_localization_net = 1 - float(self.probs[0]), float(p_loc)
        self.p_person = 0.5 * self.p_presence_net + 0.5 * self.p_localization_net   # vote of both networks

    def _post_step(self, g, vec):
        """Copies averaged (as models/post_filter.ensemble), then the tracking filter and the smoothed vote."""
        import torch

        self.probs = np.mean([n.step(g, vec) for n in self.presence_copies], 0)
        cells, p_nob, vis, off = [], [], [], []
        for n in self.localization_copies:
            heat, o, v, _ = n.step(g, vec, self.crop)
            nobody_logit = n.last_nobody
            allz = torch.cat([torch.as_tensor(heat).float().flatten(), torch.tensor([nobody_logit])]).softmax(0).numpy()
            p_nob.append(allz[-1])
            cells.append(allz[:-1].reshape(heat.shape) / max(1e-6, 1 - allz[-1]))
            vis.append(1 / (1 + np.exp(-np.asarray(v, float))))
            off.append(np.asarray(o, float))
        p_nobody = float(np.mean(p_nob))
        self.p_presence_net, self.p_localization_net = 1 - float(self.probs[0]), 1 - p_nobody
        vote = 0.5 * self.p_presence_net + 0.5 * self.p_localization_net
        occ = live_map(self.hits, self.free)[0] > 0
        self.position, post, self.spread, self.p_visible, self.p_person = self.post.step(
            np.mean(cells, 0), np.mean(vis, 0), np.mean(off, 0), occ, vote, self.grid.origin)
        self.belief = post.ravel()

    # ------------------------------------------------------------------ Wi-Fi (robot still)
    def csi_start(self, rx_xy, empty_packets=None):
        """The robot stopped here. ``empty_packets`` is accepted for old callers and ignored: no reference."""
        self.csi = dict(rx=np.asarray(rx_xy, float)[:2], vec=None, score=None, person=False)

    def csi_window(self, t, window):
        """One 0.25 s update from the latest 4 s of CSI ([400, 52] amplitudes)."""
        from models.csi_presence_free import band_powers

        p, emb = self.csi_net(window)
        self.csi.update(vec=np.r_[1.0, p, emb, 0.0].astype(np.float32), score=p, person=p >= self.csi_net.threshold,
                        bands=band_powers(window))
        return p

    def csi_stop(self):
        self.csi = None

    # ------------------------------------------------------------------ the networks' answer
    def report(self, t, robot):
        # Both decision networks vote (mean P(someone)); a person the localization network is sure it sees
        # is also reported when the rule chosen on validation keeps that (visible_report).
        present = self.p_person >= self.threshold or self.p_visible >= self.visible_report
        status = "none" if not present else ("LoS" if self.p_visible >= 0.5 else "NLoS")
        out = dict(status=status, source=SOURCE if present else "", est=None, dist=None, spread=None,
                   region=None, mass=None, probs=self.probs.copy(), p_visible=self.p_visible,
                   p_person=self.p_person, p_presence_net=self.p_presence_net,
                   p_localization_net=self.p_localization_net)
        if present:
            est = self.position
            near = np.sum((self.cells - est) ** 2, axis=1) <= 1.0
            out.update(est=est, dist=float(np.linalg.norm(est - np.asarray(robot, float))), spread=self.spread,
                       region=np.floor(est).astype(int), mass=float(self.belief[near].sum()))
        return out
