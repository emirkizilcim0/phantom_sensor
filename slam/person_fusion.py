"""Model-based person sensing for one fixed Tx, one robot-carried Rx and the robot's LiDAR.

The mission replay (slam/robot_rx_slam.py) and the drivable simulator (slam/robot_rx_interactive.py,
the window is slam/robot_rx_pygame.py) both use this module, so they run the same models and the
same reporting rules. Nothing here reads the ground truth.

Models, all trained in this repository:

LiDAR, every scan
    models/lidar_person_detector.py: a DR-SPAAM-style network, re-implemented after
    RWTHVision/2D_lidar_person_detection. It finds the people LiDAR sees directly.

CSI, while the robot stands still
    The 3DO network and the multi-room detector feed models/robot_link_presence.py, a learned
    head that also uses motion strength and changes shared across subcarriers. It outputs
    P(a moving person disturbs the Tx -> robot link). The head is what catches a person walking
    between the Tx and the Rx, which the two older models often missed.

Where, always
    PersonTracker, a Bayes filter over 0.25 m walkable cells:
    * walking model: the person walks at about 1 m/s, turns now and then, and cannot pass through
      walls (after t seconds unseen they can be about sqrt(t) m away, in walkable space only);
    * LiDAR detection: the belief collapses onto it;
    * LiDAR sees nobody: cells LiDAR can see become unlikely, because it would have seen the person;
    * CSI: the link-zone likelihood from models/link_zone_localizer.py, i.e. how close to the
      Tx -> Rx line the person probably is.

Reports
    LoS  (LiDAR model)  the detector sees the person: score >= 0.5, or seen in 2 of the last 3 scans.
    NLoS (CSI)          the robot is still, the CSI head says a person moves, and LiDAR sees nobody.
    NLoS (tracked)      no sensor sees the person now, but the last evidence is under 8 s old and
                        the tracker is still compact (spread under 2.5 m).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy import ndimage

HISTORY, HOP = 400, 25      # CSI decision: the latest 4 s (100 Hz), every 0.25 s
CELL = 0.25                 # tracker cell (m): small enough that 0.1-0.2 m walls separate rooms
WALK_SPEED = 1.0            # m/s, the walking model's speed scale
TURN_TIME = 1.0             # s a walker keeps going one way: spread^2 grows by speed^2 * TURN_TIME per second
MIX_PER_S = 0.01            # chance per second that the track is wrong (re-spread over free space)
LIDAR_P_DETECT = 0.85       # P(the LiDAR model reports a person standing where it can see)
LIDAR_RANGE = 10.0
LIDAR_CONFIDENT = 0.5       # a LiDAR detection this confident is reported at once; weaker ones need 2 of 3 scans
HOLD_S, HOLD_SPREAD_M = 8.0, 2.5


def scaled(p, threshold):
    """A model score re-expressed so that 0.5 is that model's own decision threshold (for plots)."""
    p, t = np.clip(p, 1e-6, 1 - 1e-6), np.clip(threshold, 1e-6, 1 - 1e-6)
    return float(1 / (1 + np.exp(-(np.log(p / (1 - p)) - np.log(t / (1 - t))))))


class PersonTracker:
    """Bayes filter over walkable cells. ``prior`` answers known_free / clearance / visible in map metres."""

    def __init__(self, prior, bounds, cell=CELL):
        x0, y0, x1, y1 = bounds
        xs, ys = np.arange(x0 + cell / 2, x1, cell), np.arange(y0 + cell / 2, y1, cell)
        self.shape, self.cell, self.prior = (len(ys), len(xs)), cell, prior
        gx, gy = np.meshgrid(xs, ys)
        self.cells = np.column_stack([gx.ravel(), gy.ravel()])
        self.free = prior.known_free(self.cells) & (prior.clearance(self.cells) > 0.15)
        self.uniform = self.free / self.free.sum()
        self.belief = self.uniform.copy()
        self.region_key = np.floor(self.cells).astype(int)       # 1 m regions (for the replay viewer)
        self.regions, self.region_index = np.unique(self.region_key, axis=0, return_inverse=True)
        self.region_index = self.region_index.ravel()

    def _blur(self, x, a):
        x = x.reshape(self.shape)
        k = [a, 1 - 2 * a, a]
        x = ndimage.correlate1d(x, k, axis=0, mode="constant")
        return ndimage.correlate1d(x, k, axis=1, mode="constant").ravel()

    def predict(self, dt):
        """Walking model: diffusion that stays inside walkable cells (mass reflects off walls)."""
        if dt <= 0:
            return
        var = WALK_SPEED ** 2 * TURN_TIME * dt / self.cell ** 2    # per-axis variance in cells^2
        n = int(np.ceil(var / 0.5))
        a = var / (2 * n)
        f = self.free.astype(float)
        stay = 1 - self._blur(f, a)                               # share that would enter a wall
        b = self.belief
        for _ in range(n):
            b = f * self._blur(b, a) + b * stay
        mix = min(1.0, MIX_PER_S * dt)
        self._set((1 - mix) * b + mix * self.uniform)

    def lidar(self, visible, detection=None, sigma=0.3):
        if detection is not None:
            like = np.exp(-0.5 * np.sum((self.cells - detection) ** 2, axis=1) / sigma ** 2) + 1e-6
        else:
            like = np.where(visible, 1 - LIDAR_P_DETECT, 1.0)
        self._set(self.belief * like, fallback=self.free & ~visible)

    def csi(self, factor):
        self._set(self.belief * factor)

    def _set(self, b, fallback=None):
        b = b * self.free
        total = b.sum()
        if total > 1e-12:
            self.belief = b / total
        else:
            base = self.free if fallback is None or not fallback.any() else fallback
            self.belief = base / base.sum()

    def estimate(self):
        """The most likely place: the peak of the belief smoothed over ~1 m, refined to the belief-weighted
        centre within 1 m of it. Also: overall spread (m), its 1 m region, and the mass within 1 m."""
        smooth = ndimage.gaussian_filter(self.belief.reshape(self.shape), 0.5 / self.cell, mode="constant").ravel()
        peak = self.cells[int(np.argmax(smooth * self.free))]
        near = np.sum((self.cells - peak) ** 2, axis=1) <= 1.0
        mass = float(self.belief[near].sum())
        est = self.belief[near] @ self.cells[near] / max(mass, 1e-12)
        spread = float(np.sqrt(self.belief @ np.sum((self.cells - est) ** 2, axis=1)))
        return est, spread, np.floor(est).astype(int), mass


class PersonFusion:
    """The whole person-sensing pipeline. Call ``scan`` for every LiDAR scan, and ``csi_start`` /
    ``csi_window`` / ``csi_stop`` around each still period; ``report`` gives the fused result."""

    def __init__(self, checkpoints, prior, bounds, tx_xy, csi_zones=True):
        from models.domain_presence import DomainPresence
        from models.lidar_person_detector import LidarPersonDetector
        from models.link_zone_localizer import LinkZoneModel
        from models.robot_link_presence import RobotLinkPresence
        from models.train_presence_3do import SupervisedPresenceModel

        ck = Path(checkpoints)
        self.ck, self.prior, self.tx = ck, prior, np.asarray(tx_xy, float)[:2]
        self._presence, self._detector = SupervisedPresenceModel, DomainPresence
        self.lidar_model = LidarPersonDetector(ck / "lidar_person.pt")
        self.head = RobotLinkPresence(ck / "robot_link_presence.npz")
        self.zones = LinkZoneModel(ck / "link_zone.npz") if csi_zones else None
        self.tracker = PersonTracker(prior, bounds)
        self.recent, self.detection, self.detection_score = [], None, None
        self.last_evidence, self._vis_at, self._visible = -np.inf, None, None
        self.csi = None

    # ------------------------------------------------------------------ LiDAR (every scan)
    def visible(self, robot):
        if self._vis_at is None or np.linalg.norm(robot - self._vis_at) > 0.05:
            vis = np.zeros(len(self.tracker.cells), bool)
            idx = np.flatnonzero(self.tracker.free & (np.linalg.norm(self.tracker.cells - robot, axis=1) < LIDAR_RANGE))
            vis[idx] = self.prior.visible(robot, self.tracker.cells[idx], max_range=LIDAR_RANGE)
            self._visible, self._vis_at = vis, np.array(robot, float)
        return self._visible

    def scan(self, t, dt, angles, dists, robot, heading):
        robot = np.asarray(robot, float)
        self.tracker.predict(dt)
        centres, scores = self.lidar_model.predict_map(angles, dists, robot, heading, self.prior)
        # Confirmed when the model is confident (>= 0.5), or reported someone within 1 m in one of the two
        # previous scans (chosen on the validation mission and simulated validation scans).
        confirmed, score = None, None
        for i in np.argsort(-scores):
            if scores[i] >= LIDAR_CONFIDENT or any(
                    len(old) and np.min(np.linalg.norm(old - centres[i], axis=1)) < 1.0 for old in self.recent):
                confirmed, score = centres[i], float(scores[i])
                break
        self.recent = (self.recent + [centres])[-2:]
        self.detection, self.detection_score = confirmed, score
        self.candidates = (centres, scores)
        self.tracker.lidar(self.visible(robot), confirmed)
        if confirmed is not None:
            self.last_evidence = t

    # ------------------------------------------------------------------ CSI (robot still)
    def csi_start(self, rx_xy, empty_packets):
        from models.link_zone_localizer import excess_path

        empty = np.asarray(empty_packets)
        self.head.start_stop(empty)
        self.csi = dict(rx=np.asarray(rx_xy, float)[:2], score=None, person=False, p3=None, det=None,
                        p3_model=self._presence(self.ck / "3do_presence.pt", empty_packets=empty),
                        det_model=self._detector(self.ck / "domain_presence_erm.pt", empty),
                        excess=excess_path(self.tracker.cells, self.tx, rx_xy))

    def csi_window(self, t, window):
        """One 0.25 s decision on the latest 4 s of CSI ([400, 52] amplitudes)."""
        c = self.csi
        p3 = float(c["p3_model"].predict_histories(window[None])[0][0])
        det = float(c["det_model"].predict_history(window))
        score = self.head.predict(window, p3, det)
        person = score >= self.head.threshold
        if self.zones is not None:
            self.tracker.csi(self.zones.likelihood(score, c["excess"]))
        if person:
            self.last_evidence = t
        c.update(score=score, person=person, p3=scaled(p3, c["p3_model"].threshold),
                 det=scaled(det, c["det_model"].threshold))
        return score

    def csi_stop(self):
        self.csi = None

    # ------------------------------------------------------------------ fused result
    def report(self, t, robot):
        robot = np.asarray(robot, float)
        est, spread, region, mass = self.tracker.estimate()
        out = dict(status="none", source="", est=None, dist=None, spread=None, region=None, mass=None)
        if self.detection is not None:
            out.update(status="LoS", source="LiDAR model", est=self.detection)
        elif self.csi is not None and self.csi["person"]:
            out.update(status="NLoS", source="CSI", est=est, spread=spread, region=region, mass=mass)
        elif t - self.last_evidence <= HOLD_S and spread <= HOLD_SPREAD_M:
            out.update(status="NLoS", source="tracked", est=est, spread=spread, region=region, mass=mass)
        if out["est"] is not None:
            out["dist"] = float(np.linalg.norm(out["est"] - robot))
        return out
