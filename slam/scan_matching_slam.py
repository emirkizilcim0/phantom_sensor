"""Small 2D LiDAR SLAM: wheel-odometry prediction + correlative scan-to-map matching + log-odds mapping.

Input per scan is exactly what an RPLIDAR and wheel encoders give: beam angles in degrees
(clockwise, RPLIDAR convention), ranges in millimetres, and the odometry increment
(forward distance in mm, counter-clockwise yaw change in degrees).

Why not BreezySLAM (slam/lidar_slam.py)? On the S3DIS Area_1 offices + corridor window its RMHC
scan matcher lost track (1-1.6 m mean pose error, several metres at the 95th percentile) whatever
the angle convention, odometry sign or search width, although the simulated scans themselves are
exact (100 % of end points within 8 cm of a mapped obstacle at the true pose). A long, featureless
corridor is a known weak case for random-search matchers. This matcher searches a fixed window
around the odometry prediction exhaustively and scores against a likelihood field, which is the
standard robust choice (as in Hector SLAM / Cartographer's real-time correlative matcher).

    slam = ScanMatchingSlam()
    pose = slam.update(angles_cw_deg, dists_mm, (forward_mm, yaw_deg))   # (x m, y m, heading rad)

The SLAM frame is right-handed and starts at the robot's first pose: (0, 0), heading 0 along +x.
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage


class ScanMatchingSlam:
    def __init__(self, size_m=60.0, res=0.05, max_range=11.5, sigma=0.05,
                 search_xy=0.20, search_deg=4.0, step_deg=0.5, l_occ=0.85, l_free=-0.4, l_clip=4.0,
                 field_every=3):
        self.res, self.n = res, int(round(size_m / res))
        self.offset = size_m / 2.0                    # SLAM (0, 0) sits at the grid centre
        self.max_range, self.sigma = max_range, sigma
        self.search_cells = int(round(search_xy / res))
        self.search_deg, self.step_deg = search_deg, step_deg
        self.l_occ, self.l_free, self.l_clip = l_occ, l_free, l_clip
        self.logodds = np.zeros((self.n, self.n), np.float32)
        self.hits = np.zeros((self.n, self.n), np.uint16)    # LiDAR returns per cell (thin obstacles survive)
        self.pose = np.zeros(3)
        self.trajectory = []
        self.field = None
        self.field_every, self.since_field, self.scans = field_every, 0, 0

    # ----------------------------------------------------------------- geometry helpers
    def to_cell(self, xy):
        """SLAM metres -> fractional (row, col)."""
        xy = np.asarray(xy, float)
        return (xy[..., 1] + self.offset) / self.res, (xy[..., 0] + self.offset) / self.res

    def pixel(self, xy):
        r, c = self.to_cell(xy)
        return (np.clip(np.floor(r).astype(int), 0, self.n - 1), np.clip(np.floor(c).astype(int), 0, self.n - 1))

    @staticmethod
    def beams(angles_cw_deg, dists_mm, max_range):
        a = -np.radians(np.asarray(angles_cw_deg, float))          # clockwise -> counter-clockwise
        r = np.asarray(dists_mm, float) / 1000.0
        ok = np.isfinite(r) & (r > 0.15) & (r < max_range)
        return a[ok], r[ok]

    def scan_points(self, pose, angles_cw_deg, dists_mm, max_range=None):
        """End points (SLAM metres) and ranges of every beam with a return."""
        a, r = self.beams(angles_cw_deg, dists_mm, max_range or self.max_range + 1)
        th = pose[2] + a
        return np.column_stack([pose[0] + r * np.cos(th), pose[1] + r * np.sin(th)]), r

    # ----------------------------------------------------------------- matching
    def _refresh_field(self):
        occupied = self.logodds > 0.5
        # exp(-16**2/2) rounds to zero in float32. Include every occupied
        # cell plus this margin, preserving the full EDT for an empty grid.
        roi = np.s_[:, :]
        if occupied.any():
            pad = int(np.ceil(16 * self.sigma / self.res))
            rows = np.flatnonzero(occupied.any(axis=1))
            cols = np.flatnonzero(occupied.any(axis=0))
            roi = np.s_[max(0, rows[0]-pad):rows[-1]+pad+1,
                        max(0, cols[0]-pad):cols[-1]+pad+1]
        dist = ndimage.distance_transform_edt(~occupied[roi]) * self.res
        self.field = np.zeros_like(occupied, dtype=np.float32)
        self.field[roi] = np.exp(-0.5 * (dist / self.sigma) ** 2)
        self.since_field = 0

    def _score_int(self, pose, a, r, dths):
        """Coarse search: integer cell shifts x rotation offsets -> (score, dth, drow, dcol)."""
        k = self.search_cells
        best = (-1.0, 0.0, 0, 0)
        for dth in dths:
            th = pose[2] + dth + a
            rr, cc = self.to_cell(np.column_stack([pose[0] + r * np.cos(th), pose[1] + r * np.sin(th)]))
            rr, cc = np.floor(rr).astype(int), np.floor(cc).astype(int)     # same cell rule as the map
            shifts = np.arange(-k, k + 1)
            R = np.clip(rr[None, :] + shifts[:, None], 0, self.n - 1)          # [S, N]
            C = np.clip(cc[None, :] + shifts[:, None], 0, self.n - 1)
            scores = self.field[R[:, None, :], C[None, :, :]].sum(-1)          # [S, S]
            i, j = np.unravel_index(int(np.argmax(scores)), scores.shape)
            if scores[i, j] > best[0]:
                best = (float(scores[i, j]), dth, int(shifts[i]), int(shifts[j]))
        return best

    def _bilinear(self, rr, cc):
        rr, cc = rr - 0.5, cc - 0.5                       # field values sit at cell centres
        r0, c0 = np.floor(rr).astype(int), np.floor(cc).astype(int)
        fr, fc = rr - r0, cc - c0
        r0, c0 = np.clip(r0, 0, self.n - 2), np.clip(c0, 0, self.n - 2)
        f = self.field
        return ((1 - fr) * (1 - fc) * f[r0, c0] + (1 - fr) * fc * f[r0, c0 + 1]
                + fr * (1 - fc) * f[r0 + 1, c0] + fr * fc * f[r0 + 1, c0 + 1])

    def _refine(self, pose, a, r):
        best, best_pose = -1.0, pose
        for dth in np.radians(np.linspace(-self.step_deg / 2, self.step_deg / 2, 5)):
            for dx in np.linspace(-self.res / 2, self.res / 2, 5):
                for dy in np.linspace(-self.res / 2, self.res / 2, 5):
                    p = pose + np.array([dx, dy, dth])
                    th = p[2] + a
                    rr, cc = self.to_cell(np.column_stack([p[0] + r * np.cos(th), p[1] + r * np.sin(th)]))
                    s = float(self._bilinear(rr, cc).sum())
                    if s > best:
                        best, best_pose = s, p
        return best_pose

    # ----------------------------------------------------------------- mapping
    def _integrate(self, pose, angles_cw_deg, dists_mm):
        a, r = self.beams(angles_cw_deg, dists_mm, self.max_range + 1)
        hit = r < self.max_range
        th = pose[2] + a
        steps = np.arange(0.0, self.max_range, self.res)
        # Free cells along every beam (up to one cell before the return).
        t = steps[None, :] * np.ones((len(r), 1))
        inside = t < (r[:, None] - self.res)
        fx = pose[0] + t * np.cos(th)[:, None]
        fy = pose[1] + t * np.sin(th)[:, None]
        fr, fc = self.pixel(np.stack([fx[inside], fy[inside]], -1))
        free = np.unique(fr * self.n + fc)
        er, ec = self.pixel(np.column_stack([pose[0] + r[hit] * np.cos(th[hit]), pose[1] + r[hit] * np.sin(th[hit])]))
        occ = np.unique(er * self.n + ec)
        flat = self.logodds.reshape(-1)
        free = np.setdiff1d(free, occ)
        flat[free] = np.maximum(flat[free] + self.l_free, -self.l_clip)
        flat[occ] = np.minimum(flat[occ] + self.l_occ, self.l_clip)
        hits = self.hits.reshape(-1)
        hits[occ] = np.minimum(hits[occ].astype(np.uint32) + 1, 65535)

    def update(self, angles_cw_deg, dists_mm, odom):
        """odom = (forward mm, counter-clockwise yaw deg) since the previous scan."""
        d, dth = float(odom[0]) / 1000.0, np.radians(float(odom[1]))
        mid = self.pose[2] + dth / 2
        predicted = self.pose + np.array([d * np.cos(mid), d * np.sin(mid), dth])
        if self.scans >= 3 and self.field is not None:
            a, r = self.beams(angles_cw_deg, dists_mm, self.max_range)
            if len(r) >= 30:
                dths = np.radians(np.arange(-self.search_deg, self.search_deg + 1e-9, self.step_deg))
                _, dbest, drow, dcol = self._score_int(predicted, a, r, dths)
                coarse = predicted + np.array([dcol * self.res, drow * self.res, dbest])
                predicted = self._refine(coarse, a, r)
        self.pose = predicted
        self.pose[2] = (self.pose[2] + np.pi) % (2 * np.pi) - np.pi
        self._integrate(self.pose, angles_cw_deg, dists_mm)
        self.scans += 1
        self.since_field += 1
        if self.field is None or self.since_field >= self.field_every:
            self._refresh_field()
        self.trajectory.append(self.pose[:2].copy())
        return self.pose.copy()

    # ----------------------------------------------------------------- map access
    def raw_map(self):
        """uint8 image like BreezySLAM's (0 = occupied, 127 = unknown, 255 = free), row = y."""
        return np.clip(127 - self.logodds * (127 / self.l_clip), 0, 255).astype(np.uint8)
