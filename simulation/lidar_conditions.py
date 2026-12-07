"""The 2D LiDAR in harsh conditions: what smoke, fog, glass, mirrors, dark surfaces, sunlight and a dirty
sensor do to the scans. SIMULATOR side only: this file plays the real world (the physics lives here); the
robot never runs it. On the robot, a trained network (models/scan_cleaner.py) decides which returns are real.

Effects (all random per mission / per scan, so training sees many mixtures):

* fog / smoke / dust, visibility V (m): the laser fades over distance (two-way extinction, LiDAR at 905 nm
  fades about half as fast as visible light) so far surfaces stop returning (beam lost), and part of the
  beams come back from the smoke itself, close to the robot (false "wall" points). Thicker smoke = more of
  both and closer.
* glass (walls or windows): most beams pass through and return from whatever is behind it.
* mirrors / shiny metal: some beams come back from a "ghost" behind the surface.
* dark surfaces and dark clothes: weak return, lost beyond a few metres.
* sunlight / other infrared sources: random spurious returns, mostly in one sector (a window).
* dirt on the sensor / an obstruction: a sector of beams blocked right at the sensor.
* more range noise.

Per-beam truth labels (what the scan cleaner learns): 0 real surface or person, 1 smoke / fog / dust return,
2 sunlight or interference, 3 blocked at the sensor, 4 mirror ghost; -1 lost (no return: nothing to remove).

Scans here are "regular": 360 ranges in metres, index = clockwise angle in degrees (as
models/lidar_person_detector.regular_scan), MAX_RANGE = no return.
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage

MAX_RANGE = 12.0
BEAMS = 360
STEP = 0.025                      # ray-march step (m)
REAL, SMOKE, SUN, DIRT, GHOST, LOST = 0, 1, 2, 3, 4, -1
FAKE_NAMES = {SMOKE: "smoke/fog/dust", SUN: "sunlight/interference", DIRT: "blocked sensor", GHOST: "mirror ghost"}

# Fixed test conditions (unseen-room tests use exactly these)
TEST_CONDITIONS = {
    "clear": {},
    "fog_light": dict(visibility=15.0),
    "smoke_medium": dict(visibility=5.0),
    "smoke_dense": dict(visibility=2.0),
    "stress": dict(visibility=30.0, glass=0.3, mirror=0.06, dark=0.25, dark_clothes=0.5, sun=0.015, sun_width=60.0,
                   dirt_deg=20.0, noise=0.03),
}


def random_condition(rng):
    """A training condition: about a quarter clear, the rest random mixtures (smoke may roll in or clear)."""
    if rng.random() < 0.25:
        return {}
    c = {}
    if rng.random() < 0.7:
        c["visibility"] = float(np.exp(rng.uniform(np.log(1.5), np.log(40.0))))
        c["vis_drift"] = float(rng.uniform(0.0, 1.2))              # how much the smoke thickens / clears over time
    if rng.random() < 0.35:
        c["glass"] = float(rng.uniform(0.1, 0.5))
    if rng.random() < 0.25:
        c["mirror"] = float(rng.uniform(0.02, 0.1))
    if rng.random() < 0.35:
        c["dark"] = float(rng.uniform(0.1, 0.4))
    if rng.random() < 0.3:
        c["dark_clothes"] = float(rng.uniform(0.2, 0.8))
    if rng.random() < 0.3:
        c["sun"] = float(np.exp(rng.uniform(np.log(0.002), np.log(0.03))))
        c["sun_width"] = float(rng.uniform(20, 120))
    if rng.random() < 0.2:
        c["dirt_deg"] = float(rng.uniform(5, 40))
    if rng.random() < 0.3:
        c["dust"] = float(rng.uniform(0.005, 0.05))
    c["noise"] = float(rng.uniform(0.01, 0.04))
    return c


def visibility_profile(cond, n, rng):
    """Visibility (m) per scan: constant, or smoke slowly thickening / clearing (log-space random walk)."""
    if "visibility" not in cond:
        return np.full(n, np.inf)
    v = np.full(n, float(cond["visibility"]))
    drift = float(cond.get("vis_drift", 0.0))
    if drift > 0:
        walk = np.cumsum(rng.normal(0, 1, n))
        walk = ndimage.gaussian_filter1d(walk - walk.mean(), 30)
        walk = walk / (np.abs(walk).max() + 1e-9) * drift
        v = v * np.exp(walk)
    return np.clip(v, 0.8, 200.0)


class Surfaces:
    """Which map cells are glass, mirror or dark in this variant (smooth random patches, fixed for the run),
    and which people wear dark clothes."""

    def __init__(self, win, cond, rng, people=1):
        occ, wall = win.occ, win.wall
        self.win = win

        def patches(mask, share, scale):
            if share <= 0 or not mask.any():
                return np.zeros_like(mask)
            field = ndimage.gaussian_filter(rng.normal(0, 1, mask.shape), scale)
            thr = np.quantile(field[mask], 1 - share)
            return mask & (field >= thr)

        self.glass = patches(wall, cond.get("glass", 0.0), 12)
        self.mirror = patches(wall & ~self.glass, cond.get("mirror", 0.0), 6)
        self.dark = patches(occ & ~self.glass & ~self.mirror, cond.get("dark", 0.0), 8)
        self.dark_range = float(rng.uniform(1.5, 4.5))
        self.dark_people = rng.random(people) < cond.get("dark_clothes", 0.0)
        self.dark_people_range = rng.uniform(2.0, 5.5, people)
        self.sun_dir = float(rng.uniform(0, 360))
        self.dirt_start = float(rng.uniform(0, 360))

    def lookup(self, mask, xy):
        r, c = self.win.to_cell(xy)
        ok = (r >= 0) & (r < mask.shape[0]) & (c >= 0) & (c < mask.shape[1])
        out = np.zeros(len(r), bool)
        out[ok] = mask[r[ok], c[ok]]
        return out


def beam_dirs(heading):
    """World unit vectors of the 360 beams (index = clockwise degree, RPLIDAR convention)."""
    ccw = np.radians((360 - np.arange(BEAMS)) % 360)
    a = heading + ccw
    return np.column_stack([np.cos(a), np.sin(a)])


def raycast(win, pose, bodies=(), surfaces=None, rng=None):
    """Exact scan on the plan: ranges [360] (m), person label per beam (-1 static / none), static hit cell xy.
    With ``surfaces``, glass lets most beams through (they return from behind it)."""
    x, y, heading = pose
    d = beam_dirs(heading)
    steps = np.arange(0.12, MAX_RANGE, STEP)
    pts = np.array([x, y])[None, None] + steps[:, None, None] * d[None]          # [S, B, 2]
    flat = pts.reshape(-1, 2)
    hit = win.occupied(flat).reshape(len(steps), BEAMS)
    if surfaces is not None and surfaces.glass.any():
        glass = surfaces.lookup(surfaces.glass, flat).reshape(len(steps), BEAMS)
        passes = rng.random(BEAMS) < 0.75                                         # beams that go through glass
        hit = np.where(passes[None], hit & ~glass, hit)
    first = np.where(hit.any(0), np.argmax(hit, 0), -1)
    rng_m = np.where(first >= 0, steps[np.maximum(first, 0)], MAX_RANGE)
    labels = np.full(BEAMS, -1)
    for centre, radius, label in bodies:                                          # analytic ray-circle intersection
        f = np.array([x, y]) - np.asarray(centre, float)
        b = d @ f
        disc = b ** 2 - (f @ f - radius ** 2)
        t = -b - np.sqrt(np.maximum(disc, 0))
        closer = (disc > 0) & (t > 0.12) & (t < rng_m)
        rng_m = np.where(closer, t, rng_m)
        labels[closer] = label
    hit_xy = np.array([x, y])[None] + d * rng_m[:, None]
    return rng_m, labels, hit_xy


def degrade(ranges, labels_person, hit_xy, cond, surfaces, rng, visibility=np.inf):
    """Apply the condition to one exact scan. Returns (ranges [360] with MAX_RANGE = no return,
    per-beam truth [360]: REAL / SMOKE / SUN / DIRT / GHOST / LOST, person label of beams that still
    return from that person)."""
    r = np.asarray(ranges, float).copy()
    person = np.asarray(labels_person).copy()
    truth = np.where(r < MAX_RANGE, REAL, LOST)
    if not cond:
        return r, truth, person
    static = (person < 0) & (truth == REAL)
    if surfaces is not None:
        if surfaces.mirror.any():                                                 # ghosts behind shiny surfaces
            m = static & surfaces.lookup(surfaces.mirror, hit_xy) & (rng.random(BEAMS) < 0.6)
            r[m] = np.minimum(r[m] + rng.uniform(0.5, 3.0, int(m.sum())), MAX_RANGE - 0.01)
            truth[m] = GHOST
        if surfaces.dark.any():                                                   # weak returns from dark surfaces
            m = static & surfaces.lookup(surfaces.dark, hit_xy) & (r > surfaces.dark_range * rng.uniform(0.8, 1.2, BEAMS))
            r[m], truth[m] = MAX_RANGE, LOST
        for j in np.flatnonzero(surfaces.dark_people):                            # dark clothes
            m = (person == j) & (r > surfaces.dark_people_range[j] * rng.uniform(0.8, 1.2, BEAMS))
            r[m], truth[m], person[m] = MAX_RANGE, LOST, -1
    noise = float(cond.get("noise", 0.0))
    if noise:
        ok = truth == REAL
        r[ok] = np.clip(r[ok] + rng.normal(0, noise, int(ok.sum())), 0.12, MAX_RANGE - 0.01)
    if np.isfinite(visibility):                                                   # fog / smoke
        sigma_vis = 3.912 / visibility
        sigma = 0.5 * sigma_vis                                                   # 905 nm fades slower than visible light
        live = truth >= 0
        snr = np.exp(-2 * sigma * r) * (MAX_RANGE / np.maximum(r, 0.12)) ** 2
        lost = live & (snr < np.exp(rng.normal(0, 0.3, BEAMS)))
        r[lost], truth[lost], person[lost] = MAX_RANGE, LOST, -1
        p_back = 0.95 * (1 - np.exp(-(sigma_vis / 1.2) ** 1.5))
        back = rng.random(BEAMS) < p_back
        dist = 0.12 + rng.exponential(0.6 / sigma_vis, BEAMS)
        back &= dist < np.minimum(r, MAX_RANGE - 0.01)
        r[back], truth[back], person[back] = dist[back], SMOKE, -1
    dust = float(cond.get("dust", 0.0))
    if dust:
        m = rng.random(BEAMS) < dust
        dist = rng.uniform(0.15, MAX_RANGE - 0.01, BEAMS)
        m &= dist < r
        r[m], truth[m], person[m] = dist[m], SMOKE, -1
    sun = float(cond.get("sun", 0.0))
    if sun and surfaces is not None:                                              # infrared interference, one sector
        ang = np.arange(BEAMS)
        diff = np.abs((ang - surfaces.sun_dir + 180) % 360 - 180)
        p = np.where(diff < cond.get("sun_width", 60.0) / 2, sun * 4, sun * 0.25)
        m = rng.random(BEAMS) < p
        r[m], truth[m], person[m] = rng.uniform(0.15, MAX_RANGE - 0.01, int(m.sum())), SUN, -1
    dirt = float(cond.get("dirt_deg", 0.0))
    if dirt and surfaces is not None:                                             # blocked sector at the sensor
        ang = np.arange(BEAMS)
        m = ((ang - surfaces.dirt_start) % 360) < dirt
        blocked = m & (rng.random(BEAMS) < 0.8)
        r[blocked], truth[blocked], person[blocked] = rng.uniform(0.12, 0.35, int(blocked.sum())), DIRT, -1
        gone = m & ~blocked
        r[gone], truth[gone], person[gone] = MAX_RANGE, LOST, -1
    return r, truth, person


def to_rplidar(ranges):
    """Regular scan (m) -> RPLIDAR arrays (clockwise degrees, millimetres; 0 = no return)."""
    r = np.asarray(ranges, float)
    return np.arange(BEAMS, dtype=np.float32), np.where(r < MAX_RANGE, r * 1000.0, 0.0).astype(np.float32)
