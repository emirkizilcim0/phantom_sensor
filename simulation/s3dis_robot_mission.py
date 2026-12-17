"""Robot-carried receiver mission on an S3DIS floor plan: LiDAR scans + Sionna CSI for robot_rx_slam.

The robot carries the LiDAR and an ESP32 receiver (Rx on a 0.8 m mast); one ESP32 transmitter (Tx)
is fixed on a wall. A person walks through offices and the corridor. Two phases are simulated:

1. ``mapping`` (calibration run, building empty): the robot drives its patrol route and stops at
   every patrol stop for 8 s. LiDAR builds the SLAM map; at each stop the Tx -> robot-Rx CSI of the
   empty building is recorded. That is the per-stop empty-room reference (stop-and-sense: a
   receiver that moves cannot be compared with one fixed reference).
2. ``patrol`` (operation): the same route again with the person present (absent at some stops, to
   measure false alarms). The robot stops ``--dwell`` seconds at every stop and senses CSI there;
   LiDAR runs all the time. Stop poses repeat with 3 cm error, like a real robot.

    python -m simulation.s3dis_robot_mission                                   # Area_1 offices + corridor
    python -m simulation.s3dis_robot_mission --window -21.6 3 -8 17 --stops 8 --seed 3 --out datasets/robot_rx/area1_mission_s3.npz

LiDAR scans use the RPLIDAR convention (clockwise angles, millimetres) so slam/lidar_slam.py's
BreezySLAM wrapper reads them exactly like a real sensor; wheel odometry (2 % / 0.3 deg noise) is
stored per scan. The S3DIS raster becomes Sionna boxes: walls (wall/column/door/window classes)
2.8 m high plasterboard, furniture 0.8 m wood, concrete floor.

Physics note (measured with this scene): with specular reflection + refraction, a person changes
the Tx -> robot-Rx CSI when in the robot's room (7-28 %) or on/near the link, also behind walls
(~17 %, body shadowing). A person in another room away from the link changes it by < 0.01 %
even with 1e6 rays and diffuse scattering, so CSI cannot sense them there; LiDAR cannot either.
"""
from __future__ import annotations

import argparse
import heapq
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

AREA_DIR = Path("datasets/lidar_scans/s3edis_maps")
FS = 100                         # CSI packets per second
SCAN_HZ = 5.5                    # RPLIDAR A1
CARRIER_HZ, SUBCARRIERS, SPACING_HZ = 2.4e9, 52, 312.5e3
RX_HEIGHT, TX_HEIGHT = 0.8, 1.3
HUMAN = ("human", "wood", (0.45, 0.24, 1.72), 0.86)
ROBOT = ("robot", "metal", (0.55, 0.36, 0.37), 0.185)
HUMAN_LIDAR_RADIUS = 0.2         # body / legs cross-section at LiDAR height
PLAN_RES = 0.1                   # path-planning grid


# --------------------------------------------------------------------------- map
@dataclass
class Window:
    occ: np.ndarray       # bool [H, W] at res, row = y
    wall: np.ndarray
    floor: np.ndarray
    res: float
    origin: np.ndarray    # world xy of cell (0, 0) corner

    @property
    def size(self):
        return np.array([self.occ.shape[1], self.occ.shape[0]]) * self.res

    def to_cell(self, xy):
        xy = np.atleast_2d(xy)
        c = np.floor((xy[:, 0] - self.origin[0]) / self.res).astype(int)
        r = np.floor((xy[:, 1] - self.origin[1]) / self.res).astype(int)
        return r, c

    def occupied(self, xy):
        r, c = self.to_cell(xy)
        inside = (r >= 0) & (r < self.occ.shape[0]) & (c >= 0) & (c < self.occ.shape[1])
        out = np.ones(len(r), bool)
        out[inside] = self.occ[r[inside], c[inside]]
        return out


def load_window(area, window):
    d = np.load(AREA_DIR / f"{area}.npz")
    res, origin = float(d["res"]), np.asarray(d["origin"], float)
    x0, y0, x1, y1 = window
    c0, c1 = int((x0 - origin[0]) / res), int((x1 - origin[0]) / res)
    r0, r1 = int((y0 - origin[1]) / res), int((y1 - origin[1]) / res)
    sl = (slice(r0, r1), slice(c0, c1))
    occ, wall, floor = d["occ"][sl].copy(), d["wall"][sl].copy(), d["floor"][sl].copy()
    # The window border is a wall: the simulated world ends there.
    for layer in (occ, wall):
        layer[[0, -1], :] = True
        layer[:, [0, -1]] = True
    return Window(occ, wall, floor & ~occ, res, origin + np.array([c0, r0]) * res)


def erode(mask, cells):
    out = mask.copy()
    for _ in range(cells):
        p = np.pad(out, 1, constant_values=False)
        out = p[1:-1, 1:-1] & p[:-2, 1:-1] & p[2:, 1:-1] & p[1:-1, :-2] & p[1:-1, 2:]
    return out


def plan_grid(win, radius):
    """Free cells (PLAN_RES) for a disc of ``radius`` metres."""
    free = erode(win.floor, int(np.ceil(radius / win.res)))
    k = int(round(PLAN_RES / win.res))
    h, w = (free.shape[0] // k) * k, (free.shape[1] // k) * k
    return free[:h, :w].reshape(h // k, k, w // k, k).all(axis=(1, 3))


def largest_component(free):
    from scipy import ndimage
    lab, n = ndimage.label(free)            # 4-connected, matching A*'s no-corner-cutting rule
    if n == 0:
        raise ValueError("No free space in the window")
    sizes = ndimage.sum(free, lab, range(1, n + 1))
    return lab == (1 + int(np.argmax(sizes)))


def astar(free, start, goal):
    """8-connected A* on a boolean grid; returns a list of (r, c)."""
    H, W = free.shape
    moves = [(-1, 0, 1.0), (1, 0, 1.0), (0, -1, 1.0), (0, 1, 1.0),
             (-1, -1, 1.414), (-1, 1, 1.414), (1, -1, 1.414), (1, 1, 1.414)]
    g = {start: 0.0}
    came = {}
    heap = [(np.hypot(goal[0] - start[0], goal[1] - start[1]), start)]
    while heap:
        _, cur = heapq.heappop(heap)
        if cur == goal:
            path = [cur]
            while cur in came:
                cur = came[cur]
                path.append(cur)
            return path[::-1]
        for dr, dc, cost in moves:
            nr, nc = cur[0] + dr, cur[1] + dc
            if 0 <= nr < H and 0 <= nc < W and free[nr, nc]:
                if dr and dc and not (free[cur[0] + dr, cur[1]] and free[cur[0], cur[1] + dc]):
                    continue
                ng = g[cur] + cost
                if ng < g.get((nr, nc), np.inf):
                    g[(nr, nc)] = ng
                    came[(nr, nc)] = cur
                    heapq.heappush(heap, (ng + np.hypot(goal[0] - nr, goal[1] - nc), (nr, nc)))
    raise ValueError(f"No path from {start} to {goal}")


def line_free(free, a, b):
    n = int(max(abs(b[0] - a[0]), abs(b[1] - a[1]))) * 2 + 1
    rr = np.round(np.linspace(a[0], b[0], n)).astype(int)
    cc = np.round(np.linspace(a[1], b[1], n)).astype(int)
    return bool(free[rr, cc].all())


def smooth_path(free, path):
    """String pulling: keep only the corners needed to stay in free space."""
    out, i = [path[0]], 0
    while i < len(path) - 1:
        j = len(path) - 1
        while j > i + 1 and not line_free(free, path[i], path[j]):
            j -= 1
        out.append(path[j])
        i = j
    return out


def cell_xy(win, rc):
    rc = np.asarray(rc, float)
    return win.origin + (rc[..., ::-1] + 0.5) * PLAN_RES


def xy_cell(win, xy):
    return tuple(np.floor((np.asarray(xy) - win.origin) / PLAN_RES).astype(int)[::-1])


# --------------------------------------------------------------------------- motion
def drive(points, speed, turn_rate, t0, heading0, dt):
    """Time-stamped poses along a polyline: rotate in place at corners, then drive straight."""
    poses, t, heading = [], t0, heading0
    for a, b in zip(points[:-1], points[1:]):
        seg = np.asarray(b) - np.asarray(a)
        length = float(np.hypot(*seg))
        if length < 1e-6:
            continue
        target = float(np.arctan2(seg[1], seg[0]))
        turn = (target - heading + np.pi) % (2 * np.pi) - np.pi
        for k in range(1, int(abs(turn) / (turn_rate * dt)) + 1):
            poses.append((t, *a, heading + np.sign(turn) * min(abs(turn), k * turn_rate * dt)))
            t += dt
        heading = target
        for k in range(int(length / (speed * dt)) + 1):
            s = min(length, k * speed * dt)
            poses.append((t, *(np.asarray(a) + seg / length * s), heading))
            t += dt
    return poses, t, heading


def split_polyline(points, every):
    """Cut a polyline into pieces of about ``every`` metres (the robot pauses to sense CSI between them)."""
    points = [np.asarray(p, float) for p in points]
    if every <= 0:
        return [points]
    seg = [np.linalg.norm(b - a) for a, b in zip(points[:-1], points[1:])]
    total = sum(seg)
    n = max(1, int(round(total / every)))
    cuts = [total * (i + 1) / n for i in range(n - 1)]
    pieces, current, walked = [], [points[0]], 0.0
    for a, b, length in zip(points[:-1], points[1:], seg):
        while cuts and cuts[0] <= walked + length:
            p = a + (b - a) * (cuts.pop(0) - walked) / max(length, 1e-9)
            current.append(p)
            pieces.append(current)
            current = [p]
        current.append(b)
        walked += length
    pieces.append(current)
    return pieces


def plan_mission(win, stops, dwell_map, dwell_patrol, speed, seed, turn_deg_s=25.0, sense_every=0.0, pause=5.0):
    rng = np.random.default_rng(seed)
    robot_free = largest_component(plan_grid(win, 0.20))
    cells = np.argwhere(robot_free)
    # Start in the most central free cell; stops by farthest-point sampling (they spread over the rooms).
    start = tuple(cells[np.argmin(np.linalg.norm(cells - cells.mean(0), axis=1))])
    chosen = [start]
    dist = np.linalg.norm(cells - np.array(start), axis=1)
    for _ in range(stops):
        idx = int(np.argmax(dist + rng.uniform(0, 3, len(dist))))
        chosen.append(tuple(cells[idx]))
        dist = np.minimum(dist, np.linalg.norm(cells - cells[idx], axis=1))
    # Visit order: greedy nearest neighbour from the start.
    order, rest = [chosen[0]], chosen[1:]
    while rest:
        last = np.array(order[-1])
        k = int(np.argmin([np.hypot(*(np.array(c) - last)) for c in rest]))
        order.append(rest.pop(k))
    legs = [smooth_path(robot_free, astar(robot_free, a, b)) for a, b in zip(order[:-1], order[1:])]
    home = smooth_path(robot_free, astar(robot_free, order[-1], order[0]))
    dt = 0.05
    timeline = {}
    heading = 0.0
    xy0 = cell_xy(win, order[0])
    for phase, dwell in (("mapping", dwell_map), ("patrol", dwell_patrol)):
        # The patrol starts where the mapping run ended: back at the dock, facing the way it arrived.
        poses, stop_times, t = [], [], 0.0
        for leg in legs:
            pieces = split_polyline([cell_xy(win, rc) for rc in leg], sense_every)
            for k, pts in enumerate(pieces):
                p, t, heading = drive(pts, speed, np.radians(turn_deg_s), t, heading, dt)
                poses += p
                # kind 0 = patrol stop at the end of a leg; kind 1 = short sensing pause along the way
                kind = 0 if k == len(pieces) - 1 else 1
                hold = dwell if kind == 0 else pause
                stop_xy = pts[-1]
                stop_times.append((t, t + hold, *stop_xy, heading, kind))
                poses += [(t + j * dt, *stop_xy, heading) for j in range(int(hold / dt))]
                t += hold
        if phase == "mapping":                        # drive back to the dock after the mapping tour
            p, t, heading = drive([cell_xy(win, rc) for rc in home], speed, np.radians(turn_deg_s), t, heading, dt)
            poses += p
        timeline[phase] = dict(poses=np.array(poses), stops=np.array(stop_times), duration=t)
    return dict(start=xy0, order=order, legs=legs, robot_free=robot_free, timeline=timeline)


def micro_motion(n, rng, dt=0.01):
    """A paused person is never frozen (12 Dec 2026): breathing (0.2-0.4 Hz, ~1 cm), small shifts and arm / upper-body
    motion (0.5-1.5 Hz, ~1 cm) and an occasional lean (~5-12 cm, every 5-15 s). [n, 2] offsets in metres that start
    and end at zero, so the walk continues where it paused."""
    t = np.arange(n) * dt
    out = np.zeros((n, 2))
    for ax in range(2):
        out[:, ax] += rng.uniform(0.005, 0.015) * np.sin(2 * np.pi * rng.uniform(0.2, 0.4) * t + rng.uniform(0, 6.3))
        out[:, ax] += rng.uniform(0.003, 0.012) * np.sin(2 * np.pi * rng.uniform(0.5, 1.5) * t + rng.uniform(0, 6.3))
        period = rng.uniform(5, 15)
        out[:, ax] += rng.uniform(0.05, 0.12) * np.sin(2 * np.pi * t / period + rng.uniform(0, 6.3)) ** 3
    ramp = np.minimum(1.0, np.minimum(t, t[-1] - t) / 0.5) if n > 1 else np.zeros(n)   # 0.5 s fade in / out
    return out * ramp[:, None]


def human_walk(win, duration, seed, speed=(0.6, 0.9), pause=(0.5, 2.5), dt=0.01, micro=False):
    """Random-waypoint walk through free space (doors included), sampled every ``dt`` seconds. ``micro``: the
    person moves a little while paused (breathing, shifting; 12 Dec 2026) instead of standing perfectly still."""
    rng = np.random.default_rng(seed)
    free = largest_component(plan_grid(win, 0.20))
    cells = np.argwhere(free)
    cur = tuple(cells[rng.integers(len(cells))])
    xy, t = [], 0.0
    pos = cell_xy(win, cur)
    while t < duration:
        goal = tuple(cells[rng.integers(len(cells))])
        pts = [cell_xy(win, rc) for rc in smooth_path(free, astar(free, cur, goal))]
        v = rng.uniform(*speed)
        for a, b in zip(pts[:-1], pts[1:]):
            seg = b - a
            n = max(1, int(np.hypot(*seg) / (v * dt)))
            for k in range(n):
                xy.append(a + seg * k / n)
        n_pause = int(rng.uniform(*pause) / dt)
        if micro and n_pause > 1:
            xy.extend(pts[-1] + micro_motion(n_pause, rng, dt))
        else:
            for _ in range(n_pause):
                xy.append(pts[-1])
        t = len(xy) * dt
        cur, pos = goal, pts[-1]
    return np.array(xy[:int(duration / dt) + 1])


# --------------------------------------------------------------------------- LiDAR
def leg_circles(xy, heading, phase, leg_radius=0.065, hip=0.10, stride=0.22):
    """A walking person at RPLIDAR height (~0.2 m): two legs, scissoring along the walking direction."""
    f = np.array([np.cos(heading), np.sin(heading)])
    side = np.array([-f[1], f[0]])
    swing = stride * np.sin(phase)
    xy = np.asarray(xy, float)
    return [(xy + hip * side + swing * f, leg_radius), (xy - hip * side - swing * f, leg_radius)]


def lidar_scan(win, pose, human_xy=None, beams=360, max_range=12.0, noise=0.01, rng=None, bodies=None,
               return_hits=False):
    """One RPLIDAR-style scan: clockwise angles (deg) and ranges (mm) from the robot pose.

    ``human_xy``: the person as one 0.2 m circle (as in the recorded missions). ``bodies``: any circles
    as (centre_xy, radius, label), e.g. two legs per person; ``return_hits`` also returns, per beam,
    the label of the body that beam hit (-1: the static map)."""
    rng = rng or np.random.default_rng()
    x, y, heading = pose
    ccw = np.linspace(0.0, 360.0, beams, endpoint=False)
    rays = heading + np.radians(ccw)
    steps = np.arange(0.12, max_range, win.res * 0.5)
    px = x + steps[:, None] * np.cos(rays)[None]
    py = y + steps[:, None] * np.sin(rays)[None]
    hit = win.occupied(np.column_stack([px.ravel(), py.ravel()])).reshape(px.shape)
    rng_m = np.where(hit.any(0), steps[np.argmax(hit, 0)], max_range)
    circles = list(bodies or [])
    if human_xy is not None:
        circles.append((np.asarray(human_xy, float), HUMAN_LIDAR_RADIUS, 0))
    labels = np.full(beams, -1)
    d = np.column_stack([np.cos(rays), np.sin(rays)])
    for centre, radius, label in circles:        # analytic ray-circle intersection
        f = np.array([x, y]) - np.asarray(centre, float)
        b = d @ f
        disc = b ** 2 - (f @ f - radius ** 2)
        t = -b - np.sqrt(np.maximum(disc, 0))
        closer = (disc > 0) & (t > 0.12) & (t < rng_m)
        rng_m = np.where(closer, t, rng_m)
        labels[closer] = label
    rng_m = np.clip(rng_m + rng.normal(0, noise, beams), 0.12, max_range)
    cw = (360.0 - ccw) % 360.0
    order = np.argsort(cw)
    out = cw[order].astype(np.float32), (rng_m[order] * 1000).astype(np.float32)
    return (*out, labels[order]) if return_hits else out


def line_of_sight(win, a, b):
    """True when no static obstacle cell lies on the segment a -> b (the person's own cell excluded)."""
    n = int(np.hypot(*(np.asarray(b) - a)) / (win.res * 0.5)) + 2
    t = np.linspace(0, 1, n)[1:-1]
    pts = np.asarray(a)[None] + (np.asarray(b) - a)[None] * t[:, None]
    pts = pts[np.linalg.norm(pts - b, axis=1) > 0.25]
    return not win.occupied(pts).any()


# --------------------------------------------------------------------------- Sionna scene
def raster_boxes(mask, res, origin, min_cells=1):
    """Greedy rectangle cover of a boolean raster -> list of (centre_xy, size_xy)."""
    mask = mask.copy()
    boxes = []
    H, W = mask.shape
    for r in range(H):
        c = 0
        while c < W:
            if not mask[r, c]:
                c += 1
                continue
            c1 = c
            while c1 < W and mask[r, c1]:
                c1 += 1
            r1 = r + 1
            while r1 < H and mask[r1, c:c1].all():
                r1 += 1
            mask[r:r1, c:c1] = False
            if (r1 - r) * (c1 - c) >= min_cells:
                size = np.array([c1 - c, r1 - r]) * res
                centre = origin + np.array([c + c1, r + r1]) * res / 2
                boxes.append((centre, size))
            c = c1
    return boxes


def coarse(mask, k):
    h, w = (mask.shape[0] // k) * k, (mask.shape[1] // k) * k
    return mask[:h, :w].reshape(h // k, k, w // k, k).any(axis=(1, 3))


def scene_boxes(win, res=0.1):
    k = int(round(res / win.res))
    walls = raster_boxes(coarse(win.wall, k), res, win.origin)
    furniture = raster_boxes(coarse(win.occ & ~win.wall, k) & ~coarse(win.wall, k), res, win.origin, min_cells=2)
    return walls, furniture


def human_names(count):
    """Sionna object names of ``count`` people ("human" alone keeps the single-person scenes unchanged)."""
    return ["human"] if count == 1 else [f"human{j}" for j in range(count)]


AWAY = 200.0                     # an absent person's box is parked this far away (no ray reaches it)


def walk_out(win, xy, present, rng, speed=0.8, dt=0.01, max_s=12.0):
    """People leave and come back by WALKING through an exit (12 Dec 2026) instead of vanishing in place: before
    each absence the person walks from where they are to the nearest exit (a free cell at the area's edge, where the
    building continues), and after it they walk in from there. Returns a new path [n, 2]; presence is unchanged."""
    free = largest_component(plan_grid(win, 0.20))
    cells = np.argwhere(free)
    cxy = cell_xy(win, cells)
    lo, hi = win.origin, win.origin + win.size
    edge = np.min(np.column_stack([cxy[:, 0] - lo[0], hi[0] - cxy[:, 0], cxy[:, 1] - lo[1], hi[1] - cxy[:, 1]]), 1)
    exits = cells[edge <= 0.8]
    if not len(exits):                                   # closed area: the farthest-from-centre free cells
        exits = cells[np.argsort(edge)[:max(1, len(cells) // 50)]]
    exy = cell_xy(win, exits)
    rc_of = lambda p: tuple(cells[np.argmin(np.linalg.norm(cxy - p, axis=1))])
    out = np.array(xy, float, copy=True)
    pres = np.asarray(present, bool)
    trans = list(np.flatnonzero(np.diff(pres.astype(int)) != 0) + 1)
    bounds = [0] + trans + [len(pres)]
    for i, k in enumerate(trans):
        leaving = pres[k - 1] and not pres[k]
        room = (k - bounds[i]) if leaving else (bounds[i + 2] - k)     # samples available before / after
        anchor = out[k - 1] if leaving else out[min(k + 1, len(out) - 1)]
        e = exits[np.argmin(np.linalg.norm(exy - anchor, axis=1))]

        def route(a, b):
            pts = [cell_xy(win, rc) for rc in smooth_path(free, astar(free, rc_of(a), rc_of(b)))]
            pts = [np.asarray(a, float)] + pts[1:-1] + [np.asarray(b, float)]
            return pts, np.cumsum([0] + [np.linalg.norm(q - p) for p, q in zip(pts[:-1], pts[1:])])
        try:
            path, seg = route(anchor, cell_xy(win, e))
            n = min(int(min(seg[-1] / speed, max_s) / dt), room - 1)
            if n < 10:
                continue
            # the walk starts where the person really is n samples earlier (leaving) / ends where the path goes on
            path, seg = route(out[k - n - 1] if leaving else out[min(k + n, len(out) - 1)], cell_xy(win, e))
        except ValueError:
            continue
        s = np.linspace(0, seg[-1], n)
        walk = np.column_stack([np.interp(s, seg, [p[0] for p in path]), np.interp(s, seg, [p[1] for p in path])])
        if leaving:                                       # from where they are, out through the exit, gone at k
            out[k - n:k] = walk
        else:                                             # in through the exit, to where the walk continues
            out[k:k + n] = walk[::-1]
    return out


def presence_schedule(n, rng, present_s=(25.0, 120.0), absent_s=(15.0, 80.0)):
    """Extra people (multi-person missions): alternating stretches of being in the area and away, at FS."""
    out = np.zeros(n, bool)
    k, here = 0, bool(rng.random() < 0.6)
    while k < n:
        span = int(rng.uniform(*(present_s if here else absent_s)) * FS)
        out[k:k + span] = here
        k += span
        here = not here
    return out


def build_scene(rt, mesh_dir, win, walls, furniture, with_human, wall_material="plasterboard", wall_thickness=0.1,
                wall_height=2.8):
    """``with_human``: False, True (one person) or the number of people."""
    scene = rt.load_scene()
    scene.frequency = CARRIER_HZ
    wall_mat = rt.ITURadioMaterial(name="wall_mat", itu_type=wall_material, thickness=wall_thickness)
    wood = rt.ITURadioMaterial(name="furniture_mat", itu_type="wood", thickness=0.05)
    floor_mat = rt.ITURadioMaterial(name="floor_mat", itu_type="concrete", thickness=0.2)
    count = [0]

    def box(name, size, position, material):
        mesh = rt.write_box_obj(mesh_dir / f"{name}.obj", size)
        obj = rt.SceneObject(fname=mesh, name=name, radio_material=material,
                             position=[float(v) for v in position])
        scene.add(obj)
        count[0] += 1
        return obj

    centre = win.origin + win.size / 2
    box("floor", (*win.size, 0.1), (*centre, -0.05), floor_mat)
    for i, (c, s) in enumerate(walls):
        box(f"w{i}", (*s, wall_height), (*c, wall_height / 2), wall_mat)
    for i, (c, s) in enumerate(furniture):
        box(f"f{i}", (*s, 0.8), (*c, 0.4), wood)
    scene.tx_array = rt.PlanarArray(num_rows=1, num_cols=1, pattern="iso", polarization="V")
    scene.rx_array = rt.PlanarArray(num_rows=1, num_cols=1, pattern="iso", polarization="V")
    movers = {}
    name, material, size, z = ROBOT
    radio = rt.ITURadioMaterial(name=f"{name}_mat", itu_type=material, thickness=0.08)
    movers[name] = (box(name, size, (*centre, z), radio), z)
    n_people = int(with_human)
    if n_people:
        _name, material, size, z = HUMAN
        radio = rt.ITURadioMaterial(name="human_mat", itu_type=material, thickness=0.08)
        for j, name in enumerate(human_names(n_people)):
            pos = centre if n_people == 1 else centre + np.array([AWAY + 5.0 * j, 0.0])
            movers[name] = (box(name, size, (*pos, z), radio), z)
    return scene, movers


# --------------------------------------------------------------------------- main
def generate(args):
    from simulation.robot_testing import sionna_robot_experiment as rt

    rng = np.random.default_rng(args.seed)
    win = load_window(args.area, args.window)
    mission = plan_mission(win, args.stops, args.dwell_map, args.dwell, args.speed, args.seed,
                           sense_every=args.sense_every, pause=args.pause)
    tx_free = largest_component(plan_grid(win, 0.15))
    want = np.asarray(args.tx, float) if args.tx else win.origin + win.size * np.array([0.5, 0.5])
    cells = np.argwhere(tx_free)
    tx_xy = cell_xy(win, cells[np.argmin(np.linalg.norm(cell_xy(win, cells) - want, axis=1))])
    tx = np.r_[tx_xy, TX_HEIGHT]
    patrol = mission["timeline"]["patrol"]
    pause, micro = tuple(args.pause_s), bool(args.micro_motion)
    human = human_walk(win, patrol["duration"] + 1, args.seed + 1, speed=tuple(args.walk_speed), pause=pause, micro=micro)
    n_stop = len(patrol["stops"])
    main = np.flatnonzero(patrol["stops"][:, 5] == 0)          # absences are placed at the main patrol stops
    absent_stops = set(rng.choice(main, size=max(1, int(round(args.absent * len(main)))), replace=False).tolist())
    present_t = np.ones(len(human), bool)
    # Multi-person missions (--people K > 1): K people, each with an own walk; person 0 is the usual one,
    # the others come and go on their own (presence_schedule). At the "nobody" stops everyone is away.
    K = max(1, int(args.people))
    people = np.zeros((len(human), K, 2), np.float32)
    people_present = np.ones((len(human), K), bool)
    people[:, 0] = human
    prng = np.random.default_rng(args.seed + 7919)
    for j in range(1, K):
        people[:, j] = human_walk(win, patrol["duration"] + 1, args.seed + 1 + 100 * j, speed=tuple(args.walk_speed),
                                  pause=pause, micro=micro)[:len(human)]
        people_present[:, j] = presence_schedule(len(human), prng)
    for s in absent_stops:                       # the person leaves the area around this stop
        a, b = patrol["stops"][s][:2]
        present_t[int((a - 3) * FS):int((b + 2) * FS)] = False
        people_present[int((a - 3) * FS):int((b + 2) * FS)] = False
    people_present[:, 0] &= present_t
    if args.walk_out:                                    # leave / come back by walking through an exit
        wrng = np.random.default_rng(args.seed + 31)
        for j in range(K):
            people[:, j] = walk_out(win, people[:, j], people_present[:, j], wrng)
        human = people[:, 0].astype(float).copy()
        present_t = people_present[:, 0].copy()
    any_present = people_present.any(1)
    print(f"Window {win.size.round(1)} m, {len(main)} stops + {n_stop - len(main)} sensing pauses, Tx at {tx.round(2)}, person absent at stops {sorted(absent_stops)}",
          flush=True)
    if K > 1:
        counts = np.bincount(people_present.sum(1), minlength=K + 1) / len(people_present)
        print("people present (share of time): " + ", ".join(f"{n}: {c:.0%}" for n, c in enumerate(counts)), flush=True)

    # ---------------- LiDAR + odometry for both phases
    scans = {}
    for phase in ("mapping", "patrol"):
        tl = mission["timeline"][phase]
        times = np.arange(0, tl["duration"], 1 / SCAN_HZ)
        poses = tl["poses"]
        idx = np.clip(np.searchsorted(poses[:, 0], times), 0, len(poses) - 1)
        p = poses[idx, 1:]
        angles, dists, hxy, hpres, pxy, ppres = [], [], [], [], [], []
        for t, pose in zip(times, p):
            h, bodies = None, None
            if phase == "patrol":
                k = min(int(t * FS), len(human) - 1)
                if K == 1:
                    if present_t[k]:
                        h = human[k]
                else:
                    bodies = [(people[k, j], HUMAN_LIDAR_RADIUS, j) for j in range(K) if people_present[k, j]]
                hxy.append(human[k])
                hpres.append(present_t[k])
                pxy.append(people[k])
                ppres.append(people_present[k])
            a, r = lidar_scan(win, pose, h, rng=rng, bodies=bodies)
            angles.append(a)
            dists.append(r)
        step = np.diff(p[:, :2], axis=0, prepend=p[:1, :2])
        dturn = np.diff(p[:, 2], prepend=p[:1, 2])
        dturn = (dturn + np.pi) % (2 * np.pi) - np.pi
        odom = np.column_stack([np.hypot(*step.T) * 1000 * (1 + rng.normal(0, 0.02, len(p))),
                                np.degrees(dturn) + rng.normal(0, 0.3, len(p))])
        scans[phase] = dict(times=times, pose=p, angles=np.array(angles), dists=np.array(dists), odom=odom,
                            human_xy=np.array(hxy) if hxy else np.zeros((0, 2)),
                            human_present=np.array(hpres, bool))
        if phase == "patrol":
            scans[phase].update(people_xy=np.array(pxy, np.float32), people_present=np.array(ppres, bool))

    # ---------------- Sionna CSI at the stops
    walls, furniture = scene_boxes(win)
    print(f"Sionna scene: {len(walls)} wall boxes, {len(furniture)} furniture boxes", flush=True)
    solver = rt.PathSolver(deterministic=True)
    freqs = rt.subcarrier_frequencies(SUBCARRIERS, SPACING_HZ)
    out_dir = Path(args.out).parent
    out_dir.mkdir(parents=True, exist_ok=True)
    start = perf_counter()
    cal_n, sense_n = int(args.dwell_map * FS), int(args.dwell * FS)
    empty_csi = np.zeros((n_stop, cal_n, SUBCARRIERS), np.float32)
    sense_csi = np.zeros((n_stop, sense_n, SUBCARRIERS), np.float32)
    map_pose = np.zeros((n_stop, 2))
    patrol_pose = np.zeros((n_stop, 2))
    with TemporaryDirectory(prefix="s3dis_rt_", dir=out_dir) as mesh_dir:
        mesh_dir = Path(mesh_dir)
        scene0, movers0 = build_scene(rt, mesh_dir, win, walls, furniture, with_human=False, wall_material=args.wall_material,
                                      wall_thickness=args.wall_thickness, wall_height=args.wall_height)
        scene1, movers1 = build_scene(rt, mesh_dir, win, walls, furniture, with_human=K, wall_material=args.wall_material,
                                      wall_thickness=args.wall_thickness, wall_height=args.wall_height)
        names = human_names(K)
        receivers = {}
        for scene in (scene0, scene1):
            scene.add(rt.Transmitter(name="tx", position=[float(v) for v in tx]))
            receivers[id(scene)] = rt.Receiver(name="rx", position=[float(tx_xy[0] + 1.0), float(tx_xy[1]), RX_HEIGHT])
            scene.add(receivers[id(scene)])

        def trace(scene, steps):
            paths = solver(scene=scene, max_depth=args.depth, samples_per_src=args.rays, los=True,
                           specular_reflection=True, diffuse_reflection=False, refraction=True, seed=args.seed)
            cfr = paths.cfr(frequencies=freqs, sampling_frequency=FS, num_time_steps=steps, out_type="numpy")
            return np.abs(cfr[0, 0, 0, 0])                      # [time, subcarrier]

        def place_robot(scene, movers, xy):
            body, z = movers["robot"]
            body.position = [float(xy[0]), float(xy[1]), z]
            receivers[id(scene)].position = [float(xy[0]), float(xy[1]), RX_HEIGHT]

        stops = patrol["stops"]
        for s, (t_a, t_b, sx, sy, _h, _kind) in enumerate(stops):
            n_s = int(round((t_b - t_a) * FS))
            stop_xy = np.array([sx, sy])
            map_pose[s] = stop_xy + rng.normal(0, 0.03, 2)           # pose repeatability between runs
            patrol_pose[s] = stop_xy + rng.normal(0, 0.03, 2)
            place_robot(scene0, movers0, map_pose[s])
            empty_csi[s] = trace(scene0, 1)[0]
            k0 = int(t_a * FS)
            seg_present = any_present[k0:k0 + n_s]
            if not seg_present.any():
                place_robot(scene0, movers0, patrol_pose[s])
                sense_csi[s, :n_s] = trace(scene0, 1)[0]
            else:
                place_robot(scene1, movers1, patrol_pose[s])
                for j in range(0, n_s, args.segment_packets):
                    stop = min(j + args.segment_packets, n_s)
                    if seg_present[j]:
                        k = k0 + j
                        for q, name in enumerate(names):
                            body, z = movers1[name]
                            if people_present[k, q]:
                                hxy = people[k, q]
                                vel = (people[min(k + 10, len(people) - 1), q] - hxy) / 0.1
                                body.position = [float(hxy[0]), float(hxy[1]), z]
                                body.velocity = [float(vel[0]), float(vel[1]), 0.0]
                            else:                                   # away: parked far outside the building
                                far = win.origin + win.size / 2 + np.array([AWAY + 5.0 * q, 0.0])
                                body.position = [float(far[0]), float(far[1]), z]
                                body.velocity = [0.0, 0.0, 0.0]
                        sense_csi[s, j:stop] = trace(scene1, stop - j)
                    else:
                        place_robot(scene0, movers0, patrol_pose[s])
                        sense_csi[s, j:stop] = trace(scene0, 1)[0]
            print(f"  stop {s + 1}/{n_stop} rendered ({perf_counter() - start:.0f}s)", flush=True)

    noise = args.noise * float(np.mean(empty_csi))
    empty_csi = np.abs(empty_csi + rng.normal(0, noise, empty_csi.shape)).astype(np.float32)
    sense_csi = np.abs(sense_csi + rng.normal(0, noise, sense_csi.shape)).astype(np.float32)

    sense_human = np.stack([human[int(a * FS):int(a * FS) + sense_n] for a in patrol["stops"][:, 0]])
    sense_present = np.stack([present_t[int(a * FS):int(a * FS) + sense_n] for a in patrol["stops"][:, 0]])
    np.savez_compressed(
        args.out, area=args.area, window=np.asarray(args.window, float), res=win.res, origin=win.origin,
        occ=win.occ, wall=win.wall, floor=win.floor, tx=tx, rx_height=RX_HEIGHT, fs=FS, scan_hz=SCAN_HZ,
        stops_map=mission["timeline"]["mapping"]["stops"], stops_patrol=patrol["stops"],
        stop_map_pose=map_pose, stop_patrol_pose=patrol_pose, empty_csi=empty_csi, sense_csi=sense_csi,
        sense_human_xy=sense_human, sense_human_present=sense_present,
        human_xy_100hz=human, human_present_100hz=present_t,
        people_xy_100hz=people, people_present_100hz=people_present, n_people=K,
        **{f"{phase}_{k}": v for phase, d in scans.items() for k, v in d.items()},
        seed=args.seed, dwell=args.dwell, dwell_map=args.dwell_map, relative_noise=args.noise,
        absent_stops=np.array(sorted(absent_stops)), stop_kind=patrol["stops"][:, 5].astype(int),
        sense_len=np.round((patrol["stops"][:, 1] - patrol["stops"][:, 0]) * FS).astype(int),
        cal_len=np.round((mission["timeline"]["mapping"]["stops"][:, 1] - mission["timeline"]["mapping"]["stops"][:, 0]) * FS).astype(int))
    print(f"Saved {args.out} ({perf_counter() - start:.0f}s)", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--area", default="Area_1")
    parser.add_argument("--window", type=float, nargs=4, default=(-21.6, 3.0, -8.0, 17.0),
                        metavar=("X0", "Y0", "X1", "Y1"), help="world window of the S3DIS map (m)")
    parser.add_argument("--tx", type=float, nargs=2, default=(-14.6, 10.2), help="fixed transmitter xy (nearest free spot)")
    parser.add_argument("--stops", type=int, default=8)
    parser.add_argument("--dwell", type=float, default=10.0, help="seconds the robot senses at each patrol stop")
    parser.add_argument("--dwell-map", type=float, default=8.0, help="empty-room calibration seconds per stop")
    parser.add_argument("--speed", type=float, default=0.4, help="robot speed (m/s)")
    parser.add_argument("--absent", type=float, default=0.25, help="fraction of stops with nobody in the area")
    parser.add_argument("--rays", type=int, default=200000)
    parser.add_argument("--depth", type=int, default=5,
                        help="ray interactions; a box wall costs two (in and out), so 5 lets a body shadow a through-wall link")
    parser.add_argument("--segment-packets", type=int, default=50)
    parser.add_argument("--noise", type=float, default=0.02)
    parser.add_argument("--seed", type=int, default=1)
    # domain randomisation: building materials and people differ between buildings
    parser.add_argument("--wall-material", default="plasterboard", help="ITU material of walls (plasterboard, brick, concrete, wood, glass)")
    parser.add_argument("--wall-thickness", type=float, default=0.1)
    parser.add_argument("--wall-height", type=float, default=2.8)
    parser.add_argument("--walk-speed", type=float, nargs=2, default=(0.6, 0.9), help="person walking speed range (m/s)")
    parser.add_argument("--people", type=int, default=1,
                        help="number of people (> 1: each has an own walk and comes and goes on their own)")
    parser.add_argument("--sense-every", type=float, default=2.5,
                        help="metres between short sensing pauses on the way (0 = only the patrol stops)")
    parser.add_argument("--pause", type=float, default=7.0, help="seconds of each sensing pause (>= 4 s CSI window)")
    parser.add_argument("--pause-s", type=float, nargs=2, default=(0.5, 2.5),
                        help="how long a walking person stays at each waypoint (seconds, min max)")
    parser.add_argument("--micro-motion", action="store_true",
                        help="paused people breathe and shift (a few cm) instead of standing perfectly still")
    parser.add_argument("--walk-out", action="store_true",
                        help="people leave and return by walking through an exit instead of vanishing in place")
    parser.add_argument("--out", type=Path, default=Path("datasets/robot_rx/area1_mission.npz"))
    args = parser.parse_args()
    generate(args)


if __name__ == "__main__":
    main()
