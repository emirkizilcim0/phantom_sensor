"""Shared by the two person-tracking networks (models/human_presence_net.py, models/human_localization_net.py).

Every LiDAR scan (5.5 Hz) becomes one input frame:

* a map grid of 0.25 m cells around where the robot started (20 x 20 m), 10 channels:
    0 mapped occupied   1 mapped free           (a live map from this robot's own scans so far: no floor
                                                  plan, no earlier mapping run; unknown = 0 in both)
    2 LiDAR free now    3 LiDAR hit now          (cells the current scan's beams crossed / ended in)
    4 person score      5 person dx  6 person dy (the DR-SPAAM network's person candidates: score and
                                                  sub-cell position, before any threshold)
    7 robot             8 Tx                     (one-hot cells)
    9 Tx -> robot link                           (the link line, drawn only while CSI is streaming)
* a vector of 12 values:
    CSI streaming flag, P(person), link distance and the 8-value embedding of the reference-free CSI
    network (models/csi_presence_free.py: no empty recording needed), robot-moving flag.

Nothing in here decides anything: it only draws what the sensors and the upstream models report. The
two networks learn presence and position from these frames.
"""
from __future__ import annotations

import os
import zlib
from pathlib import Path

import numpy as np
import torch
from torch import nn

CELL = 0.25
CANVAS = 80                     # 20 m x 20 m of 0.25 m cells; the area is placed inside it
GRID_CH = 10
VEC_DIM = 12
MAX_CANDIDATES = 8
LIDAR_RANGE = 10.0
CLASSES = ("nobody", "LoS person", "NLoS person")
SCAN_S = 0.18                   # LiDAR scan period (5.5 Hz)
# Sensor ablation (offline experiments only, never set on the robot): hide one sensor from both networks.
#   "wifi"          no Wi-Fi: the CSI vector (all but the robot-moving flag) and the link channel are zero
#   "lidar_person"  no LiDAR person sensing: the current scan (free / hit) and the DR-SPAAM person channels are
#                   zero; the robot's own map (channels 0-1, needed for SLAM anyway) stays
SENSOR_MASK = os.environ.get("KIROSHI_MASK", "")


def mask_inputs(g, v):
    if SENSOR_MASK == "wifi":
        g[:, 9] = 0
        v[:, :-1] = 0
    elif SENSOR_MASK == "lidar_person":
        g[:, 2:7] = 0
    return g, v


def just_left(cls, steps):
    """[B, T] class labels -> True where nobody is there but someone was, at most ``steps`` scans ago
    (inside this span). Used to weigh the "just left" seconds more in training."""
    t = torch.arange(cls.shape[1], device=cls.device).expand_as(cls)
    last = torch.cummax(torch.where(cls > 0, t, torch.full_like(t, -10 ** 6)), 1).values
    return (cls == 0) & (t - last <= steps)


# --------------------------------------------------------------------------- the area grid
class Grid:
    def __init__(self, bounds):
        x0, y0, x1, y1 = (float(v) for v in bounds)
        self.origin = np.array([x0, y0])
        self.shape = (int(np.ceil((y1 - y0) / CELL)), int(np.ceil((x1 - x0) / CELL)))   # rows = y, cols = x
        h, w = self.shape
        gx, gy = np.meshgrid(x0 + (np.arange(w) + 0.5) * CELL, y0 + (np.arange(h) + 0.5) * CELL)
        self.centres = np.stack([gx, gy], -1)                                        # [H, W, 2]

    def index(self, xy):
        """(row, col, inside) for points [N, 2]."""
        xy = np.atleast_2d(xy)
        c = np.floor((xy[:, 0] - self.origin[0]) / CELL).astype(int)
        r = np.floor((xy[:, 1] - self.origin[1]) / CELL).astype(int)
        return r, c, (r >= 0) & (r < self.shape[0]) & (c >= 0) & (c < self.shape[1])

    def offset(self, xy):
        """Position inside its cell, in cell units (-0.5..0.5) for x and y."""
        xy = np.atleast_2d(xy)
        rel = (xy - self.origin) / CELL
        return rel - np.floor(rel) - 0.5


def static_planes(grid, prior):
    """[2, H, W]: occupied anywhere in the cell / share of the cell known to be free (5 x 5 samples)."""
    sub = (np.arange(5) + 0.5) / 5 - 0.5
    sx, sy = np.meshgrid(sub, sub)
    pts = grid.centres[:, :, None, :] + CELL * np.stack([sx.ravel(), sy.ravel()], -1)[None, None]
    flat = pts.reshape(-1, 2)
    occ = np.asarray(prior.occupied(flat), bool).reshape(*grid.shape, -1).any(-1)
    free = np.asarray(prior.known_free(flat), float).reshape(*grid.shape, -1).mean(-1)
    return np.stack([occ.astype(np.float32), free.astype(np.float32)])


def lidar_planes(grid, robot_xy, heading, angles_cw_deg, ranges_mm):
    """[2, H, W] bool: cells the 360 beams crossed (free) and the cells they ended in (hit)."""
    from models.lidar_person_detector import DIRECTIONS, MAX_RANGE, regular_scan

    r = regular_scan(angles_cw_deg, ranges_mm)
    c, s = np.cos(heading), np.sin(heading)
    d = DIRECTIONS @ np.array([[c, s], [-s, c]])                          # beam directions, map frame
    out = np.zeros((2, *grid.shape), bool)
    t = np.arange(0.1, LIDAR_RANGE, 0.1)
    along = t[None, :] < np.minimum(r, LIDAR_RANGE)[:, None] - 0.1
    pts = np.asarray(robot_xy)[None, None] + d[:, None, :] * t[None, :, None]
    rr, cc, ok = grid.index(pts[along])
    out[0, rr[ok], cc[ok]] = True
    hit = r < min(MAX_RANGE - 0.05, LIDAR_RANGE)
    rr, cc, ok = grid.index(np.asarray(robot_xy) + d[hit] * r[hit, None])
    out[1, rr[ok], cc[ok]] = True
    return out


def person_planes(grid, cands):
    """[3, H, W]: best DR-SPAAM candidate score per cell and its sub-cell offset. ``cands`` [K, 3] (x, y, score)."""
    out = np.zeros((3, *grid.shape), np.float32)
    cands = np.asarray(cands, float).reshape(-1, 3)
    cands = cands[cands[:, 2] > 0]
    if len(cands):
        cands = cands[np.argsort(cands[:, 2])]                             # strongest written last
        r, c, ok = grid.index(cands[:, :2])
        off = grid.offset(cands[:, :2])
        for k in np.flatnonzero(ok):
            out[:, r[k], c[k]] = (cands[k, 2], off[k, 0], off[k, 1])
    return out


def marker_planes(grid, robot_xy, tx_xy, link_rx=None):
    """[3, H, W]: robot cell, Tx cell, and the Tx -> Rx line while CSI is streaming."""
    out = np.zeros((3, *grid.shape), np.float32)
    for ch, xy in ((0, robot_xy), (1, tx_xy)):
        r, c, ok = grid.index(xy)
        if ok[0]:
            out[ch, r[0], c[0]] = 1
    if link_rx is not None and np.all(np.isfinite(link_rx)):
        a, b = np.asarray(tx_xy, float), np.asarray(link_rx, float)
        n = max(2, int(np.linalg.norm(b - a) / 0.1))
        r, c, ok = grid.index(a + (b - a) * np.linspace(0, 1, n)[:, None])
        out[2, r[ok], c[ok]] = 1
    return out


def detour_plane(grid, tx_xy, link_rx=None, scale=2.0):
    """[1, H, W]: for every cell, how much longer the path Tx -> cell -> Rx is than the Tx -> Rx link, as
    exp(-detour / 2 m) (1 on the link, fading outwards); zeros while CSI is not streaming. Pure geometry of the
    current link, like the link line: it lets the networks turn the Wi-Fi network's distance-from-link output into
    a ring on the map (10 Dec 2026)."""
    out = np.zeros((1, *grid.shape), np.float32)
    if link_rx is None or not np.all(np.isfinite(link_rx)):
        return out
    h, w = grid.shape
    xs = grid.origin[0] + (np.arange(w) + 0.5) * CELL
    ys = grid.origin[1] + (np.arange(h) + 0.5) * CELL
    x, y = np.meshgrid(xs, ys)
    a, b = np.asarray(tx_xy, float)[:2], np.asarray(link_rx, float)[:2]
    d = np.hypot(x - a[0], y - a[1]) + np.hypot(x - b[0], y - b[1]) - np.linalg.norm(b - a)
    out[0] = np.exp(-d / scale)
    return out


def frame_grid(grid, static, lidar, cands, robot_xy, tx_xy, link_rx=None):
    """One input frame [10, H, W] float32."""
    return np.concatenate([static, lidar.astype(np.float32), person_planes(grid, cands),
                           marker_planes(grid, robot_xy, tx_xy, link_rx)])


def csi_vector(head, window, p3, det, moving):
    """The 11 input values while CSI streams (``window`` = latest 4 s), plus the CSI head's score."""
    from scipy.special import expit

    from models.robot_link_presence import features

    z = np.clip((features(window, head.noise, p3, det) - head.mean) / head.scale, -8, 8)
    score = float(expit(z @ head.coef + head.bias))
    return np.r_[1.0, score, np.clip(z, -5, 5) / 5, float(moving)].astype(np.float32), score


def idle_vector(moving):
    """The input vector while no CSI is available (robot driving or still collecting its first 4 s)."""
    v = np.zeros(VEC_DIM, np.float32)
    v[-1] = float(moving)
    return v


def place(grid_frames, canvas, top, left, pad_static=False):
    """Pad frames [..., C, H, W] into a canvas; outside the area counts as occupied, not free."""
    *lead, ch, h, w = grid_frames.shape
    out = np.zeros((*lead, ch, canvas, canvas), np.float32)
    if pad_static:
        out[..., 0, :, :] = 1.0
    out[..., top:top + h, left:left + w] = grid_frames
    return out


# --------------------------------------------------------------------------- network blocks
class ConvGRU(nn.Module):
    def __init__(self, cin, hid):
        super().__init__()
        self.hid = hid
        self.gates = nn.Conv2d(cin + hid, 2 * hid, 3, padding=1)
        self.cand = nn.Conv2d(cin + hid, hid, 3, padding=1)

    def forward(self, x, h):
        if h is None:
            h = x.new_zeros(x.shape[0], self.hid, *x.shape[2:])
        z, r = torch.sigmoid(self.gates(torch.cat([x, h], 1))).chunk(2, 1)
        n = torch.tanh(self.cand(torch.cat([x, r * h], 1)))
        return (1 - z) * h + z * n


def _conv(cin, cout, dil=1):
    return nn.Sequential(nn.Conv2d(cin, cout, 3, padding=dil, dilation=dil), nn.GroupNorm(8, cout), nn.ReLU())


class Encoder(nn.Module):
    """Grid + broadcast vector -> features with a ~4 m receptive field (dilations 1, 2, 4)."""

    def __init__(self, width=32, vec_dim=VEC_DIM):
        super().__init__()
        self.net = nn.Sequential(_conv(GRID_CH + vec_dim, width), _conv(width, width, 2), _conv(width, width, 4))

    def forward(self, grid, vec):
        v = vec[:, :, None, None].expand(-1, -1, *grid.shape[2:])
        return self.net(torch.cat([grid, v], 1))


class Recurrent(nn.Module):
    """Encoder + ConvGRU memory (Deep Tracking: the memory keeps people LiDAR no longer sees)."""

    def __init__(self, width=32, vec_dim=VEC_DIM):
        super().__init__()
        self.encoder = Encoder(width, vec_dim)
        self.gru = ConvGRU(width, width)

    def forward(self, grids, vecs, h=None):
        """grids [B, T, C, H, W], vecs [B, T, V] -> per-step memory [B, T, width, H, W], last memory."""
        out = []
        for t in range(grids.shape[1]):
            h = self.gru(self.encoder(grids[:, t], vecs[:, t]), h)
            out.append(h)
        return torch.stack(out, 1), h


# --------------------------------------------------------------------------- training data per mission
def build_mission(path, checkpoints=Path("slam_out"), cache_dir=Path("slam_out/feature_cache")):
    """Run the upstream models (DR-SPAAM, CSI head) over a recorded mission and store compact frames.

    Inputs use the true patrol poses (the replay uses SLAM poses, 1-3 cm off). Static channels exist for
    both the SLAM mapping-run map and the floor plan, so the networks work with either."""
    from models.domain_presence import DomainPresence
    from models.lidar_person_detector import LidarPersonDetector, to_world
    from models.robot_link_presence import RobotLinkPresence
    from models.room_calibration import MOTION_LIMIT, calibration_motion
    from models.train_presence_3do import SupervisedPresenceModel
    from simulation.s3dis_robot_mission import Window
    from slam.robot_rx_interactive import PlanMap
    from slam.robot_rx_slam import HISTORY, HOP, Mission, Occupancy, mapping_run

    path, ck = Path(path), Path(checkpoints)
    out = cache_dir / f"tracking_{path.stem}.npz"
    newest = max(path.stat().st_mtime, (ck / "lidar_person.pt").stat().st_mtime,
                 (ck / "robot_link_presence.npz").stat().st_mtime)
    if out.is_file() and out.stat().st_mtime > newest:
        return out
    mission = Mission(path)
    z = mission.z
    grid = Grid(z["window"])
    win = Window(z["occ"], z["wall"], z["floor"], float(z["res"]), z["origin"])
    slam, frame = mapping_run(path, z)
    static = np.stack([static_planes(grid, Occupancy(slam, frame)), static_planes(grid, PlanMap(win))])
    pose, times = z["patrol_pose"], z["patrol_times"]
    n = len(pose)
    lidar_model = LidarPersonDetector(ck / "lidar_person.pt")
    lidar = np.zeros((n, 2, *grid.shape), bool)
    cands = np.zeros((n, MAX_CANDIDATES, 3), np.float32)
    for i in range(n):
        xy, sc = lidar_model.candidates(z["patrol_angles"][i], z["patrol_dists"][i], pose[i, 2])
        world = to_world(xy, pose[i, :2], pose[i, 2])[:MAX_CANDIDATES]
        cands[i, :len(world)] = np.c_[world, sc[:MAX_CANDIDATES]]
        lidar[i] = lidar_planes(grid, pose[i, :2], pose[i, 2], z["patrol_angles"][i], z["patrol_dists"][i])
    step = np.r_[0, np.linalg.norm(np.diff(pose[:, :2], axis=0), axis=1)]
    turn = np.r_[0, np.abs((np.diff(pose[:, 2]) + np.pi) % (2 * np.pi) - np.pi)]
    moving = (step > 0.004) | (turn > np.radians(0.3))
    # CSI decisions at every stop, as the runtime makes them (that stop's own empty reference).
    cal_len = z.get("cal_len", np.full(len(z["empty_csi"]), z["empty_csi"].shape[1]))
    sense_len = z.get("sense_len", np.full(len(z["sense_csi"]), z["sense_csi"].shape[1]))
    head = RobotLinkPresence(ck / "robot_link_presence.npz")
    vec = np.stack([np.r_[np.zeros(10), float(m)] for m in moving]).astype(np.float32)   # legacy 11 values;
    # free_csi_vectors replaces them with the reference-free network's inputs
    link = np.full((n, 2), np.nan, np.float32)
    for s, (t_a, t_b, *_rest) in enumerate(mission.stops):
        ref = z["empty_csi"][s][:cal_len[s]]
        inside = np.flatnonzero((times >= t_a) & (times < t_b))
        if not len(inside) or calibration_motion(ref) > MOTION_LIMIT:
            continue
        head.start_stop(ref)
        p3m = SupervisedPresenceModel(ck / "3do_presence.pt", empty_packets=ref)
        dm = DomainPresence(ck / "domain_presence_erm.pt", ref)
        ends = np.arange(HISTORY, int(sense_len[s]) + 1, HOP)
        decisions = []
        for end in ends:
            w = z["sense_csi"][s][end - HISTORY:end]
            p3 = float(p3m.predict_histories(w[None])[0][0])
            decisions.append(csi_vector(head, w, p3, dm.predict_history(w), False)[0])
        end_t = t_a + ends / mission.fs
        for i in inside:
            k = np.searchsorted(end_t, times[i], side="right") - 1
            link[i] = pose[inside[0], :2]
            if k >= 0:
                vec[i] = decisions[k]
                vec[i, -1] = moving[i]
    present = z["patrol_human_present"].astype(bool)
    person = z["patrol_human_xy"].astype(np.float32)
    los = np.array([present[i] and np.linalg.norm(person[i] - pose[i, :2]) <= LIDAR_RANGE
                    and mission.truth_los(pose[i, :2], person[i]) for i in range(n)])
    cls = np.where(~present, 0, np.where(los, 1, 2)).astype(np.int64)
    cache_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, bounds=z["window"], static=static.astype(np.float32), lidar=np.packbits(lidar, axis=-1),
                        lidar_w=grid.shape[1], cands=cands, robot=pose.astype(np.float32), tx=z["tx"][:2],
                        link=link, vec=vec, cls=cls, person=person, times=times)
    print(f"{path.stem}: {n} frames, {np.mean(cls == 0):.0%} nobody, {np.mean(cls == 1):.0%} LoS, "
          f"{np.mean(cls == 2):.0%} NLoS, CSI streaming {np.mean(vec[:, 0] > 0):.0%}", flush=True)
    return out


def live_map(hits, free):
    """Map from this robot's own scans so far: cell counts of LiDAR hits and of beams passing through.
    Occupied = hit at least twice and not mostly passed through (people walking leave few hits);
    free = passed through and not occupied; never seen = 0 in both."""
    occ = (hits >= 2) & (hits >= 0.5 * free)
    return np.stack([occ, (free >= 1) & ~occ], -3).astype(np.float32)


def free_csi_vectors(mission, body, version_path, checkpoints=Path("slam_out"), cache_dir=Path("slam_out/feature_cache"),
                     model=None, tag="", devices=0.0, ck_path=None):
    """The Wi-Fi input vector of every frame from the reference-free CSI network (same windows as the
    recorded runtime: latest 4 s at each 0.25 s decision; empty stops of the legs version use the
    empty-building recording of that stop as their CSI).

    ``devices``: share of stops where a simulated device (motor, fan, moving machine) runs during the
    whole stop. It changes only the Wi-Fi signal; labels stay as they are (a device is not a person)."""
    import zlib

    from models.csi_presence_free import ReferenceFreeCSI, device_modulation, make_device
    from slam.robot_rx_slam import Mission

    ck = Path(ck_path) if ck_path else Path(checkpoints) / "csi_presence_free.pt"
    tag = tag + (f"_dev{int(round(devices * 100))}" if devices else "")
    out = cache_dir / f"csi_free{tag}_{mission}_{body}.npz"
    if out.is_file() and out.stat().st_mtime > max(ck.stat().st_mtime, Path(version_path).stat().st_mtime):
        with np.load(out) as d:
            return d["vec"]
    model = model or ReferenceFreeCSI(ck)
    m = Mission(DATA / f"{mission}.npz")
    z = m.z
    with np.load(version_path) as d:
        old, cls, times = d["vec"], d["cls"], d["times"]
    with np.load(build_mission(DATA / f"{mission}.npz")) as d:
        base_cls = d["cls"]
    cal_len = z.get("cal_len", np.full(len(z["empty_csi"]), z["empty_csi"].shape[1]))
    sense_len = z.get("sense_len", np.full(len(z["sense_csi"]), z["sense_csi"].shape[1]))
    vec = None
    for s, (t_a, t_b, *_rest) in enumerate(m.stops):
        inside = np.flatnonzero((times >= t_a) & (times < t_b))
        streaming = inside[old[inside, 0] > 0]
        if not len(streaming):
            continue
        rng = np.random.default_rng(zlib.crc32(f"{mission}:{body}:{s}:device".encode()))
        dev = make_device(rng) if devices and rng.random() < devices else None
        if (cls[inside] == 0).all() and (base_cls[inside] > 0).all():       # an empty stop of the legs version
            ref = z["empty_csi"][s][:cal_len[s]]
            if dev is not None:
                ref = ref * device_modulation(dev, len(ref), rng.uniform(0, 100))
            wins = [ref[e - 400:e] for e in range(400, len(ref) + 1, 25)]
            pick = [min(k * len(wins) // len(streaming), len(wins) - 1) for k in range(len(streaming))]
        else:
            ends = np.arange(400, int(sense_len[s]) + 1, 25)
            end_t = t_a + ends / m.fs
            pick = [int(np.searchsorted(end_t, times[i], side="right") - 1) for i in streaming]
            stream = z["sense_csi"][s][:int(sense_len[s])]
            if dev is not None:
                stream = stream * device_modulation(dev, len(stream), rng.uniform(0, 100))
            wins = [stream[e - 400:e] for e in ends]
        prob, emb = model.batch(wins)
        if vec is None:                                     # [flag, P(person), Wi-Fi features..., moving]
            vec = np.zeros((len(old), emb.shape[1] + 3), np.float32)
            vec[:, -1] = old[:, -1]
        for i, k in zip(streaming, pick):
            vec[i] = np.r_[1.0, prob[k], emb[k], old[i, -1]]
    if vec is None:                                         # no still period at all
        vec = np.stack([idle_vector(mv) for mv in old[:, -1]])
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, vec=vec)
    return vec


def _dyn_cache():
    import os
    d = Path(os.environ.get("KIROSHI_DYN_CACHE", "D:/kiroshi_cache"))
    try:
        d.mkdir(parents=True, exist_ok=True)
        return d
    except OSError:
        return None


DYN_CACHE = _dyn_cache()


class MissionFrames:
    """A built mission in memory; renders input frames for any span of steps."""

    def __init__(self, path, vec=None):
        with np.load(path) as d:
            self.grid = Grid(d["bounds"])
            lidar = np.unpackbits(d["lidar"], axis=-1, count=int(d["lidar_w"])).astype(bool)
            self.cands, self.robot, self.tx = d["cands"], d["robot"], d["tx"]
            self.link, self.vec, self.cls, self.person = d["link"], d["vec"], d["cls"], d["person"]
        if vec is not None:
            self.vec = vec
        self.name = Path(path).stem.replace("tracking_", "")
        self.n = len(self.cls)
        # Live map counts (what this robot has seen up to each frame) and the per-scan channels, drawn once.
        self.hits = np.cumsum(lidar[:, 1], axis=0, dtype=np.int16)
        self.free = np.cumsum(lidar[:, 0], axis=0, dtype=np.int16)
        # The per-scan channels are the big array (~120 MB per run). With many missions they live in a
        # memory-mapped file on disk (DYN_CACHE), so RAM only holds the spans being trained on.
        st = Path(path).stat()
        cache = DYN_CACHE / f"{self.name}_{st.st_size}_{int(st.st_mtime)}.f16" if DYN_CACHE else None
        shape = (self.n, 8, *self.grid.shape)
        if cache is not None and cache.is_file() and cache.stat().st_size == int(np.prod(shape)) * 2:
            self.dynamic = np.memmap(cache, np.float16, "r", shape=shape)
            return
        empty = np.zeros((2, *self.grid.shape), np.float32)
        dyn = np.stack([frame_grid(self.grid, empty, lidar[i], self.cands[i], self.robot[i, :2],
                                   self.tx, self.link[i])[2:] for i in range(self.n)]).astype(np.float16)
        if cache is not None and dyn.shape == shape:
            tmp = cache.with_suffix(".tmp")
            mm = np.memmap(tmp, np.float16, "w+", shape=shape)
            mm[:] = dyn
            mm.flush()
            del mm, dyn
            tmp.replace(cache)
            self.dynamic = np.memmap(cache, np.float16, "r", shape=shape)
        else:
            self.dynamic = dyn

    def frames(self, start, stop, prior=None):
        dyn = self.dynamic[start:stop].astype(np.float32)
        g, v = np.concatenate([live_map(self.hits[start:stop], self.free[start:stop]), dyn], 1), self.vec[start:stop]
        return mask_inputs(g, v.copy()) if SENSOR_MASK else (g, v)

    def targets(self, start, stop):
        """Class, person cell (row, col) and sub-cell offset (dx, dy) per step."""
        r, c, ok = self.grid.index(self.person[start:stop])
        return self.cls[start:stop], np.c_[r, c], self.grid.offset(self.person[start:stop]), ok


def augment(grids, cells, offsets, rng, canvas=CANVAS):
    """Random placement in the canvas plus a random flip / transpose (offsets follow the geometry)."""
    t, ch, h, w = grids.shape
    top, left = rng.integers(0, canvas - h + 1), rng.integers(0, canvas - w + 1)
    g = place(grids, canvas, top, left)
    cells = cells + [top, left]
    offsets = offsets.copy()
    if rng.random() < 0.5:                                                    # mirror x
        g = g[..., ::-1]
        g[:, 5] *= -1
        cells[:, 1] = canvas - 1 - cells[:, 1]
        offsets[:, 0] *= -1
    if rng.random() < 0.5:                                                    # mirror y
        g = g[..., ::-1, :]
        g[:, 6] *= -1
        cells[:, 0] = canvas - 1 - cells[:, 0]
        offsets[:, 1] *= -1
    if rng.random() < 0.5:                                                    # swap x and y
        g = g.swapaxes(-1, -2)
        g[:, [5, 6]] = g[:, [6, 5]]
        cells = cells[:, ::-1]
        offsets = offsets[:, ::-1]
    return np.ascontiguousarray(g), np.ascontiguousarray(cells), np.ascontiguousarray(offsets)


def sensor_noise(g, v, rng):
    """Training only: a real LiDAR, SLAM and Wi-Fi are messier than the simulator. Missing and spurious
    beam hits, weaker / missed / false DR-SPAAM candidates, map cells lost or wrongly occupied, noisy
    Wi-Fi features. ``g`` [T, C, H, W] canvas frames, ``v`` [T, V]; both changed in place."""
    t, _, h, w = g.shape
    hit = g[:, 3] > 0
    g[:, 3][hit & (rng.random(hit.shape) < rng.uniform(0, 0.15))] = 0              # beams that returned nothing
    g[:, 3][rng.random((t, h, w)) < rng.uniform(0, 0.0015)] = 1                     # spurious returns
    occ = g[:, 0] > 0
    g[:, 0][occ & (rng.random(occ.shape) < rng.uniform(0, 0.05))] = 0               # map: wall cells missing
    cand = g[:, 4] > 0
    g[:, 4] *= rng.uniform(0.7, 1.15)                                               # detector confidence shift
    drop = cand & (rng.random((t, 1, 1)) < 0.1)                                     # whole scans with misses
    g[:, 4:7][np.broadcast_to(drop[:, None], g[:, 4:7].shape)] = 0
    if rng.random() < 0.5:                                                          # false candidates on clutter
        steps = np.flatnonzero(rng.random(t) < 0.3)
        for i in steps:
            rr, cc = np.nonzero(g[i, 3])
            if len(rr):
                k = rng.integers(len(rr))
                g[i, 4, rr[k], cc[k]] = rng.uniform(0.2, 0.8)
    np.clip(g[:, 4], 0, 1, out=g[:, 4])
    on = v[:, 0] > 0
    if on.any():
        v[on, 1:-1] += rng.normal(0, 0.05, (int(on.sum()), v.shape[1] - 2)).astype(np.float32)
        v[on, 1] = np.clip(v[on, 1], 0, 1)
    return g, v


def sample_batch(missions, rng, batch, length, noise=True):
    """Training batch: random spans of ``length`` steps from random missions (with sensor noise)."""
    grids, vecs, cls, cells, offs, valid = [], [], [], [], [], []
    for _ in range(batch):
        m = missions[rng.integers(len(missions))]
        start = rng.integers(0, m.n - length)
        g, v = m.frames(start, start + length)
        c, cell, off, ok = m.targets(start, start + length)
        g, cell, off = augment(g, cell, off, rng)
        if noise:
            g, v = sensor_noise(g, v.copy(), rng)
        grids.append(g), vecs.append(v), cls.append(c), cells.append(cell), offs.append(off), valid.append(ok)
    return (torch.from_numpy(np.stack(grids)), torch.from_numpy(np.stack(vecs)), torch.from_numpy(np.stack(cls)),
            torch.from_numpy(np.stack(cells)), torch.from_numpy(np.stack(offs).astype(np.float32)),
            torch.from_numpy(np.stack(valid)))


# --------------------------------------------------------------------------- mission split
DATA = Path("datasets/robot_rx")
from models.tracking_common_names import PROCEDURAL, PROCEDURAL2, TEST, TRAIN, VALIDATION  # noqa: E402

# procedural buildings are used for training only when KIROSHI_TRAIN_PROCEDURAL=1 / 2
if os.environ.get("KIROSHI_TRAIN_PROCEDURAL") == "1":
    TRAIN = TRAIN + PROCEDURAL
elif os.environ.get("KIROSHI_TRAIN_PROCEDURAL") == "2":
    TRAIN = TRAIN + PROCEDURAL2


BODIES = ("circle", "legs")
EMPTY_STOP_SHARE = 0.3          # legs version: share of occupied stops turned into "nobody there" stops


def empty_stops(path, data, present, rng, checkpoints):
    """Turn some occupied stops into empty ones, with real empty CSI: the 8 s that the mapping run
    recorded at that stop with nobody in the building. The person is also removed from the LiDAR.
    Modifies ``present`` and ``data["vec"]`` in place."""
    from models.domain_presence import DomainPresence
    from models.robot_link_presence import RobotLinkPresence
    from models.room_calibration import MOTION_LIMIT, calibration_motion
    from models.train_presence_3do import SupervisedPresenceModel
    from slam.robot_rx_slam import HISTORY, HOP

    with np.load(path) as z:
        stops, empty = z["stops_patrol"], z["empty_csi"]
        cal_len = z["cal_len"] if "cal_len" in z.files else np.full(len(empty), empty.shape[1])
    times, vec = data["times"], data["vec"]
    head = RobotLinkPresence(checkpoints / "robot_link_presence.npz")
    for s, (t_a, t_b, *_rest) in enumerate(stops):
        inside = np.flatnonzero((times >= t_a) & (times < t_b))
        streaming = inside[vec[inside, 0] > 0]
        if not len(streaming) or not present[inside].all() or rng.random() > EMPTY_STOP_SHARE:
            continue
        ref = empty[s][:cal_len[s]]
        if calibration_motion(ref) > MOTION_LIMIT:
            continue
        head.start_stop(ref)
        p3m = SupervisedPresenceModel(checkpoints / "3do_presence.pt", empty_packets=ref)
        dm = DomainPresence(checkpoints / "domain_presence_erm.pt", ref)
        windows = []
        for end in range(HISTORY, len(ref) + 1, HOP):
            w = ref[end - HISTORY:end]
            windows.append(csi_vector(head, w, float(p3m.predict_histories(w[None])[0][0]),
                                      dm.predict_history(w), False)[0])
        for k, i in enumerate(streaming):                          # one decision per 0.25 s, as recorded
            v = windows[min(k * len(windows) // max(len(streaming), 1), len(windows) - 1)].copy()
            v[-1] = vec[i, -1]
            vec[i] = v
        present[inside] = False


def build_variant(path, body, checkpoints=Path("slam_out"), cache_dir=Path("slam_out/feature_cache")):
    """A mission seen with a given LiDAR body, labelled by what the LiDAR actually hits.

    * ``circle``: the recorded scans (person = one 0.2 m circle); only the labels change.
    * ``legs``: the patrol scans are raycast again with two walking legs (what a LiDAR at robot height
      sees) and the DR-SPAAM network runs on them. The person also leaves for 10-30 s stretches while
      the robot drives (no CSI then, so the recorded CSI stays valid): more "nobody" examples.
    Both: LoS = at least one beam hits the person (within 10 m), NLoS = present but no beam hits.
    The CSI inputs are those of the recorded mission (the radio does not depend on the LiDAR body)."""
    from models.lidar_person_detector import LidarPersonDetector, to_world
    from simulation import s3dis_robot_mission as sim

    path = Path(path)
    base = build_mission(path, checkpoints, cache_dir)
    out = cache_dir / f"tracking_{path.stem}_{body}.npz"
    if out.is_file() and out.stat().st_mtime > base.stat().st_mtime:
        return out
    with np.load(base) as d:
        data = {k: d[k] for k in d.files}
    with np.load(path) as z:
        win = sim.Window(z["occ"], z["wall"], z["floor"], float(z["res"]), z["origin"])
        pose, angles0, dists0 = z["patrol_pose"], z["patrol_angles"], z["patrol_dists"]
    grid = Grid(data["bounds"])
    person, n = data["person"], len(data["cls"])
    present = data["cls"] > 0
    rng = np.random.default_rng(zlib.crc32(f"{path.stem}:{body}".encode()))
    step = np.diff(person, axis=0, prepend=person[:1])
    walk_heading = np.arctan2(step[:, 1], step[:, 0])
    for i in range(1, n):                                       # keep the last heading while standing
        if np.hypot(*step[i]) < 1e-3:
            walk_heading[i] = walk_heading[i - 1]
    phase = 2 * np.pi * np.cumsum(np.hypot(step[:, 0], step[:, 1])) / 1.2
    if body == "legs":                                          # extra absences while driving (no CSI)
        driving = data["vec"][:, 0] == 0
        target, added = int(0.15 * driving.sum()), 0
        while added < target:
            i = int(rng.choice(np.flatnonzero(driving & present)))
            for k in range(i, min(n, i + int(rng.integers(55, 165)))):
                if not driving[k]:
                    break
                added += int(present[k])
                present[k] = False
        empty_stops(path, data, present, rng, checkpoints)
    model = LidarPersonDetector(checkpoints / "lidar_person.pt") if body == "legs" else None
    lidar = np.zeros((n, 2, *grid.shape), bool)
    cands = data["cands"].copy()
    visible = np.zeros(n, bool)
    for i in range(n):
        if not present[i]:
            bodies = None
        elif body == "legs":
            bodies = [(c, r, 0) for c, r in sim.leg_circles(person[i], walk_heading[i], phase[i])]
        else:
            bodies = [(person[i], sim.HUMAN_LIDAR_RADIUS, 0)]
        a, r, hits = sim.lidar_scan(win, pose[i], bodies=bodies, rng=rng, return_hits=True)
        visible[i] = bool(present[i] and (hits == 0).any() and np.linalg.norm(person[i] - pose[i, :2]) <= LIDAR_RANGE)
        if body == "legs":
            xy, sc = model.candidates(a, r, pose[i, 2])
            world = to_world(xy, pose[i, :2], pose[i, 2])[:MAX_CANDIDATES]
            cands[i] = 0
            cands[i, :len(world)] = np.c_[world, sc[:MAX_CANDIDATES]]
            lidar[i] = lidar_planes(grid, pose[i, :2], pose[i, 2], a, r)
        else:
            lidar[i] = lidar_planes(grid, pose[i, :2], pose[i, 2], angles0[i], dists0[i])
    data.update(lidar=np.packbits(lidar, axis=-1), cands=cands,
                cls=np.where(~present, 0, np.where(visible, 1, 2)).astype(np.int64))
    np.savez_compressed(out, **data)
    c = data["cls"]
    print(f"{path.stem} [{body}]: {n} frames, {np.mean(c == 0):.0%} nobody, {np.mean(c == 1):.0%} LoS, "
          f"{np.mean(c == 2):.0%} NLoS", flush=True)
    return out


DEVICE_STOPS = 0.35            # training and validation: share of stops with a simulated device running


def load(names, bodies=BODIES, devices=0.0, csi_model=None, csi_tag="", csi_ck=None):
    """Missions with their Wi-Fi inputs. ``devices`` = share of stops with a simulated device;
    ``csi_model`` / ``csi_tag`` / ``csi_ck`` = another Wi-Fi network (before/after comparisons)."""
    out = []
    for n in names:
        if (DATA / f"{n}.npz").is_file():
            for b in bodies:
                version = build_variant(DATA / f"{n}.npz", b)
                out.append(MissionFrames(version, free_csi_vectors(n, b, version, model=csi_model, tag=csi_tag,
                                                                   devices=devices, ck_path=csi_ck)))
    return out


def adapt_wifi_only(net, extra=()):
    """Freeze a decision network except the input weights that read the Wi-Fi values: the encoder's first
    convolution, only on the Wi-Fi input channels (streaming flag, P(person), link distance, embedding;
    not the map channels and not the robot-moving flag), plus ``extra`` (weight, first column, last column)
    slices. While the robot drives the Wi-Fi values are zero, so the network then behaves exactly as before.
    Returns the parameters to optimise (use no weight decay: it would also shrink the frozen columns)."""
    for p in net.parameters():
        p.requires_grad_(False)
    conv = net.rec.encoder.net[0][0]
    slices = [(conv.weight, GRID_CH, GRID_CH + VEC_DIM - 1)] + list(extra)
    params = []
    for w, lo, hi in slices:
        w.requires_grad_(True)
        mask = torch.zeros_like(w)
        mask[:, lo:hi] = 1
        w.register_hook(lambda g, m=mask: g * m)
        params.append(w)
    return params


def run_sequence(net, mission, device, prior=0, chunk=200):
    """Run a recurrent network through a whole mission in order (memory carried). Returns per-step outputs."""
    canvas = max(CANVAS, int(np.ceil(max(mission.grid.shape) / 8) * 8))
    h, w = mission.grid.shape
    top, left = (canvas - h) // 2, (canvas - w) // 2
    state, outs = None, []
    with torch.no_grad():
        for start in range(0, mission.n, chunk):
            g, v = mission.frames(start, min(mission.n, start + chunk), prior)
            g = torch.from_numpy(place(g, canvas, top, left))[None].to(device)
            out, state = net(g, torch.from_numpy(v)[None].to(device), state)
            outs.append(net.crop(out, top, left, h, w))
    return [torch.cat(o, 1)[0].cpu() for o in zip(*outs)] if isinstance(outs[0], tuple) else torch.cat(outs, 1)[0].cpu()
