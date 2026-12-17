"""Input frames and labels for the multi-person networks (models/multi_person_nets.py).

One build = one mission seen under one LiDAR condition (simulation/lidar_conditions.py), exactly as the robot
would process it:

    exact scan with every present person as two walking legs  ->  condition (smoke, glass, sun, ...)  ->
    scan cleaner network (removes false returns)  ->  SLAM on the cleaned scans (scan matching + wheel odometry,
    nothing true is used)  ->  DR-SPAAM person detector  ->  frame channels drawn at the SLAM pose.

Frame = 11 grid channels (0.25 m cells) + 14 values:
    0 mapped occupied  1 mapped free  (live map from the cleaned scans so far)
    2 scan free now    3 scan hit now
    4 person score  5 dx  6 dy        (DR-SPAAM candidates)
    7 robot  8 Tx  9 Tx -> robot link (while Wi-Fi streams)
    10 returns the scan cleaner removed (where the smoke / false points are)
    11 every cell's detour from the current Tx -> robot link, exp(-detour / 2 m) (10 Dec; computed on the fly)
  values: CSI streaming flag, P(person), link distance, 8 Wi-Fi embedding values, robot moving,
          share of beams removed by the cleaner, share of beams with no return.
The first 10 channels and 12 values are exactly the old frames, so the installed networks can be measured on
the same data.

Labels per scan and person (up to 4): position, status (0 away, 1 seen by the LiDAR now, 2 present but hidden),
and where that person was one scan earlier (for the learned tracking head). "Seen" = at least one beam that
survived the condition and the cleaner hit that person within 10 m.

Part of the occupied stops become "nobody in the building" stops (people removed, the empty-building CSI
recorded at that stop used for Wi-Fi), as in the earlier "legs" version: many more real empty episodes.

    python -m models.multi_frames build --set train --procs 3
"""
from __future__ import annotations

import argparse
import json
import os
import time
import zlib
from pathlib import Path

import numpy as np

from simulation import lidar_conditions as lc

CACHE = Path(os.environ.get("KIROSHI_MP_CACHE", "D:/kiroshi_cache/mp_det2"))   # v3 builds (v1: D:/kiroshi_cache/mp)
DETECTOR = os.environ.get("KIROSHI_DETECTOR", "slam_out/det_smoke/lidar_person.pt")   # v3 (v1: slam_out/lidar_person.pt)
DATA = Path("datasets/robot_rx")
CELL, CANVAS, LIDAR_RANGE, MAX_CANDIDATES = 0.25, 80, 10.0, 8
GRID_CH, VEC_DIM, OLD_GRID, OLD_VEC = 12, 14, 10, 12
STORED_CH = 11                                   # channels kept on disk; channel 11 (link distance) is computed
MAXP = 4
EMPTY_SHARE = 0.25
# joint (visible, hidden) counts with at most 4 people: 15 classes; index 0 = nobody
JOINT = [(v, n - v) for n in range(MAXP + 1) for v in range(n + 1)]
JOINT_INDEX = {vh: i for i, vh in enumerate(JOINT)}


def mission_people(z):
    if "patrol_people_xy" in z.files:
        return z["patrol_people_xy"].astype(np.float32), z["patrol_people_present"].astype(bool)
    return z["patrol_human_xy"][:, None].astype(np.float32), z["patrol_human_present"][:, None].astype(bool)


def empty_stop_set(name, z):
    """Occupied stops turned into "nobody in the building" stops (same choice for LiDAR and Wi-Fi)."""
    rng = np.random.default_rng(zlib.crc32(f"{name}:empty".encode()))
    stops = z["stops_patrol"]
    pxy, ppr = mission_people(z)
    times = z["patrol_times"]
    out = []
    for s, (t_a, t_b, *_r) in enumerate(stops):
        inside = (times >= t_a) & (times < t_b)
        if inside.any() and ppr[inside].any(1).all() and rng.random() < EMPTY_SHARE:
            out.append(s)
    return out


def clean_run(cleaner, R, headings, bs=512):
    """Scan cleaner over a whole run at once: [n, 360] scans -> removed mask [n, 360]."""
    import torch
    from models.scan_cleaner_data import align, features
    n = len(R)
    X = np.zeros((n, 8, lc.BEAMS), np.float32)
    for i in range(n):
        p1 = align(R[i - 1], headings[i] - headings[i - 1]) if i >= 1 else R[i]
        p2 = align(R[i - 2], headings[i] - headings[i - 2]) if i >= 2 else p1
        X[i] = features(R[i], p1, p2)
    p = []
    with torch.inference_mode():
        for s in range(0, n, bs):
            p.append(torch.sigmoid(cleaner.net(torch.from_numpy(X[s:s + bs]))).numpy())
    return (np.concatenate(p) >= cleaner.threshold) & (R < lc.MAX_RANGE)


def detector_run(det, R, headings, bs=128):
    """DR-SPAAM over a whole run: features in batches, the spatial-attention memory scan by scan (rotated by
    the heading change, as at run time). Returns per scan (centres in the robot frame, scores), best first."""
    import torch
    from models.lidar_person_detector import DETECT_RANGE, DIRECTIONS, MATCH_M, TANGENTS, cutouts
    net, n, out = det.net, len(R), []
    dev = torch.device("cuda" if os.environ.get("KIROSHI_BUILD_GPU") == "1" and torch.cuda.is_available() else "cpu")
    net.to(dev)
    with torch.inference_mode():
        feats = torch.cat([net.features(torch.from_numpy(cutouts(R[s:s + bs])).to(dev)) for s in range(0, n, bs)])
        memory = None
        for i in range(n):
            if memory is not None:
                turn = (headings[i] - headings[i - 1] + np.pi) % (2 * np.pi) - np.pi
                memory = net.rotate(memory, torch.tensor([int(round(np.degrees(turn)))]), True)
            memory = net.attend(feats[i:i + 1], memory, True)
            logits, offsets = net.heads(memory)
            scores, offs, r = logits[0].sigmoid().cpu().numpy(), offsets[0].cpu().numpy(), R[i].astype(float)
            centres = DIRECTIONS * (r + offs[:, 0])[:, None] + TANGENTS * offs[:, 1:]
            keep = np.flatnonzero((r < DETECT_RANGE) & (scores >= 0.05))
            keep = keep[np.argsort(-scores[keep])]
            people, conf = [], []
            while len(keep):
                close = np.linalg.norm(centres[keep] - centres[keep[0]], axis=1) <= MATCH_M
                votes = keep[close]
                people.append(np.average(centres[votes], axis=0, weights=scores[votes] ** 2))
                conf.append(float(scores[keep[0]]))
                keep = keep[~close]
            out.append((np.asarray(people).reshape(-1, 2), np.asarray(conf)))
    return out


def build_lidar(name, cond_name, cond, cleaner_ck="slam_out/scan_cleaner.pt", use_cleaner=True, out=None):
    """One mission under one condition -> compact LiDAR-side frames + labels (npz in CACHE)."""
    import torch
    torch.set_num_threads(2)
    from models.lidar_person_detector import LidarPersonDetector, to_world
    from models.scan_cleaner import ScanCleaner
    from models.tracking_common import Grid, lidar_planes
    from simulation import s3dis_robot_mission as sim
    from slam.robot_rx_slam import StartFrame
    from slam.scan_matching_slam import ScanMatchingSlam

    tag = f"{name}_{cond_name}" + ("" if use_cleaner else "_raw")
    out = Path(out or CACHE / f"lidar_{tag}.npz")
    if out.is_file():
        return out
    t0 = time.time()
    z = np.load(DATA / f"{name}.npz")
    win = sim.Window(z["occ"], z["wall"], z["floor"], float(z["res"]), z["origin"])
    grid = Grid(z["window"])
    pose_true, times, odom = z["patrol_pose"], z["patrol_times"], z["patrol_odom"]
    pxy, ppr = mission_people(z)
    ppr = ppr.copy()
    n, K = len(pose_true), pxy.shape[1]
    stops = z["stops_patrol"]
    for s in empty_stop_set(name, z):                                   # nobody in the building at these stops
        t_a, t_b = stops[s][:2]
        ppr[(times >= t_a - 1.0) & (times < t_b + 1.0)] = False
    rng = np.random.default_rng(zlib.crc32(tag.encode()))
    surf = lc.Surfaces(win, cond, rng, people=K)
    vis = lc.visibility_profile(cond, n, rng)
    # walking legs: heading from the motion, gait phase from the distance walked
    step = np.diff(pxy, axis=0, prepend=pxy[:1])
    heading = np.arctan2(step[..., 1], step[..., 0])
    for i in range(1, n):
        still = np.hypot(step[i, :, 0], step[i, :, 1]) < 1e-3
        heading[i, still] = heading[i - 1, still]
    phase = 2 * np.pi * np.cumsum(np.hypot(step[..., 0], step[..., 1]), 0) / 1.2

    # pass 1: exact scans under the condition
    R = np.zeros((n, lc.BEAMS), np.float32)
    truth = np.zeros((n, lc.BEAMS), np.int8)
    plab = np.zeros((n, lc.BEAMS), np.int8)
    for i in range(n):
        bodies = []
        for j in range(K):
            if ppr[i, j]:
                bodies += [(c, r, j) for c, r in sim.leg_circles(pxy[i, j], heading[i, j], phase[i, j])]
        r0, lab, hxy = lc.raycast(win, pose_true[i], bodies, surf, rng)
        R[i], truth[i], plab[i] = lc.degrade(r0, lab, hxy, cond, surf, rng, vis[i])
    odo_heading = np.cumsum(np.r_[0.0, np.radians(odom[1:, 1])])     # relative turns from the wheel odometry
    # the scan cleaner network over the whole run (it reads each scan with the two before it)
    if use_cleaner:
        removed = clean_run(ScanCleaner(cleaner_ck), R, odo_heading)
    else:
        removed = np.zeros_like(R, bool)
    RC = np.where(removed, lc.MAX_RANGE, R)
    # the DR-SPAAM detector over the whole run (features batched, its scan-to-scan memory in order)
    det = detector_run(LidarPersonDetector(Path(DETECTOR)), RC, odo_heading)
    # pass 2: SLAM on the cleaned scans, frame channels at the SLAM pose, labels
    slam = ScanMatchingSlam(size_m=40.0)
    frame = StartFrame(pose_true[0])
    planes = np.zeros((n, 3, *grid.shape), bool)                        # scan free, scan hit, removed returns
    cands = np.zeros((n, MAX_CANDIDATES, 3), np.float32)
    robot = np.zeros((n, 3), np.float32)
    status = np.zeros((n, K), np.int8)
    quality = np.zeros((n, 2), np.float32)                             # removed share, no-return share
    beams = np.zeros((n, 4), np.int16)                                 # fake, fake removed, real, real removed
    for i in range(n):
        fake = truth[i] > 0
        rem = removed[i]
        beams[i] = (fake.sum(), (fake & rem).sum(), (truth[i] == 0).sum(), ((truth[i] == 0) & rem).sum())
        quality[i] = (rem.mean(), (RC[i] >= lc.MAX_RANGE).mean())
        a, mm = lc.to_rplidar(RC[i])
        est = slam.update(a, mm, (odom[i, 0], odom[i, 1]) if i else (0.0, 0.0))
        xy = frame.to_map(np.asarray(est[:2]))[0]
        h = frame.heading(est)
        robot[i] = (xy[0], xy[1], h)
        cxy, sc = det[i]
        world = to_world(cxy, xy, h)[:MAX_CANDIDATES]
        cands[i, :len(world)] = np.c_[world, sc[:MAX_CANDIDATES]]
        planes[i, :2] = lidar_planes(grid, xy, h, a, mm)
        if rem.any():
            d = lc.beam_dirs(h)[rem]
            rr, cc, ok = grid.index(xy + d * np.minimum(R[i][rem], LIDAR_RANGE)[:, None])
            planes[i, 2, rr[ok], cc[ok]] = True
        seen = (plab[i] >= 0) & ~rem & (RC[i] < lc.MAX_RANGE)
        for j in range(K):
            if ppr[i, j]:
                close = np.linalg.norm(pxy[i, j] - pose_true[i, :2]) <= LIDAR_RANGE
                status[i, j] = 1 if (close and (seen & (plab[i] == j)).any()) else 2
    step_m = np.r_[0, np.abs(odom[1:, 0]) / 1000.0]
    moving = (step_m > 0.004) | (np.r_[0, np.abs(odom[1:, 1])] > 0.3)
    slam_err = np.linalg.norm(robot[:, :2] - pose_true[:, :2], axis=1)
    CACHE.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, bounds=z["window"], planes=np.packbits(planes, axis=-1), w=grid.shape[1], cands=cands,
                        robot=robot, pose_true=pose_true.astype(np.float32), tx=z["tx"][:2], times=times,
                        people=pxy, status=status, quality=quality, beams=beams, moving=moving,
                        slam_err=slam_err.astype(np.float32), cond=json.dumps(cond), cond_name=cond_name)
    tmp.replace(out)
    print(f"{tag}: {n} scans, people seen {np.mean(status == 1):.0%} / hidden {np.mean(status == 2):.0%}, "
          f"SLAM error median {np.median(slam_err):.2f} m (95% {np.percentile(slam_err, 95):.2f}), "
          f"removed {quality[:, 0].mean():.3f}, fake removed {beams[:, 1].sum() / max(1, beams[:, 0].sum()):.2f}, "
          f"real removed {beams[:, 3].sum() / max(1, beams[:, 2].sum()):.4f} ({time.time() - t0:.0f} s)", flush=True)
    return out


def mp_csi():
    """The Wi-Fi network of the multi-person system: chosen on validation (slam_out/mp_wifi_choice.txt)."""
    if os.environ.get("KIROSHI_MP_CSI"):                 # a candidate Wi-Fi network (12 Dec), the installed one untouched
        return os.environ["KIROSHI_MP_CSI"]
    f = Path("slam_out/mp_wifi_choice.txt")
    return f.read_text().strip() if f.is_file() else "slam_out/csi_presence_free.pt"


def wifi_vectors(name, lidar_file, csi_ck=None, devices=0.0, wifi_stress=False, tag=None):
    """Wi-Fi values of every scan from the reference-free CSI network (latest 4 s at each 0.25 s decision).
    Converted empty stops use the empty-building recording of that stop. ``devices``: share of stops with a
    simulated device; ``wifi_stress``: strong ESP32 effects (packet loss bursts, gain jumps, interference)."""
    from models.csi_presence_free import ReferenceFreeCSI, device_modulation, esp32_effects, make_device

    csi_ck = csi_ck or mp_csi()
    tag = tag or Path(csi_ck).stem
    key = f"{tag}_d{int(round(devices * 100))}{'_stress' if wifi_stress else ''}"
    out = CACHE / f"vec_{name}_{key}.npz"
    with np.load(lidar_file) as d:
        times = d["times"]
    if out.is_file() and out.stat().st_mtime > Path(csi_ck).stat().st_mtime:
        with np.load(out) as d:
            if len(d["vec"]) == len(times):              # same mission, same scan times (any condition)
                return d["vec"], d["first"]
    model = ReferenceFreeCSI(csi_ck)
    z = np.load(DATA / f"{name}.npz")
    n = len(times)
    vec = np.zeros((n, 11), np.float32)
    first = np.full(n, -1, np.int64)                    # first scan of the stop (the link is drawn from there)
    stops = z["stops_patrol"]
    cal_len = z["cal_len"] if "cal_len" in z.files else np.full(len(stops), z["empty_csi"].shape[1])
    sense_len = z["sense_len"] if "sense_len" in z.files else np.full(len(stops), z["sense_csi"].shape[1])
    empty = set(empty_stop_set(name, z))
    fs = float(z["fs"])
    for s, (t_a, t_b, *_r) in enumerate(stops):
        inside = np.flatnonzero((times >= t_a) & (times < t_b))
        if not len(inside):
            continue
        # same devices / bad-Wi-Fi windows whichever Wi-Fi network reads them (fair old-vs-new tests)
        rng = np.random.default_rng(zlib.crc32(f"{name}:{s}:{key[len(tag) + 1:]}".encode()))
        dev = make_device(rng) if devices and rng.random() < devices else None
        if s in empty:
            stream = z["empty_csi"][s][:int(cal_len[s])]
        else:
            stream = z["sense_csi"][s][:int(sense_len[s])]
        if dev is not None:
            stream = stream * device_modulation(dev, len(stream), rng.uniform(0, 100))
        ends = np.arange(400, len(stream) + 1, 25)
        if not len(ends):
            continue
        wins = [stream[e - 400:e] for e in ends]
        if wifi_stress:
            wins = [stress_window(w, rng) for w in wins]
        prob, emb = model.batch(wins)
        end_t = t_a + ends / fs
        for i in inside:
            k = int(np.searchsorted(end_t, times[i], side="right") - 1)
            if s in empty:                                   # the empty recording is shorter: spread it
                k = min(int((times[i] - t_a - 4.0) / 0.25), len(ends) - 1) if times[i] - t_a >= 4.0 else -1
            if k >= 0:
                vec[i] = np.r_[1.0, prob[k], emb[k]]
                first[i] = inside[0]
    CACHE.mkdir(parents=True, exist_ok=True)
    np.savez(out, vec=vec, first=first)
    return vec, first


def stress_window(w, rng):
    """Bad Wi-Fi day: long packet-loss bursts, gain jumps, interference spikes, strong ESP32 effects."""
    from models.csi_presence_free import esp32_effects
    w = esp32_effects(w, rng, 2.0)
    n = len(w)
    for _ in range(rng.integers(1, 4)):                              # bursts of lost packets (value held)
        a = rng.integers(0, n - 10)
        w[a:a + rng.integers(10, 60)] = w[a]
    for _ in range(rng.integers(0, 6)):                              # interference spikes
        a = rng.integers(0, n)
        w[a] *= np.exp(rng.normal(0, 0.8, w.shape[1]))
    if rng.random() < 0.5:                                           # a second gain jump
        w[rng.integers(20, n - 20):] *= np.exp(rng.normal(0, 0.3))
    return np.maximum(w, 1e-6)


# --------------------------------------------------------------------------- frames for training / evaluation
SCALE = 127.0                                   # int8 storage: person score / dx / dy times 127


class MPFrames:
    """A built mission (LiDAR file + Wi-Fi values). All 11 channels of every frame live in an int8 memory-mapped
    file on D: (binary channels 0/1, person score / dx / dy x 127), so RAM holds only the spans in use."""

    def __init__(self, lidar_file, vec, first, name=None):
        from models.tracking_common import Grid
        with np.load(lidar_file) as d:
            self.grid = Grid(d["bounds"])
            self.cands, self.robot, self.tx = d["cands"], d["robot"], d["tx"]
            self.people, self.status, self.quality = d["people"], d["status"], d["quality"]
            self.moving, self.times, self.slam_err = d["moving"], d["times"], d["slam_err"]
            self.pose_true, self.beams = d["pose_true"], d["beams"]
            self.cond_name = str(d["cond_name"])
            packed, width = d["planes"], int(d["w"])
        self.file = Path(lidar_file)
        self.name = name or self.file.stem.replace("lidar_", "")
        self.n, self.K = len(self.status), self.status.shape[1]
        self.vec = np.zeros((self.n, VEC_DIM), np.float32)
        self.vec[:, :11] = vec
        self.vec[:, 11] = self.moving
        self.vec[:, 12:14] = self.quality
        self.link = np.full((self.n, 2), np.nan, np.float32)
        on = (vec[:, 0] > 0) & (first >= 0)
        self.link[on] = self.robot[first[on], :2]
        st = self.file.stat()
        shape = (self.n, STORED_CH, *self.grid.shape)
        vkey = zlib.crc32(np.ascontiguousarray(self.link).tobytes())
        cache = CACHE / "frames" / f"{self.file.stem}_{st.st_size}_{int(st.st_mtime)}_{vkey}.i8"
        if not (cache.is_file() and cache.stat().st_size == int(np.prod(shape))):
            self._render(packed, width, shape, cache)
        self.mm = np.memmap(cache, np.int8, "r", shape=shape)
        self._detour = {}                                # link -> its distance layer (a stop has one link)

    def _render(self, packed, width, shape, cache):
        from models.tracking_common import live_map, marker_planes, person_planes
        planes = np.unpackbits(packed, axis=-1, count=width).astype(bool)
        hits = np.cumsum(planes[:, 1], axis=0, dtype=np.int16)
        free = np.cumsum(planes[:, 0], axis=0, dtype=np.int16)
        cache.parent.mkdir(parents=True, exist_ok=True)
        tmp = cache.with_suffix(".tmp")
        mm = np.memmap(tmp, np.int8, "w+", shape=shape)
        for i in range(self.n):
            f = np.zeros(shape[1:], np.float32)
            f[0:2] = live_map(hits[i], free[i])
            f[2:4] = planes[i, :2]
            f[4:7] = person_planes(self.grid, self.cands[i]) * np.array([SCALE, SCALE, SCALE], np.float32)[:, None, None]
            f[7:10] = marker_planes(self.grid, self.robot[i, :2], self.tx, self.link[i])
            f[10] = planes[i, 2]
            mm[i] = np.rint(f).astype(np.int8)
        mm.flush()
        del mm
        tmp.replace(cache)

    def frames(self, start, stop):
        from models.tracking_common import detour_plane
        g = self.mm[start:stop].astype(np.float32)
        g[:, 4:7] /= SCALE
        d = np.zeros((stop - start, 1, *self.grid.shape), np.float32)
        for i in range(start, stop):
            if np.isfinite(self.link[i, 0]):
                key = (float(self.link[i, 0]), float(self.link[i, 1]))
                if key not in self._detour:
                    self._detour[key] = detour_plane(self.grid, self.tx, self.link[i])
                d[i - start] = self._detour[key]
        return np.concatenate([g, d], 1), self.vec[start:stop].copy()

    def targets(self, start, stop):
        """People cells [T, MAXP, 2] (row, col), offsets [T, MAXP, 2] (dx, dy), status [T, MAXP],
        previous-scan displacement in cells [T, MAXP, 2] (dx, dy) with its validity, joint class [T]."""
        T = stop - start
        cells = np.zeros((T, MAXP, 2), np.int64)
        offs = np.zeros((T, MAXP, 2), np.float32)
        stat = np.zeros((T, MAXP), np.int64)
        disp = np.zeros((T, MAXP, 2), np.float32)
        dvalid = np.zeros((T, MAXP), bool)
        p = self.people[start:stop]
        r, c, ok = self.grid.index(p.reshape(-1, 2))
        cells[:, :self.K] = np.stack([r, c], -1).reshape(T, self.K, 2)
        offs[:, :self.K] = self.grid.offset(p.reshape(-1, 2)).reshape(T, self.K, 2)
        st = self.status[start:stop].astype(np.int64) * ok.reshape(T, self.K)
        stat[:, :self.K] = st
        prev = self.people[max(start - 1, 0):stop - 1]
        prev_st = self.status[max(start - 1, 0):stop - 1]
        if start == 0:
            prev = np.concatenate([self.people[:1], prev])
            prev_st = np.concatenate([np.zeros_like(self.status[:1]), prev_st])
        disp[:, :self.K] = (prev - p) / CELL
        dvalid[:, :self.K] = (prev_st > 0) & (st > 0)
        v, h = (stat == 1).sum(1), (stat == 2).sum(1)
        joint = np.array([JOINT_INDEX[(int(a), int(b))] for a, b in zip(v, h)], np.int64)
        return cells, offs, stat, disp, dvalid, joint


def augment(g, cells, offs, disp, rng, canvas=CANVAS):
    """Random placement in the canvas and random flips / transpose; labels follow the geometry."""
    from models.tracking_common import place
    t, ch, h, w = g.shape
    top, left = rng.integers(0, canvas - h + 1), rng.integers(0, canvas - w + 1)
    g = place(g, canvas, top, left)
    cells = cells + np.array([top, left])
    offs, disp = offs.copy(), disp.copy()
    if rng.random() < 0.5:                                           # mirror x
        g = g[..., ::-1]
        g[:, 5] *= -1
        cells[..., 1] = canvas - 1 - cells[..., 1]
        offs[..., 0] *= -1
        disp[..., 0] *= -1
    if rng.random() < 0.5:                                           # mirror y
        g = g[..., ::-1, :]
        g[:, 6] *= -1
        cells[..., 0] = canvas - 1 - cells[..., 0]
        offs[..., 1] *= -1
        disp[..., 1] *= -1
    if rng.random() < 0.5:                                           # swap x and y
        g = g.swapaxes(-1, -2)
        g[:, [5, 6]] = g[:, [6, 5]]
        cells = cells[..., ::-1]
        offs = offs[..., ::-1]
        disp = disp[..., ::-1]
    return (np.ascontiguousarray(g), np.ascontiguousarray(cells), np.ascontiguousarray(offs),
            np.ascontiguousarray(disp))


def sensor_noise(g, v, rng):
    """Training only: the real sensors are messier than the simulator (as tracking_common.sensor_noise, for the
    11-channel / 14-value frames)."""
    t, _, h, w = g.shape
    hit = g[:, 3] > 0
    g[:, 3][hit & (rng.random(hit.shape) < rng.uniform(0, 0.15))] = 0
    g[:, 3][rng.random((t, h, w)) < rng.uniform(0, 0.0015)] = 1
    occ = g[:, 0] > 0
    g[:, 0][occ & (rng.random(occ.shape) < rng.uniform(0, 0.05))] = 0
    cand = g[:, 4] > 0
    g[:, 4] *= rng.uniform(0.7, 1.15)
    drop = cand & (rng.random((t, 1, 1)) < 0.1)
    g[:, 4:7][np.broadcast_to(drop[:, None], g[:, 4:7].shape)] = 0
    if rng.random() < 0.5:
        for i in np.flatnonzero(rng.random(t) < 0.3):
            rr, cc = np.nonzero(g[i, 3])
            if len(rr):
                k = rng.integers(len(rr))
                g[i, 4, rr[k], cc[k]] = rng.uniform(0.2, 0.8)
    np.clip(g[:, 4], 0, 1, out=g[:, 4])
    on = v[:, 0] > 0
    if on.any():
        v[on, 1:11] += rng.normal(0, 0.05, (int(on.sum()), 10)).astype(np.float32)
        v[on, 1] = np.clip(v[on, 1], 0, 1)
    return g, v


def sample_batch(missions, rng, batch, length, noise=True):
    import torch
    out = [[] for _ in range(8)]
    for _ in range(batch):
        m = missions[rng.integers(len(missions))]
        start = int(rng.integers(0, m.n - length))
        g, v = m.frames(start, start + length)
        cells, offs, stat, disp, dvalid, joint = m.targets(start, start + length)
        g, cells, offs, disp = augment(g, cells, offs, disp, rng)
        if noise:
            g, v = sensor_noise(g, v, rng)
        for lst, x in zip(out, (g, v, cells, offs, stat, disp, dvalid, joint)):
            lst.append(x)
    return [torch.from_numpy(np.stack(x)) for x in out]


# --------------------------------------------------------------------------- sets
def names_of(role):
    from models.tracking_common_names import PROCEDURAL2, TEST, TRAIN, UNSEEN, VALIDATION
    jobs = json.loads(Path("slam_out/multi_missions.json").read_text())
    j = lambda r: [x["name"] for x in jobs if x["role"] == r]
    s2 = []                                              # step 2 (12 Dec): realistic missions, only when switched on
    if os.environ.get("KIROSHI_STEP2") == "1" and Path("slam_out/step2_missions.json").is_file():
        s2 = json.loads(Path("slam_out/step2_missions.json").read_text())
    k = lambda r: [x["name"] for x in s2 if x["role"] == r and (DATA / f"{x['name']}.npz").is_file()]
    return {"train": TRAIN + PROCEDURAL2 + j("train") + k("train"), "validation": VALIDATION + j("validation") + k("validation"),
            "test_rooms": TEST + j("test_rooms"), "test_area6": UNSEEN + j("test_area6"),
            "test_procedural": j("test_procedural"), "step2_test": k("test")}[role]


def train_condition(name, k, clear_share=0.4):
    """Training condition number ``k`` of a mission (fixed per mission and k): clear air with probability
    ``clear_share``, otherwise a random harsh mixture."""
    rng = np.random.default_rng(zlib.crc32(f"{name}:cond{k}".encode()))
    if rng.random() < clear_share:
        return {}
    while True:
        c = lc.random_condition(rng)
        if c:
            return c


def _build_job(job):
    name, cond_name, cond, use_cleaner = job
    try:
        build_lidar(name, cond_name, cond, use_cleaner=use_cleaner)
        return None
    except Exception as e:                                           # report and keep going
        import traceback
        return f"{name} {cond_name}: {e}\n{traceback.format_exc()}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["build"])
    ap.add_argument("--set", required=True, help="train / validation / test_rooms / test_area6 / test_procedural / step2_test")
    ap.add_argument("--procs", type=int, default=3)
    ap.add_argument("--raw", action="store_true", help="test sets: also builds without the scan cleaner")
    ap.add_argument("--train-tag", default="t0", help="train set: t0 = 40%% clear + random harsh; t1, t2 ... = always harsh")
    ap.add_argument("--val-conditions", help="validation set: build these test conditions instead (comma-separated), "
                                             "tagged v_<condition> so the clear / harsh0 validation stays as it was")
    args = ap.parse_args()
    names = [n for n in names_of(args.set) if (DATA / f"{n}.npz").is_file()]
    jobs = []
    if args.set == "train":                                          # one build per mission
        k = int(args.train_tag[1:])
        jobs = [(n, args.train_tag, train_condition(n, k, clear_share=0.4 if k == 0 else 0.0), True) for n in names]
    elif args.set == "validation" and args.val_conditions:      # 7 Dec: weather-specific validation (v_<cond>)
        for n in names:
            jobs += [(n, f"v_{c}", lc.TEST_CONDITIONS[c], True) for c in args.val_conditions.split(",")]
    elif args.set == "validation":
        for n in names:
            jobs += [(n, "clear", {}, True), (n, "harsh0", train_condition(n, 0, clear_share=0.0), True)]
    else:
        for n in names:
            jobs += [(n, c, cond, True) for c, cond in lc.TEST_CONDITIONS.items()]
            if args.raw:
                jobs += [(n, c, lc.TEST_CONDITIONS[c], False) for c in ("smoke_medium", "smoke_dense")]
    todo = [j for j in jobs if not (CACHE / f"lidar_{j[0]}_{j[1]}{'' if j[3] else '_raw'}.npz").is_file()]
    print(f"{args.set}: {len(names)} missions, {len(jobs)} builds, {len(todo)} to do", flush=True)
    from multiprocessing import Pool
    with Pool(args.procs, maxtasksperchild=4) as pool:
        for err in pool.imap_unordered(_build_job, todo):
            if err:
                print("FAILED", err, flush=True)
    print(f"BUILD_{args.set.upper()}_DONE", flush=True)


if __name__ == "__main__":
    main()
