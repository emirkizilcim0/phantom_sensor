"""DR-SPAAM-style person detector for the robot's 2D LiDAR.

Re-implements the method of RWTHVision/2D_lidar_person_detection (DROW3 and DR-SPAAM; Jia, Hermans
and Leibe, IROS 2020) for the simulated RPLIDAR (360 beams, 5.5 Hz) and trains it here. Nothing is
downloaded.

* Cutouts (DROW): every beam gets a window 1.0 m wide centred on its return, resampled to 48 points,
  depth-clipped to +-0.5 m around the centre and normalised. A person looks the same at 1 m and 8 m.
* A 1D CNN turns each cutout into a feature. Two heads give P(person) for that point and the offset
  from the point to the person's centre.
* DR-SPAAM spatial-attention memory: each beam's feature is fused with the memory of earlier scans in
  a +-7 beam neighbourhood (learned attention weights). The memory is first rotated by the robot's
  heading change and then updated auto-regressively (alpha 0.5). Legs that are hidden or merged in
  one scan stay supported by earlier scans.
* Every beam votes for a centre, and votes within 0.5 m are merged.

Training data: simulated scans of people as two scissoring legs or a torso, in Area_1 outside the
northern test window, plus the patrol scans of the training mission. The detection threshold is
picked on a separate mission and tested on the north window and on Area_5, a building never used
in training.

    python -m models.lidar_person_detector train       # a few minutes with a GPU
    python -m models.lidar_person_detector evaluate
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

DATA = Path("datasets/robot_rx")
CHECKPOINT = Path("slam_out/lidar_person.pt")
FORMAT = "dr_spaam_sim_v2"
BEAMS = 360
WIDTH_M, DEPTH_M, POINTS = 1.0, 0.5, 48        # DROW cutout: window width, depth window, samples
MAX_RANGE = 12.0
DETECT_RANGE = 10.0                            # people are reported up to this range
WINDOW = 7                                     # attention neighbourhood: +-7 beams (+-7 deg)
ALPHA = 0.5                                    # memory update weight
MATCH_M = 0.5                                  # a detection within 0.5 m of a person is correct
MAP_CLEARANCE = 0.15                           # a body centre is >= ~0.17 m from walls; SLAM walls are a bit thick
TRAIN_AREA = ("Area_1", (-22.5, -2.0, 1.9, 22.0))   # Area_1 south of the north test window (y 27..41)
TEST_AREA = ("Area_5", (-37.8, -23.2, 28.5, 21.4))


# --------------------------------------------------------------------------- scan preprocessing
def regular_scan(angles_cw_deg, ranges_mm):
    """RPLIDAR scan -> 360 ranges (m), index = clockwise angle in degrees; no return -> MAX_RANGE."""
    a = np.asarray(angles_cw_deg, float).ravel()
    r = np.asarray(ranges_mm, float).ravel() * 1e-3
    if a.shape != r.shape:
        raise ValueError("Need one range per beam angle")
    out = np.full(BEAMS, MAX_RANGE)
    ok = np.isfinite(a) & np.isfinite(r) & (r >= 0.12) & (r < MAX_RANGE)
    np.minimum.at(out, np.rint(a[ok]).astype(int) % BEAMS, r[ok])
    return out


DIRECTIONS = np.column_stack([np.cos(-np.deg2rad(np.arange(BEAMS))), np.sin(-np.deg2rad(np.arange(BEAMS)))])
TANGENTS = np.column_stack([-DIRECTIONS[:, 1], DIRECTIONS[:, 0]])


def cutouts(ranges, beams=None):
    """DROW cutouts [N, len(beams), 2, POINTS]: normalised depth and the centre range (for density)."""
    r = np.atleast_2d(ranges)
    beams = np.arange(BEAMS) if beams is None else np.asarray(beams)
    centre = r[:, beams]                                                        # [N, M]
    half = np.degrees(np.arctan(0.5 * WIDTH_M / np.maximum(centre, 0.1)))
    pos = beams[None, :, None] + half[..., None] * np.linspace(-1, 1, POINTS)  # [N, M, P] in beams
    idx = np.rint(pos).astype(int) % BEAMS
    window = r[np.arange(len(r))[:, None, None], idx]
    depth = np.clip(window - centre[..., None], -DEPTH_M, DEPTH_M) / DEPTH_M
    scale = np.broadcast_to(np.minimum(centre, DETECT_RANGE)[..., None] / DETECT_RANGE, depth.shape)
    return np.stack([depth, scale], axis=2).astype(np.float32)


# --------------------------------------------------------------------------- network
def _block(i, o):
    return nn.Sequential(nn.Conv1d(i, o, 3, padding=1), nn.BatchNorm1d(o), nn.LeakyReLU(0.1))


class DrSpaam(nn.Module):
    """DROW3 cutout backbone + DR-SPAAM spatial-attention memory + classification/offset heads."""

    def __init__(self, width=(32, 64, 96)):
        super().__init__()
        a, b, c = width
        self.backbone = nn.Sequential(_block(2, a), _block(a, a), nn.MaxPool1d(2),
                                      _block(a, b), _block(b, b), nn.MaxPool1d(2),
                                      _block(b, c), _block(c, c), nn.MaxPool1d(2),
                                      nn.AdaptiveAvgPool1d(1), nn.Flatten())
        self.key = nn.Linear(c, 32)
        self.cls = nn.Sequential(nn.Linear(c, 64), nn.LeakyReLU(0.1), nn.Linear(64, 1))
        self.reg = nn.Sequential(nn.Linear(c, 64), nn.LeakyReLU(0.1), nn.Linear(64, 2))
        self.dim = c

    def features(self, cut):                       # [..., 2, P] -> [..., C]
        lead = cut.shape[:-2]
        return self.backbone(cut.reshape(-1, 2, POINTS)).reshape(*lead, self.dim)

    def attend(self, feat, memory, circular):
        """Fuse the current features [B, M, C] with the (already rotated) memory [B, M, C]."""
        if memory is None:
            return feat
        m = feat.shape[1]
        idx = torch.arange(m, device=feat.device)[:, None] + torch.arange(-WINDOW, WINDOW + 1, device=feat.device)[None]
        idx = idx % m if circular else idx.clamp(0, m - 1)
        neigh = memory[:, idx]                                                 # [B, M, 2K+1, C]
        weight = ((self.key(feat)[:, :, None] * self.key(neigh)).sum(-1) / np.sqrt(32)).softmax(-1)
        return ALPHA * (weight[..., None] * neigh).sum(2) + (1 - ALPHA) * feat

    def heads(self, feat):
        return self.cls(feat)[..., 0], self.reg(feat)

    @staticmethod
    def rotate(memory, shift, circular):
        """Rotate the memory by the heading change: a fixed point moves from beam b to b + shift."""
        m = memory.shape[1]
        idx = torch.arange(m, device=memory.device)[None] - shift.to(memory.device)[:, None]
        idx = idx % m if circular else idx.clamp(0, m - 1)
        return torch.gather(memory, 1, idx[..., None].expand(-1, -1, memory.shape[2]))

    def forward(self, cut, shifts, circular=False):
        """cut [B, T, M, 2, P], shifts [B, T] (beams) -> logits [B, T, M], offsets [B, T, M, 2]."""
        feats = self.features(cut)
        memory, logits, offsets = None, [], []
        for t in range(cut.shape[1]):
            if memory is not None:
                memory = self.rotate(memory, shifts[:, t], circular)
            memory = self.attend(feats[:, t], memory, circular)
            lg, off = self.heads(memory)
            logits.append(lg)
            offsets.append(off)
        return torch.stack(logits, 1), torch.stack(offsets, 1)


# --------------------------------------------------------------------------- runtime detector
class LidarPersonDetector:
    """Stateful: call once per scan, in order. ``heading_rad`` (SLAM) rotates the temporal memory."""

    def __init__(self, checkpoint=CHECKPOINT):
        cfg = torch.load(checkpoint, weights_only=True, map_location="cpu")
        if cfg.get("kind") != FORMAT:
            raise ValueError(f"{checkpoint} is not a {FORMAT} checkpoint: run "
                             "python -m models.lidar_person_detector train")
        self.net = DrSpaam(tuple(cfg["width"])).eval()
        self.net.load_state_dict(cfg["weights"])
        self.threshold = float(cfg["threshold"])
        self.map_threshold = float(cfg["map_threshold"])
        self.reset()

    def reset(self):
        self.memory, self.heading = None, None

    @torch.inference_mode()
    def _beams(self, angles_deg, ranges_mm, heading_rad):
        r = regular_scan(angles_deg, ranges_mm)
        feat = self.net.features(torch.from_numpy(cutouts(r)))                  # [1, 360, C]
        memory = self.memory
        if memory is not None:
            turn = 0.0 if heading_rad is None or self.heading is None else \
                (heading_rad - self.heading + np.pi) % (2 * np.pi) - np.pi
            memory = self.net.rotate(memory, torch.tensor([int(round(np.degrees(turn)))]), True)
        self.memory = self.net.attend(feat, memory, True)
        self.heading = heading_rad
        logits, offsets = self.net.heads(self.memory)
        return logits[0].sigmoid().numpy(), offsets[0].numpy(), r

    def candidates(self, angles_deg, ranges_mm, heading_rad=None):
        """All voted centres (robot frame: x forward, y left, metres) with scores, best first."""
        scores, offsets, r = self._beams(angles_deg, ranges_mm, heading_rad)
        centres = DIRECTIONS * (r + offsets[:, 0])[:, None] + TANGENTS * offsets[:, 1:]
        keep = np.flatnonzero((r < DETECT_RANGE) & (scores >= 0.05))
        keep = keep[np.argsort(-scores[keep])]
        people, confidence = [], []
        while len(keep):
            close = np.linalg.norm(centres[keep] - centres[keep[0]], axis=1) <= MATCH_M
            votes = keep[close]
            people.append(np.average(centres[votes], axis=0, weights=scores[votes] ** 2))
            confidence.append(float(scores[keep[0]]))
            keep = keep[~close]
        return np.asarray(people).reshape(-1, 2), np.asarray(confidence)

    def predict(self, angles_deg, ranges_mm, heading_rad=None):
        xy, scores = self.candidates(angles_deg, ranges_mm, heading_rad)
        keep = scores >= self.threshold
        return xy[keep], scores[keep]

    def predict_map(self, angles_deg, ranges_mm, robot_xy, heading_rad, prior=None):
        """Detections in map coordinates. With a prior map, centres must be in known free space
        (>= MAP_CLEARANCE from obstacles): furniture legs and wall corners are rejected."""
        xy, scores = self.candidates(angles_deg, ranges_mm, heading_rad)
        world = to_world(xy, robot_xy, heading_rad)
        if prior is None:
            ok = scores >= self.threshold
        else:
            ok = scores >= self.map_threshold
            if len(world):
                ok &= prior.known_free(world) & (prior.clearance(world) > MAP_CLEARANCE)
        return world[ok], scores[ok]


def to_world(xy, robot_xy, heading):
    c, s = np.cos(heading), np.sin(heading)
    return np.atleast_2d(xy).reshape(-1, 2) @ np.array([[c, s], [-s, c]]) + np.asarray(robot_xy)[:2]


def to_robot(xy, pose):
    c, s = np.cos(pose[2]), np.sin(pose[2])
    d = np.atleast_2d(xy) - pose[:2]
    return np.column_stack([c * d[:, 0] + s * d[:, 1], -s * d[:, 0] + c * d[:, 1]])


# --------------------------------------------------------------------------- data
class Sequences:
    """Scan sequences with per-beam labels: ranges [N,T,360], label [N,T,360] (1 person, 0 not,
    -1 ignore), centre [N,T,360,2] (robot frame), shift [N,T] (heading change, beams), people per
    scan (robot-frame centres of people with returns, for detection metrics), poses [N,T,3]."""

    def __init__(self):
        self.ranges, self.label, self.centre, self.shift, self.people, self.poses = [], [], [], [], [], []

    def add(self, ranges, label, centre, shift, people, poses):
        self.ranges.append(np.asarray(ranges, np.float32))
        self.label.append(np.asarray(label, np.int8))
        self.centre.append(np.asarray(centre, np.float32))
        self.shift.append(np.asarray(shift, np.int16))
        self.people.append(people)
        self.poses.append(np.asarray(poses, float))

    def arrays(self):
        return (np.stack(self.ranges), np.stack(self.label), np.stack(self.centre), np.stack(self.shift))


def _shift(h_new, h_old):
    return int(round(np.degrees((h_new - h_old + np.pi) % (2 * np.pi) - np.pi)))


def synthetic(win, count, length, seed):
    """Random robot motion and 0-2 people (two scissoring legs or a torso), raycast on the plan."""
    from scipy import ndimage

    from simulation import s3dis_robot_mission as sim

    rng = np.random.default_rng(seed)
    robot_cells = sim.cell_xy(win, np.argwhere(sim.largest_component(sim.plan_grid(win, 0.25))))
    walk_cells = sim.cell_xy(win, np.argwhere(sim.plan_grid(win, 0.15)))
    clear = ndimage.distance_transform_edt(~win.occ) * win.res

    def clearance(xy):
        r, c = win.to_cell(xy)
        return clear[np.clip(r, 0, clear.shape[0] - 1), np.clip(c, 0, clear.shape[1] - 1)]

    dt = 1 / sim.SCAN_HZ
    data = Sequences()
    for _ in range(count):
        pose = np.r_[robot_cells[rng.integers(len(robot_cells))], rng.uniform(-np.pi, np.pi)]
        v = rng.uniform(0, 0.45) if rng.random() < 0.7 else 0.0
        w = rng.uniform(-0.7, 0.7) if rng.random() < 0.6 else 0.0
        people = []
        for _ in range(rng.choice(3, p=[0.2, 0.65, 0.15])):
            dist = np.linalg.norm(walk_cells - pose[:2], axis=1)
            near = walk_cells[(dist > 0.6) & (dist < 10.5)]
            if len(near):
                people.append(dict(xy=near[rng.integers(len(near))] + rng.uniform(-0.05, 0.05, 2),
                                   speed=0.0 if rng.random() < 0.25 else rng.uniform(0.3, 1.4),
                                   heading=rng.uniform(-np.pi, np.pi), phase=rng.uniform(0, 2 * np.pi),
                                   legs=rng.random() < 0.65, leg=rng.uniform(0.05, 0.09),
                                   hip=rng.uniform(0.08, 0.13), stride=rng.uniform(0.12, 0.3),
                                   torso=rng.uniform(0.15, 0.25)))
        noise, drop = rng.uniform(0.005, 0.02), rng.uniform(0, 0.02)
        ranges, label, centre, shift, seen, poses, last = [], [], [], [], [], [], pose[2]
        for _t in range(length):
            poses.append(pose.copy())
            bodies = []
            for j, p in enumerate(people):
                if p["legs"]:
                    swing = p["phase"] if p["speed"] > 0 else 0.0
                    bodies += [(c, r, j) for c, r in sim.leg_circles(p["xy"], p["heading"], swing, p["leg"],
                                                                      p["hip"], p["stride"])]
                else:
                    bodies.append((p["xy"], p["torso"], j))
            angles, dists, hits = sim.lidar_scan(win, pose, bodies=bodies, noise=noise, rng=rng, return_hits=True)
            dists[rng.random(BEAMS) < drop] = 0.0                              # missing returns
            r = regular_scan(angles, dists)
            lab = np.where((hits >= 0) & (r < DETECT_RANGE), 1, 0)
            cen = np.zeros((BEAMS, 2))
            visible = []
            for j, p in enumerate(people):
                rel = to_robot(p["xy"], pose)[0]
                if (hits == j).any() and np.linalg.norm(rel) < DETECT_RANGE:
                    visible.append(rel)
                cen[hits == j] = rel
            ranges.append(r), label.append(lab), centre.append(cen), shift.append(_shift(pose[2], last))
            seen.append(np.asarray(visible).reshape(-1, 2))
            last = pose[2]
            nxt = pose[:2] + v * dt * np.array([np.cos(pose[2]), np.sin(pose[2])])
            if clearance(nxt)[0] > 0.25:
                pose[:2] = nxt
            pose[2] += w * dt
            for p in people:
                step = p["xy"] + p["speed"] * dt * np.array([np.cos(p["heading"]), np.sin(p["heading"])])
                if clearance(step)[0] > 0.2:
                    p["xy"] = step
                else:
                    p["heading"] += np.pi + rng.normal(0, 0.5)
                p["phase"] += 2 * np.pi * p["speed"] * dt / 1.2                # one gait cycle per ~1.2 m
        data.add(ranges, label, centre, shift, seen, poses)
    return data


def recorded(path, length=None, stride=None):
    """Patrol scans of a recorded mission (person = one 0.2 m circle). ``length=None``: one sequence."""
    with np.load(path) as z:
        angles, dists, pose = z["patrol_angles"], z["patrol_dists"], z["patrol_pose"]
        xy, present = z["patrol_human_xy"], z["patrol_human_present"].astype(bool)
    n = len(pose)
    length = length or n
    data = Sequences()
    for start in range(0, n - length + 1, stride or length):
        ranges, label, centre, shift, seen = [], [], [], [], []
        for i in range(start, start + length):
            r = regular_scan(angles[i], dists[i])
            rel = to_robot(xy[i], pose[i])[0]
            gap = np.linalg.norm(DIRECTIONS * r[:, None] - rel, axis=1)
            on = present[i] & (r < DETECT_RANGE)
            lab = np.where(on & (gap < 0.32), 1, np.where(on & (gap < 0.5), -1, 0))
            ranges.append(r), label.append(lab), centre.append(np.repeat(rel[None], BEAMS, 0))
            shift.append(0 if i == start else _shift(pose[i, 2], pose[i - 1, 2]))
            seen.append(rel[None] if (lab == 1).any() and np.linalg.norm(rel) < DETECT_RANGE else np.zeros((0, 2)))
        data.add(ranges, label, centre, shift, seen, pose[start:start + length])
    return data


def targets(ranges, centre):
    """Offset from each beam's point to its person's centre, in the beam's (radial, tangential) frame."""
    delta = centre - DIRECTIONS * ranges[..., None]
    return np.stack([(delta * DIRECTIONS).sum(-1), (delta * TANGENTS).sum(-1)], -1).astype(np.float32)


# --------------------------------------------------------------------------- training
def train(args):
    from simulation import s3dis_robot_mission as sim

    torch.manual_seed(7)
    rng = np.random.default_rng(7)
    t0 = time.time()
    win = sim.load_window(*TRAIN_AREA)
    cache = Path("slam_out/feature_cache") / f"lidar_train_{args.sequences}_{Path(args.train).stem}.npz"
    if cache.is_file():
        with np.load(cache) as c:
            ranges, label, centre, shift = c["ranges"], c["label"], c["centre"], c["shift"]
    else:
        parts = [synthetic(win, args.sequences, 5, seed=11), recorded(args.train, length=5, stride=2)]
        ranges, label, centre, shift = (np.concatenate(a) for a in zip(*(p.arrays() for p in parts)))
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.savez(cache, ranges=ranges, label=label, centre=centre, shift=shift)
    print(f"training data: {len(ranges)} sequences of 5 scans ({time.time() - t0:.0f} s)", flush=True)
    offset = targets(ranges, centre)
    crop, core = 96, 64                         # features on 96 beams, loss on the central 64
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    net = DrSpaam().to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=2e-3, total_steps=args.steps)
    has_person = np.flatnonzero((label[:, -1] == 1).any(-1))
    for step in range(args.steps):
        ids = np.where(rng.random(args.batch) < 0.7, rng.choice(has_person, args.batch),
                       rng.integers(len(ranges), size=args.batch))
        centre_beam = np.array([rng.choice(np.flatnonzero(label[i, -1] == 1)) + rng.integers(-20, 21)
                                if (label[i, -1] == 1).any() else rng.integers(BEAMS) for i in ids])
        beams = (centre_beam[:, None] - crop // 2 + np.arange(crop)) % BEAMS            # [B, crop]
        cut = np.stack([cutouts(ranges[i], beams[k]) for k, i in enumerate(ids)])       # [B, T, crop, 2, P]
        lab = np.take_along_axis(label[ids], beams[:, None, :], 2)
        off = np.take_along_axis(offset[ids], beams[:, None, :, None], 2)
        logits, pred = net(torch.from_numpy(cut).to(device), torch.from_numpy(shift[ids].astype(np.int64)).to(device))
        sl = slice((crop - core) // 2, (crop + core) // 2)
        lab_t = torch.from_numpy(lab[:, :, sl].astype(np.float32)).to(device)
        valid = lab_t >= 0
        cls = nn.functional.binary_cross_entropy_with_logits(logits[:, :, sl][valid], lab_t[valid])
        pos = lab_t > 0.5
        reg = (nn.functional.smooth_l1_loss(pred[:, :, sl][pos], torch.from_numpy(off[:, :, sl]).to(device)[pos],
                                            beta=0.05) if pos.any() else torch.zeros((), device=device))
        opt.zero_grad()
        (cls + 2 * reg).backward()
        nn.utils.clip_grad_norm_(net.parameters(), 5.0)
        opt.step()
        sched.step()
        if step % 200 == 0 or step == args.steps - 1:
            print(f"  step {step:5d}/{args.steps}  cls {cls.item():.4f}  reg {reg.item():.4f}  "
                  f"({time.time() - t0:.0f} s)", flush=True)
    state = dict(kind=FORMAT, width=[32, 64, 96], weights=net.cpu().state_dict(), threshold=0.5, map_threshold=0.5,
                 train_area=list(TRAIN_AREA), train_mission=str(args.train), validation=str(args.validation))
    args.checkpoint.parent.mkdir(parents=True, exist_ok=True)
    torch.save(state, args.checkpoint)
    # Thresholds on held-out data only: the validation mission + fresh synthetic sequences (new seed).
    model = LidarPersonDetector(args.checkpoint)
    val = [run_sequences(model, recorded(args.validation), win_prior(args.validation)),
           run_sequences(model, synthetic(win, 150, 12, seed=99), plan_prior(win))]
    for key, mapped in (("threshold", False), ("map_threshold", True)):
        grid = np.round(np.arange(0.2, 0.96, 0.025), 3)
        f1 = [np.mean([metrics(v, th, mapped)["f1"] for v in val]) for th in grid]
        state[key] = float(grid[int(np.argmax(f1))])
    torch.save(state, args.checkpoint)
    print(f"saved {args.checkpoint}: threshold {state['threshold']}, with map {state['map_threshold']} "
          f"({time.time() - t0:.0f} s)", flush=True)


# --------------------------------------------------------------------------- evaluation
def plan_prior(win):
    from slam.robot_rx_interactive import PlanMap

    return PlanMap(win)


def win_prior(path):
    from simulation.s3dis_robot_mission import Window

    with np.load(path) as z:
        return plan_prior(Window(z["occ"], z["wall"], z["floor"], float(z["res"]), z["origin"]))


def run_sequences(model, data, prior):
    """Run the detector through every sequence in order (memory carried, rotated with the heading).
    Per scan: voted centres (robot frame), scores, whether each is in known free space, true people."""
    frames = []
    for ranges, poses, people in zip(data.ranges, data.poses, data.people):
        model.reset()
        for r, pose, gt in zip(ranges, poses, people):
            xy, scores = model.candidates(np.arange(BEAMS), r * 1000, pose[2])
            free = np.ones(len(xy), bool)
            if prior is not None and len(xy):
                world = to_world(xy, pose[:2], pose[2])
                free = prior.known_free(world) & (prior.clearance(world) > MAP_CLEARANCE)
            frames.append((xy, scores, free, gt))
    return frames


def geometric_frames(data, prior):
    """The previous hand-made rule (slam/robot_rx_slam.person_clusters): scan points in known free
    space of the prior map, >= 0.25 m from obstacles, grouped into blobs smaller than 0.9 m."""
    from slam.robot_rx_slam import person_clusters

    frames = []
    for ranges, poses, people in zip(data.ranges, data.poses, data.people):
        for r, pose, gt in zip(ranges, poses, people):
            points = to_world(DIRECTIONS * r[:, None], pose[:2], pose[2])
            found = person_clusters(points, r, prior, pose[:2])
            xy = to_robot(np.asarray(found).reshape(-1, 2), pose) if found else np.zeros((0, 2))
            frames.append((xy, np.ones(len(xy)), np.ones(len(xy), bool), gt))
    return frames


def _match(frames, threshold, mapped):
    """Greedy matching (best score first) within MATCH_M; returns per-detection (score, tp) and misses."""
    rows, missed, errors = [], 0, []
    for xy, scores, free, gt in frames:
        keep = scores >= threshold
        if mapped:
            keep &= free
        used = np.zeros(len(gt), bool)
        for k in np.flatnonzero(keep)[np.argsort(-scores[keep])]:
            dist = np.linalg.norm(gt - xy[k], axis=1) if len(gt) else np.zeros(0)
            dist[used] = np.inf
            hit = len(dist) > 0 and dist.min() <= MATCH_M
            if hit:
                used[np.argmin(dist)] = True
                errors.append(float(dist.min()))
            rows.append((float(scores[k]), bool(hit)))
        missed += int((~used).sum())
    return rows, missed, errors


def metrics(frames, threshold, mapped=False):
    rows, fn, errors = _match(frames, threshold, mapped)
    tp = int(sum(hit for _, hit in rows))
    fp = len(rows) - tp
    return dict(threshold=float(threshold), people=tp + fn, tp=tp, fp=fp, fn=fn,
                precision=round(tp / max(1, tp + fp), 4), recall=round(tp / max(1, tp + fn), 4),
                f1=round(2 * tp / max(1, 2 * tp + fp + fn), 4),
                median_error_m=round(float(np.median(errors)), 3) if errors else None)


def average_precision(frames, mapped=False):
    """Area under the precision-recall curve over all thresholds (as in the DROW/DR-SPAAM papers)."""
    rows, fn, _ = _match(frames, 0.05, mapped)
    if not rows:
        return 0.0
    rows.sort(key=lambda row: -row[0])
    hits = np.array([hit for _, hit in rows], float)
    tp = np.cumsum(hits)
    total = hits.sum() + fn
    precision = tp / np.arange(1, len(hits) + 1)
    recall = tp / max(total, 1)
    precision = np.maximum.accumulate(precision[::-1])[::-1]                 # interpolated precision
    return round(float(np.sum(np.diff(np.r_[0, recall]) * precision)), 4)


def evaluate(args):
    from simulation import s3dis_robot_mission as sim

    model = LidarPersonDetector(args.checkpoint)
    test_win = sim.load_window(*TEST_AREA)
    sets = {"north_window_mission": ("recorded patrol, Area_1 north window (person = 0.2 m circle)",
                                     recorded(args.test), win_prior(args.test)),
            "area5_unseen_building": ("synthetic, Area_5 (never used in training), legs or torso, 0-2 people",
                                      synthetic(test_win, 250, 12, seed=2024), plan_prior(test_win))}
    report = dict(checkpoint=str(args.checkpoint), match_radius_m=MATCH_M, detect_range_m=DETECT_RANGE,
                  map_clearance_m=MAP_CLEARANCE, threshold=model.threshold, map_threshold=model.map_threshold,
                  results={})
    for name, (note, data, prior) in sets.items():
        frames = run_sequences(model, data, prior)
        base = geometric_frames(data, prior)
        report["results"][name] = dict(
            data=note, scans=len(frames),
            dr_spaam_scan_only=dict(metrics(frames, model.threshold), ap=average_precision(frames)),
            dr_spaam_with_map=dict(metrics(frames, model.map_threshold, True), ap=average_precision(frames, True)),
            previous_geometric_rule=metrics(base, 0.5))
        print(name, json.dumps(report["results"][name], indent=1), flush=True)
    out = args.checkpoint.with_suffix(".evaluation.json")
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"saved {out}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("mode", choices=("train", "evaluate"))
    parser.add_argument("--train", type=Path, default=DATA / "area1_mission.npz")
    parser.add_argument("--validation", type=Path, default=DATA / "area1_mission_s2.npz")
    parser.add_argument("--test", type=Path, default=DATA / "area1_north_s3.npz")
    parser.add_argument("--checkpoint", type=Path, default=CHECKPOINT)
    parser.add_argument("--sequences", type=int, default=6000)
    parser.add_argument("--steps", type=int, default=3000)
    parser.add_argument("--batch", type=int, default=32)
    args = parser.parse_args()
    torch.set_num_threads(8)
    if args.mode == "train":
        if len({p.resolve() for p in (args.train, args.validation, args.test)}) != 3:
            parser.error("Training, threshold selection and test need three different missions")
        train(args)
    else:
        evaluate(args)


if __name__ == "__main__":
    main()
