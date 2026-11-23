"""Multi-link, robot-aware human detector (Deep Sets over ESP32 receivers), with optional
room-adversarial training and DATTA-style test-time adaptation.

    python -m models.domain_presence                 # CSI only
    python -m models.domain_presence --robot-pose    # CSI + the robot's SLAM pose (recommended)

Why every receiver: from one Tx-Rx link a small metal robot close to the link and a person
farther away disturb the CSI alike. With several receivers and the robot's pose, the model
can check whether the disturbance pattern across links is the one the robot alone would
cause (the links near the robot) or whether links far from the robot are disturbed too
(a person). On held-out source rooms this cut robot false alarms at 95 % human recall from
41 % (receiver 0 only) to about 3 %.

Model (permutation-invariant over receivers, works with 1..K links):

    per link k:   e_k = phi( CSI features of link k [81]  (+ robot pose w.r.t. link k [10]) )
    pooled:       [mean_k e_k , max_k e_k]  ->  latent h (BatchNorm)  ->  empty / human / robot

Training data (all labelled, all *source* domains):
  * Sionna Room A (1 receiver) and the procedural source rooms in datasets/robot_test/random_rooms
    (4 receivers; empty, human, robot-only and human + robot periods; one domain per room),
  * measured 3DO ESP32 recordings, day 1 (train split) and day 2 (1 receiver, no robot).
    Day 3 and Rooms B, C and the held-out random layouts are never loaded here.
Random receivers are dropped during training (each kept with probability 0.7, at least one),
so the same checkpoint serves any number of ESP32s.

Layout seeds 6, 12, 18, 24 and the 3DO day-1 validation split are held out for early
stopping and threshold selection. Each checkpoint is an ensemble of 5 networks (seeds
17-21) whose probabilities are averaged. Two checkpoints share data, sampling and seeds so
the adversarial term can be measured on its own:

  slam_out/domain_presence[_pose]_erm.pt   ordinary supervised training
  slam_out/domain_presence[_pose].pt       + conditional room-adversarial head (gradient reversal)

Optional test-time adaptation, ``DomainPresence(..., adapt=True)``, after DATTA (WACV 2026):
the BatchNorm affine parameters of the latent layer are nudged so recent unlabelled windows
match the latent moments saved from training (``tta_mode="class"``: per confidently predicted
class; ``"marginal"``: whole distribution), with 1 % stochastic restore to the source weights.
Each window is scored before any update that uses it. It is off by default: on measured 3DO
day 3 it lowered F1.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import deque
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from models.csi_datasets import find_sequences, official_split
from models.train_physics_3do import read_sequence
from models.transfer_room_detector import HISTORY, batched_features, empty_reference, group_metrics

ROOT_3DO = Path("D:/Capstone Project Datasets/wifi_human_detection_datasets/3DO/3DO/3DO")
ROOT_SIM = Path("datasets/robot_test")
CACHE = Path("slam_out/feature_cache")
FORMAT = "multilink_presence_v4"
CLASSES = ("empty", "human", "robot")
TRAIN_HOP = 50                       # 0.5 s between training windows
MAX_LINKS = 4
CSI_DIM = 81


# --------------------------------------------------------------------------- features
def extract(histories, background):
    """Room-relative CSI features of one link with order-independent motion measures across subcarriers."""
    basic = batched_features(histories, background, batch=24)
    motion = []
    for w in np.array_split(histories, max(1, (len(histories) + 23) // 24)):
        residual = w / background - 1
        # Short-time averaging reduces packet noise before measuring coherent motion.
        steps = residual.reshape(len(w), 40, 10, 52).mean(2)
        common = steps.mean(2, keepdims=True)
        selective = steps - common
        summaries = []
        for signal in (steps, selective):
            for feature in (np.abs(signal.mean(1)), signal.std(1), np.abs(np.diff(signal, axis=1)).mean(1)):
                summaries.append(np.log(np.maximum(np.quantile(feature, [0.1, 0.5, 0.9], axis=1).T, 1e-6)))
        motion.append(np.hstack(summaries))
    return np.hstack([basic, np.vstack(motion)]).astype(np.float32)


def calibration(packets):
    """Empty-room reference of one link: mean amplitude plus the median feature vector of empty windows."""
    packets = np.asarray(packets)
    background = empty_reference(packets)
    full = packets[:len(packets) // HISTORY * HISTORY].reshape(-1, HISTORY, 52)
    return background, np.median(extract(full, background), axis=0)


def windows(packets, ends, reference):
    """Calibrated features of one link for the 4 s windows ending at ``ends``."""
    background, offset = reference
    parts = []
    for chunk in np.array_split(ends, max(1, (len(ends) + 31) // 32)):
        w = packets[chunk[:, None] + np.arange(-HISTORY, 0)]
        parts.append(extract(w, background) - offset)
    return np.vstack(parts) if parts else np.empty((0, CSI_DIM), np.float32)


def _cached(key, compute):
    CACHE.mkdir(parents=True, exist_ok=True)
    path = CACHE / (hashlib.sha1(key.encode()).hexdigest()[:16] + ".npz")
    if path.is_file():
        with np.load(path) as z:
            return z["x"], z["y"]
    x, y = compute()
    np.savez(path, x=x, y=y)
    return x, y


# --------------------------------------------------------------------------- robot pose
POSE_DIM = 10
WAVELENGTH_M = 3e8 / 2.4e9
NO_ROBOT = np.array([0, 1, 1, 1, 1, 0, 1, 1, 1, 0], np.float32)


def robot_pose_features(robot_xy, robot_present, geometry):
    """Where the robot (pose from LiDAR SLAM) was relative to one Tx-Rx link during each window.

    robot_xy [N, T, 2] and robot_present [N, T] cover the same 4 s as the CSI history;
    geometry rows are Tx xy, Rx xy (this link's receiver), room size. Features: fraction of
    the window with the robot present, mean / min distance across the link, mean / min
    Fresnel-zone index, mean speed, min distance to Tx or Rx, and across-distance, Fresnel
    index and presence over the last second.
    """
    xy = np.asarray(robot_xy, float)
    present = np.asarray(robot_present, bool)
    tx, rx = np.asarray(geometry, float)[0, :2], np.asarray(geometry, float)[1, :2]
    length = np.linalg.norm(rx - tx)
    unit = (rx - tx) / length
    across = np.minimum(np.abs((xy - tx) @ np.array([-unit[1], unit[0]])), 3.0) / 3.0
    excess = np.linalg.norm(xy - tx, axis=2) + np.linalg.norm(xy - rx, axis=2) - length
    fresnel = np.minimum(np.sqrt(np.maximum(excess, 0) / WAVELENGTH_M) / 6.0, 1.0)
    anchor = np.minimum(np.minimum(np.linalg.norm(xy - tx, axis=2), np.linalg.norm(xy - rx, axis=2)), 3.0) / 3.0
    speed = np.zeros(present.shape)
    speed[:, 1:] = np.minimum(np.linalg.norm(np.diff(xy, axis=1), axis=2) * 100.0, 1.5)
    out = np.tile(NO_ROBOT, (len(xy), 1))
    tail = present.shape[1] // 4
    for i in range(len(xy)):
        m = present[i]
        if not m.any():
            continue
        last = m.copy()
        last[:-tail] = False
        moving = m & np.r_[False, m[:-1]]
        out[i] = [m.mean(), across[i, m].mean(), across[i, m].min(), fresnel[i, m].mean(), fresnel[i, m].min(),
                  speed[i, moving].mean() if moving.any() else 0.0, anchor[i, m].min(),
                  across[i, last].min() if last.any() else 1.0,
                  fresnel[i, last].min() if last.any() else 1.0, last[-tail:].mean()]
    return out.astype(np.float32)


# --------------------------------------------------------------------------- data
def room_key(geometry):
    return tuple(np.round(np.asarray(geometry, float).ravel(), 3))


def layout_id(path):
    with np.load(path, allow_pickle=False) as z:
        return int(z["layout_seed"]) if "layout_seed" in z.files else -1


def _links_of(z):
    if "csi_links" in z.files:
        return np.abs(z["csi_links"]).astype(np.float32), np.asarray(z["rx_list"][:, :2], float)
    return np.abs(z["csi_stream"][:, 0]).astype(np.float32)[:, None], np.asarray(z["rx"][None, :2], float)


def sim_rows(path, robot_pose=False):
    """Features [N, K, 81 (+10)] and labels (0 empty, 1 human incl. human + robot, 2 robot only)."""
    path = Path(path)
    with np.load(path, allow_pickle=False) as z:
        links, receivers = _links_of(z)
        human, robot = z["present_t"].astype(bool), z["robot_present_t"].astype(bool)
        robot_xy, cal = z["robot_xy_t"].astype(float), int(z["calibration_packets"])
        tx, room = z["tx"][:2].astype(float), z["room"][:2].astype(float)
    state = human.astype(int) + 2 * robot.astype(int)
    ends = np.arange(cal + HISTORY, len(state) + 1, TRAIN_HOP)
    changes = np.r_[0, np.cumsum(state[1:] != state[:-1])]
    ends = ends[changes[ends - 1] == changes[ends - HISTORY]]
    y = np.where(human[ends - 1], 1, np.where(robot[ends - 1], 2, 0))
    span = ends[:, None] + np.arange(-HISTORY, 0)
    per_link = []
    for k in range(links.shape[1]):
        x, _ = _cached(f"sim|{path.resolve()}|{path.stat().st_mtime_ns}|{TRAIN_HOP}|link{k}",
                       lambda k=k: (windows(links[:, k], ends, calibration(links[:cal, k])), y))
        if robot_pose:
            x = np.hstack([x, robot_pose_features(robot_xy[span], robot[span], np.stack([tx, receivers[k], room]))])
        per_link.append(x)
    return np.stack(per_link, 1).astype(np.float32), y.astype(int), np.stack([tx, receivers[0], room])


def threedo_rows(sequences, calibration_seq, label, robot_pose=False):
    """3DO windows [N, 1, 81 (+10)]; the first 8 s of the given b-sequence are the empty reference."""
    packets, present, _ = read_sequence(calibration_seq)
    if len(packets) < 2 * HISTORY or present[:2 * HISTORY].any():
        raise ValueError(f"3DO {calibration_seq.name} requires 800 initial empty packets")
    ref = calibration(packets[:2 * HISTORY])
    rows = []
    for seq in sequences:
        def compute(seq=seq):
            packets, present, _ = read_sequence(seq)
            first = 2 * HISTORY if seq.path == calibration_seq.path else 0
            ends = np.arange(first + HISTORY, len(packets) + 1, HISTORY // 2)
            same = np.all(present[ends[:, None] + np.arange(-HISTORY, 0)] == present[ends - 1, None], axis=1)
            ends = ends[same]
            if not len(ends):
                return np.empty((0, CSI_DIM), np.float32), np.empty(0, int)
            return windows(packets, ends, ref), present[ends - 1].astype(int)
        x, y = _cached(f"3do|{seq.path}|cal={calibration_seq.path}", compute)
        if len(y):
            if robot_pose:      # 3DO has no robot: the SLAM pose stream reports none
                x = np.hstack([x, np.tile(NO_ROBOT, (len(x), 1))])
            rows.append((x[:, None], y, label, seq.path))
    return rows


def load_sources(root_3do, sim_paths, validation_layouts, robot_pose=False):
    train, valid, domains, geometries = [], [], {}, []
    for path in sim_paths:
        x, y, geometry = sim_rows(path, robot_pose)
        key = room_key(geometry)
        if key not in domains:
            domains[key] = len(domains)
            geometries.append(geometry)
        held = layout_id(path) in validation_layouts
        (valid if held else train).append((x, y, f"sim:{domains[key]}", str(path)))
    sim_domains = len(domains)
    split = official_split(find_sequences(str(root_3do)))
    b1 = next(s for s in split["train"] if s.kind == "b")
    train += threedo_rows(split["train"], b1, "3do_d1", robot_pose)
    valid += threedo_rows(split["val"], b1, "3do_d1", robot_pose)
    day2 = split["test_d2"]
    b_day2 = next((s for s in day2 if s.kind == "b" and s.idx == 1), None)
    if b_day2 is not None:
        try:
            train += threedo_rows(day2, b_day2, "3do_d2", robot_pose)
        except ValueError as error:
            print(f"Skipping 3DO day 2: {error}")
    names = sorted({r[2] for r in train + valid})
    index = {name: i for i, name in enumerate(names)}
    train = [(x, y, index[d], p) for x, y, d, p in train]
    valid = [(x, y, index[d], p, d) for x, y, d, p in valid]
    held_rooms = sorted({p for *_, p, d in valid if d.startswith("sim")})
    return train, valid, len(names), np.stack(geometries), sim_domains, held_rooms


def source_balanced_threshold(labels, scores, sources):
    """Threshold minimising the mean, over validation sources, of each source's class-balanced error.

    Without this the many 3DO windows would decide the cutoff and the held-out simulated
    rooms (the only source with robot-only windows) would barely count.
    """
    candidates = np.r_[0.0, np.unique(scores), 1.0]
    cut = (candidates[1:] + candidates[:-1]) / 2
    cut = cut[(cut >= 0.02) & (cut <= 0.98)]
    detected = scores[None, :] >= cut[:, None]
    losses = []
    for source in np.unique(sources):
        m = sources == source
        terms = [(~detected[:, m & (labels == 1)]).mean(1) if c == 1 else detected[:, m & (labels == c)].mean(1)
                 for c in range(len(CLASSES)) if (m & (labels == c)).any()]
        losses.append(np.mean(terms, axis=0))
    loss = np.mean(losses, axis=0)
    best = loss.min()
    flat = np.flatnonzero(loss <= best + 0.002)
    return float(np.median(cut[flat])), float(best)


# --------------------------------------------------------------------------- network
class GradientReverse(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, strength):
        ctx.strength = strength
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad):
        return -ctx.strength * grad, None


class Detector(nn.Module):
    """Deep Sets over receivers -> latent (BatchNorm) -> 3 classes; domain head for adversarial training."""

    def __init__(self, inputs, domains, hidden=64, latent=32):
        super().__init__()
        self.phi = nn.Sequential(nn.Linear(inputs, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU())
        self.latent = nn.Sequential(nn.Linear(2 * hidden, latent), nn.BatchNorm1d(latent), nn.ReLU(), nn.Dropout(0.1))
        self.task = nn.Linear(latent, len(CLASSES))
        self.domain = nn.Sequential(nn.Linear(latent, 32), nn.ReLU(), nn.Linear(32, len(CLASSES) * domains))
        self.domains = domains

    def encoder(self, x, mask):
        """x [N, K, F], mask [N, K] (True = receiver present) -> latent [N, latent]."""
        e = self.phi(x)
        m = mask[..., None].float()
        mean = (e * m).sum(1) / m.sum(1).clamp_min(1.0)
        top = e.masked_fill(~mask[..., None], -1e4).max(1).values
        return self.latent(torch.cat([mean, top], 1))

    def norm_parameters(self):
        return [p for m in self.latent if isinstance(m, nn.BatchNorm1d) for p in (m.weight, m.bias)]


def pack(rows):
    """Pad every recording to MAX_LINKS receivers; returns x [N, K, F], mask, labels, domains."""
    xs, ms = [], []
    for r in rows:
        x = r[0]
        padded = np.zeros((len(x), MAX_LINKS, x.shape[2]), np.float32)
        padded[:, :x.shape[1]] = x[:, :MAX_LINKS]
        mask = np.zeros((len(x), MAX_LINKS), bool)
        mask[:, :min(x.shape[1], MAX_LINKS)] = True
        xs.append(padded)
        ms.append(mask)
    y = torch.from_numpy(np.concatenate([r[1] for r in rows])).long()
    d = torch.from_numpy(np.concatenate([np.full(len(r[1]), r[2]) for r in rows])).long()
    return torch.from_numpy(np.concatenate(xs)), torch.from_numpy(np.concatenate(ms)), y, d


def binary_scores(net, x, mask):
    net.eval()
    with torch.no_grad():
        return net.task(net.encoder(x, mask)).softmax(-1)[:, 1].numpy()


def drop_links(mask, generator, keep=0.7):
    """Randomly hide receivers (at least one stays) so the model works with any number of ESP32s."""
    drop = (torch.rand(mask.shape, generator=generator) > keep) & mask
    none_left = (mask & ~drop).sum(1) == 0
    drop[none_left] = False
    return mask & ~drop


def fit_member(x, m, y, d, xv, mv, yv, sources, domains, epochs, adversarial, seed, weight):
    """Train one network; keep the epoch with the lowest source-balanced validation error."""
    torch.manual_seed(seed)
    generator = torch.Generator().manual_seed(seed)
    net = Detector(x.shape[2], domains)
    optimizer = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=0.02)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs)
    # Balance every (domain, class) cell so neither 3DO nor a large room dominates.
    groups = d * len(CLASSES) + y
    weights = 1 / groups.bincount(minlength=domains * len(CLASSES))[groups].float()
    best = (np.inf, None, 0)
    for epoch in range(epochs):
        net.train()
        strength = weight * (2 / (1 + np.exp(-10 * (epoch + 1) / epochs)) - 1) if adversarial else 0.0
        for ids in torch.multinomial(weights, len(x), replacement=True).split(128):
            mask = drop_links(m[ids], generator)
            h = net.encoder(x[ids] + torch.randn_like(x[ids]) * 0.08, mask)
            loss = F.cross_entropy(net.task(h), y[ids], label_smoothing=0.05)
            if adversarial:
                scores = net.domain(GradientReverse.apply(h, strength)).reshape(len(ids), len(CLASSES), domains)
                # Conditional per class: the domain head never rewards merging humans with robots.
                loss = loss + F.cross_entropy(scores[torch.arange(len(ids)), y[ids]], d[ids])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        schedule.step()
        if epoch >= epochs // 3 and (epoch + 1) % 3 == 0 or epoch == epochs - 1:
            _, error = source_balanced_threshold(yv.numpy(), binary_scores(net, xv, mv), sources)
            if error < best[0] - 1e-4:
                best = (error, {k: v.clone() for k, v in net.state_dict().items()}, epoch + 1)
    net.load_state_dict(best[1])
    net.eval()
    # Source moments of the latent features, overall and per class, for test-time alignment.
    with torch.no_grad():
        h = net.encoder(x, m)
    stats = dict(hidden_mean=h.mean(0), hidden_var=h.var(0, unbiased=False).clamp_min(1e-4),
                 class_mean=torch.stack([h[y == c].mean(0) for c in range(len(CLASSES))]),
                 class_var=torch.stack([h[y == c].var(0, unbiased=False) for c in range(len(CLASSES))]).clamp_min(1e-4))
    return net, stats, best[2]


def standardize(x, mask, mean, scale):
    return ((x - mean) / scale).clamp(-8, 8) * mask[..., None]


def fit(train, valid, domains, epochs, adversarial, seed, weight=0.3, members=5):
    """Ensemble of ``members`` networks (seeds seed, seed+1, ...); their probabilities are averaged."""
    np.random.seed(seed)
    x, m, y, d = pack(train)
    xv, mv, yv, _ = pack([r[:4] for r in valid])
    sources = np.concatenate([np.full(len(r[1]), 0 if r[4].startswith("sim") else 1) for r in valid])
    mean, scale = x[m].mean(0), x[m].std(0).clamp_min(1e-3)
    x, xv = standardize(x, m, mean, scale), standardize(xv, mv, mean, scale)
    nets, stats, epochs_used = [], [], []
    for k in range(members):
        net, stat, best_epoch = fit_member(x, m, y, d, xv, mv, yv, sources, domains, epochs, adversarial,
                                           seed + k, weight)
        nets.append(net)
        stats.append(stat)
        epochs_used.append(best_epoch)
    probs = np.mean([binary_scores(net, xv, mv) for net in nets], axis=0)
    threshold, error = source_balanced_threshold(yv.numpy(), probs, sources)
    report, offset = {}, 0
    for r in valid:
        n = len(r[1])
        key = "held_out_source_rooms" if r[4].startswith("sim") else r[4] + "_validation"
        report.setdefault(key, []).append((r[1], probs[offset:offset + n] >= threshold))
        offset += n
    report = {k: group_metrics(np.concatenate([a for a, _ in v]), np.concatenate([b for _, b in v]))
              for k, v in report.items()}
    config = dict(kind=FORMAT, networks=[net.state_dict() for net in nets], member_stats=stats,
                  threshold=threshold, adversarial=adversarial, epochs=epochs, best_epochs=epochs_used,
                  seed=seed, mean=mean, scale=scale, domains=domains, inputs=x.shape[2],
                  train_files=[r[3] for r in train], validation_files=[r[3] for r in valid])
    return config, dict(threshold=threshold, balanced_error=error, best_epochs=epochs_used, members=members,
                        validation=report)


# --------------------------------------------------------------------------- deployment
class _Member:
    """One ensemble network with its own source moments and test-time adaptation state."""

    def __init__(self, inputs, domains, state, stats):
        self.net = Detector(inputs, domains).eval()
        self.net.load_state_dict(state)
        self.source = dict(mean=stats["hidden_mean"], var=stats["hidden_var"], class_mean=stats["class_mean"],
                           class_var=stats["class_var"])
        self.anchor = [p.detach().clone() for p in self.net.norm_parameters()]

    def reset(self, lr):
        with torch.no_grad():
            for p, a in zip(self.net.norm_parameters(), self.anchor):
                p.copy_(a)
        self.optimizer = torch.optim.SGD(self.net.norm_parameters(), lr=lr, momentum=0.5)

    def prob(self, x, mask):
        with torch.no_grad():
            return self.net.task(self.net.encoder(x, mask)).softmax(-1)[:, 1]


class DomainPresence:
    """Causal multi-link detector (ensemble). Each call scores first, then (optionally) adapts.

    empty_packets: empty-room CSI [T, 52] (one receiver) or [T, K, 52] (K receivers).
    geometry:      rows Tx xy, Rx 0 xy, room size (needed by robot-pose checkpoints).
    receivers:     [K, 2] receiver positions (default: Rx 0 from ``geometry``).
    """

    def __init__(self, checkpoint, empty_packets, adapt=False, tta_mode="class", lr=5e-3,
                 buffer=48, update_every=4, restore=0.01, confidence=0.8, geometry=None, receivers=None):
        c = torch.load(checkpoint, weights_only=True, map_location="cpu")
        if c.get("kind") != FORMAT:
            raise ValueError(f"{checkpoint} is not a {FORMAT} checkpoint; retrain with models.domain_presence")
        self.members = [_Member(int(c["inputs"]), int(c["domains"]), state, stats)
                        for state, stats in zip(c["networks"], c["member_stats"])]
        self.mean, self.scale = c["mean"], c["scale"]
        empty = np.asarray(empty_packets, np.float32)
        empty = empty[:, None] if empty.ndim == 2 else empty
        self.links = min(empty.shape[1], MAX_LINKS)
        self.references = [calibration(empty[:, k]) for k in range(self.links)]
        self.reference = self.references[0]
        self.train_geometries = c["simulated_source_geometries"].numpy()
        self.threshold = float(c["threshold"])
        self.pose = bool(c.get("robot_pose", False))
        if self.pose and geometry is None:
            raise ValueError("A robot-pose detector needs the Tx/Rx geometry")
        self.geometry = None if geometry is None else np.asarray(geometry, float)[:3, :2]
        if receivers is None and self.geometry is not None:
            receivers = self.geometry[1:2]
        self.receivers = None if receivers is None else np.asarray(receivers, float)[:self.links, :2]
        self.adapt, self.tta_mode = adapt, tta_mode
        self.lr, self.buffer_size, self.update_every = lr, buffer, update_every
        self.restore, self.confidence = restore, confidence
        self.generator = torch.Generator().manual_seed(0)
        self.reset()

    def reset(self):
        for member in self.members:
            member.reset(self.lr)
        self.recent = deque(maxlen=self.buffer_size)
        self.steps = 0
        self.updates = 0

    def link_features(self, history, robot=None):
        """history [T, 52] or [T, K, 52] -> per-link features [K, F]."""
        history = np.asarray(history)
        history = history[:, None] if history.ndim == 2 else history
        rows = []
        for k in range(self.links):
            background, offset = self.references[k]
            values = extract(history[None, :, k], background)[0] - offset
            if self.pose:
                if robot is None:
                    pose = NO_ROBOT
                else:
                    geometry = np.stack([self.geometry[0], self.receivers[k], self.geometry[2]])
                    pose = robot_pose_features(np.asarray(robot[0])[None], np.asarray(robot[1])[None], geometry)[0]
                values = np.r_[values, pose]
            rows.append(values)
        return np.stack(rows)

    def predict_history(self, history, robot=None):
        """``robot`` = (xy [T, 2], present [T]) from SLAM over the same window, or None (no robot pose)."""
        return self.predict_features(self.link_features(history, robot))

    def predict_features(self, values):
        """values [F] (one receiver) or [K, F]."""
        values = np.asarray(values, np.float32)
        values = values[None] if values.ndim == 1 else values
        x = torch.zeros(1, MAX_LINKS, values.shape[1])
        x[0, :len(values)] = torch.from_numpy(values)
        mask = torch.zeros(1, MAX_LINKS, dtype=torch.bool)
        mask[0, :len(values)] = True
        x = standardize(x, mask, self.mean, self.scale)
        p = float(torch.stack([member.prob(x, mask)[0] for member in self.members]).mean())
        if self.adapt:
            self.recent.append((x[0], mask[0]))
            self.steps += 1
            if len(self.recent) >= self.buffer_size // 2 and self.steps % self.update_every == 0:
                bx = torch.stack([a for a, _ in self.recent])
                bm = torch.stack([b for _, b in self.recent])
                if any([self._adapt(member, bx, bm) for member in self.members]):
                    self.updates += 1
        return p

    def _alignment_loss(self, source, h, probs):
        if self.tta_mode == "marginal":
            mean, var = h.mean(0), h.var(0, unbiased=False) + 1e-4
            return (((mean - source["mean"]) ** 2) / source["var"]).mean() + ((var.log() - source["var"].log()) ** 2).mean()
        loss, used = h.new_zeros(()), 0
        confident, label = probs.max(1)
        for c in range(len(CLASSES)):
            mask = (label == c) & (confident >= self.confidence)
            if mask.sum() < 4:
                continue
            hc = h[mask]
            loss = loss + (((hc.mean(0) - source["class_mean"][c]) ** 2) / source["class_var"][c]).mean()
            loss = loss + 0.5 * ((hc.var(0, unbiased=False) + 1e-4).log() - source["class_var"][c].log()).pow(2).mean()
            used += 1
        return loss / used if used else None

    def _adapt(self, member, batch, mask):
        net = member.net
        net.eval()                            # running statistics stay at their source values
        h = net.encoder(batch, mask)
        with torch.no_grad():
            probs = net.task(h).softmax(-1)
        loss = self._alignment_loss(member.source, h, probs)
        if loss is None:
            return False
        member.optimizer.zero_grad()
        loss.backward()
        member.optimizer.step()
        with torch.no_grad():                 # stochastic restore towards source weights
            for p, a in zip(net.norm_parameters(), member.anchor):
                keep = torch.rand(p.shape, generator=self.generator) < self.restore
                p.copy_(torch.where(keep, a, p))
        return True


# --------------------------------------------------------------------------- main
def default_sim_paths():
    room_a = [ROOT_SIM / "transfer_development" / f"seed_{s}.npz" for s in (101, 103, 107, 109, 113)]
    return room_a + sorted((ROOT_SIM / "random_rooms").glob("layout_*.npz"))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-3do", type=Path, default=ROOT_3DO)
    parser.add_argument("--recordings", nargs="+", type=Path, help="source Sionna recordings (default: Room A + random_rooms)")
    parser.add_argument("--validation-layouts", nargs="*", type=int, default=[6, 12, 18, 24])
    parser.add_argument("--out-dir", type=Path, default=Path("slam_out"))
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--adversarial-weight", type=float, default=0.3)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--members", type=int, default=5, help="ensemble size (networks with different seeds)")
    parser.add_argument("--robot-pose", action="store_true",
                        help="also feed the robot's SLAM pose relative to every link (saves *_pose checkpoints)")
    args = parser.parse_args()
    if args.epochs < 3:
        parser.error("--epochs must be at least 3")
    paths = args.recordings or default_sim_paths()
    forbidden = [p for p in paths if any(t in Path(p).as_posix() for t in ("new_room", "room_c", "heldout_rooms",
                                                                          "robot_surveys"))]
    if forbidden:
        parser.error(f"Unseen-room test recordings must not be used for training: {forbidden}")
    torch.set_num_threads(4)
    print(f"Extracting features from {len(paths)} Sionna recordings (every receiver) and measured 3DO days 1-2",
          flush=True)
    train, valid, domains, geometries, sim_domains, held = load_sources(args.data_3do, paths, set(args.validation_layouts),
                                                                        args.robot_pose)
    print(f"{sum(len(r[1]) for r in train)} training windows, {sum(len(r[1]) for r in valid)} validation windows, "
          f"{sim_domains} simulated rooms, {domains} domains", flush=True)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    report = dict(format=FORMAT, domains=domains, simulated_rooms=sim_domains, validation_rooms=held,
                  train_windows=sum(len(r[1]) for r in train), validation_windows=sum(len(r[1]) for r in valid))
    suffix = "_pose" if args.robot_pose else ""
    report["robot_pose"] = args.robot_pose
    for name, adversarial in ((f"domain_presence{suffix}_erm", False), (f"domain_presence{suffix}", True)):
        config, metrics = fit(train, valid, domains, args.epochs, adversarial, args.seed, args.adversarial_weight,
                              args.members)
        config["simulated_source_geometries"] = torch.from_numpy(geometries)
        config["robot_pose"] = args.robot_pose
        torch.save(config, args.out_dir / f"{name}.pt")
        report[name] = metrics
        summary = {k: f"F1 {v['f1']:.3f} robot FA {v['robot_false_alarm']}" for k, v in metrics["validation"].items()}
        print(f"{name}: threshold {config['threshold']:.3f}, best epochs {metrics['best_epochs']}, {summary}", flush=True)
    report_path = args.out_dir / f"domain_presence{suffix}_training.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {report_path}", flush=True)


if __name__ == "__main__":
    main()
