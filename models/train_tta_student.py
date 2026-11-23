"""Distill the simulation teachers into a standalone neural detector and XY regressor."""
from __future__ import annotations

import argparse
import copy
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from models.csi_mlp import mlp, tensor

from simulation.sionna_common import (
    CalibratedDetector, DomainAdapter, FingerprintLocalizer, calibration_features,
    fingerprint_features, load_sionna, window_fraction,
)


class WalkPresenceNet(nn.Module):
    """Three learned affine responses, pooled with the teacher's max structure."""

    def __init__(self):
        super().__init__()
        self.log_slope = nn.Parameter(torch.zeros(3))
        self.bias = nn.Parameter(torch.zeros(3))

    def forward(self, x):
        return (x * self.log_slope.exp() + self.bias).amax(dim=1)


def train_presence(evidence, teacher_probability):
    model = WalkPresenceNet()
    x, target = tensor(evidence), tensor(teacher_probability)
    # High-confidence labels are plentiful. Near-threshold windows carry more
    # information about where the student's decision changes.
    weight = 0.15 + 4 * target * (1 - target)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.02)
    for _ in range(1200):
        losses = F.binary_cross_entropy_with_logits(model(x), target, reduction="none")
        loss = (losses * weight).mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    return model.eval()


def train_mlp(x, target, epochs, categorical=False):
    mean = x.mean(0)
    scale = np.maximum(x.std(0), 1e-6)
    x = tensor(((x - mean) / scale).clip(-12, 12))
    if categorical:
        labels = torch.as_tensor(target, dtype=torch.long)
        counts = labels.bincount(minlength=4).clamp_min(1)
        weight = (counts.sum() / (4 * counts)).float()
        model = mlp(x.shape[1], 4)
    else:
        labels = tensor(target)
        model = mlp(x.shape[1], 2)
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=0.01)
    for _ in range(epochs):
        for indices in torch.randperm(len(x)).split(128):
            prediction = model(x[indices])
            if categorical:
                loss = F.cross_entropy(prediction, labels[indices], weight=weight)
            else:
                loss = F.smooth_l1_loss(prediction, labels[indices], beta=0.3)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    return model.eval(), tensor(mean), tensor(scale)


def report(name, probability, positions, truth, xy):
    present = probability >= 0.5
    error = np.linalg.norm(positions[truth] - xy[truth], axis=1)
    hit_error = np.linalg.norm(positions[truth & present] - xy[truth & present], axis=1)
    gated = f"{np.median(hit_error):.2f} m" if len(hit_error) else "n/a"
    print(f"{name}: recall {present[truth].mean():.1%}, false alarms {present[~truth].mean():.1%}, "
          f"XY median {np.median(error):.2f} m, p90 {np.quantile(error, 0.9):.2f} m, "
          f"detected-only median {gated}")


def walk_inputs(window, bg, center, scale):
    evidence = (calibration_features(window, bg) - center) / scale
    fingerprint = fingerprint_features(window[-100:], bg)
    return evidence, fingerprint


def robot_spectrum(ratios, hf):
    from simulation.robot_testing.band_filters import feature_vector

    return np.r_[feature_vector(ratios, hf), np.log10(max(ratios["motor"], 1e-12))]


class Student:
    """Load trained weights. Prediction only needs extracted CSI features."""

    def __init__(self, checkpoint):
        self.config = torch.load(checkpoint, map_location="cpu", weights_only=True)
        config = self.config
        self.kind = config["kind"]
        self.detector = WalkPresenceNet() if self.kind == "walk" else mlp(len(config["det_mean"]), 4)
        self.detector.load_state_dict(config["detector"])
        self.localizer = mlp(len(config["xy_mean"]), 2)
        self.localizer.load_state_dict(config["localizer"])
        self.detector.eval()
        self.localizer.eval()

    @torch.no_grad()
    def predict(self, evidence, fingerprints):
        cfg = self.config
        if self.kind == "walk":
            p = torch.sigmoid(self.detector(tensor(evidence)))
        else:
            features = ((tensor(evidence) - cfg["det_mean"]) / cfg["det_scale"]).clamp(-12, 12)
            p = self.detector(features).softmax(1)
        x = ((tensor(fingerprints) - cfg["xy_mean"]) / cfg["xy_scale"]).clamp(-12, 12)
        return p.numpy(), self.localizer(x).numpy()

    def predict_windows(self, windows):
        """Predict from adapted walking CSI [batch, 200, 52]."""
        if self.kind != "walk" or windows.ndim != 3 or windows.shape[1:] != (200, 52):
            raise ValueError("Expected adapted walking CSI [batch, 200, 52]")
        cfg = self.config
        features = [walk_inputs(x, cfg["bg"].numpy(), cfg["center"].numpy(), cfg["scale"].numpy())
                    for x in windows]
        return self.predict(*map(np.stack, zip(*features)))

    def predict_raw_walk(self, windows):
        """Predict from recording magnitudes [batch, 200, 52] without added simulation noise."""
        return self.predict_windows(np.asarray(windows, np.float32) * self.config["gain"])

    def predict_robot_history(self, history):
        """Predict four class probabilities and XY from the last 400 raw Rx0 packets."""
        from simulation.robot_testing.band_filters import LineDetector
        from simulation.robot_testing.robot_common import DomainAdapter, fingerprint_features

        history = np.asarray(history, np.float32)
        if self.kind != "robot" or history.shape != (400, 52):
            raise ValueError("Expected a robot checkpoint and raw CSI history [400, 52]")
        cfg = self.config
        lines = LineDetector(100.0, seconds=4)
        lines.push(history / cfg["bg_raw"].numpy() - 1.0)
        adapter = DomainAdapter(noise_rel=0.0, agc_rel=0.0)
        adapter.gain = cfg["gain"]
        window = adapter.adapt(history[-200:].T, 200)
        hf = adapter._last_hf_energy / (cfg["hf_empty"] + 1e-9)
        return self.predict(robot_spectrum(lines.ratios(), hf)[None],
                            fingerprint_features(window, cfg["bg"].numpy())[None])


def train_walk(args, data, out):
    csi, present, xy, groups = load_sionna(data, hop=args.hop, return_groups=True)
    fraction = window_fraction(data, hop=args.hop)
    if groups is None:
        raise ValueError("Walking distillation requires continuous recordings with session IDs")
    sessions = np.unique(groups)
    occupied_sessions = np.unique(groups[present.astype(bool)])
    empty_sessions = np.setdiff1d(sessions, occupied_sessions)
    if not len(empty_sessions) or not 1 <= args.fp_sessions < len(occupied_sessions):
        raise ValueError("Need an empty session, at least one survey session and one held-out walking session")
    survey_groups = occupied_sessions[:args.fp_sessions]
    calibration = np.flatnonzero(groups == empty_sessions[0])[:args.calib]
    survey = np.flatnonzero(np.isin(groups, survey_groups))
    anchors = survey[(fraction[survey] >= 0.95) & (present[survey] == 1)]

    adapter = DomainAdapter(45.0, args.noise, args.agc, args.seed)
    adapter.fit(csi[calibration])
    bg = adapter.clean(csi[calibration]).mean(axis=(0, 2)).astype(np.float32)
    fp = FingerprintLocalizer(bg, k=3)
    fp.fit(np.stack([fp.features(adapter.adapt(csi[i], 200)[-100:]) for i in anchors]), xy[anchors])
    teacher = CalibratedDetector(adapter, csi, calibration, bg, 200)
    center, scale = teacher.mu, teacher.sd * teacher.z_thr

    # Train on the survey only. A separate RNG copy preserves the replay noise
    # sequence used by the original command on its held-out sessions.
    train_adapter = copy.deepcopy(adapter)
    evidence, teacher_p, features, teacher_xy = [], [], [], []
    training = np.r_[calibration, survey]
    for _ in range(4):
        for i in training:
            window = train_adapter.adapt(csi[i], 200)
            d, f = walk_inputs(window, bg, center, scale)
            p = teacher.prob(window)
            evidence.append(d)
            teacher_p.append(p)
            if p >= 0.5 and fraction[i] >= 0.95:
                features.append(f)
                teacher_xy.append(fp.predict(window[-100:]))
    detector = train_presence(evidence, teacher_p)
    localizer, mean, sd = train_mlp(np.stack(features), np.stack(teacher_xy), args.epochs)
    print(f"[survey] sessions {survey_groups.tolist()}, {len(anchors)} fingerprint anchors, "
          f"{len(evidence)} training windows, {len(features)} XY pseudo-labels")
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(dict(kind="walk", detector=detector.state_dict(), localizer=localizer.state_dict(),
                    xy_mean=mean, xy_scale=sd, bg=tensor(bg), center=tensor(center), scale=tensor(scale),
                    gain=adapter.gain, noise=args.noise, agc=args.agc, window=200, hop=args.hop,
                    survey_sessions=survey_groups.tolist()), out)
    print(f"Saved {out}; detector slopes {detector.log_slope.exp().detach().tolist()}, "
          f"biases {detector.bias.detach().tolist()}")

    stream = np.flatnonzero(np.isin(groups, occupied_sessions[args.fp_sessions:]))
    windows, tp, targets = [], [], []
    for i in stream:
        window = adapter.adapt(csi[i], 200)
        adapter.adapt(csi[i], args.legacy_loc_window)  # original script generates a second view per window
        if fraction[i] not in (0, 1):
            continue
        windows.append(window)
        tp.append(teacher.prob(window))
        targets.append(fp.predict(window[-100:]))
    test = stream[np.isin(fraction[stream], (0, 1))]
    tp, targets = np.asarray(tp), np.asarray(targets)
    probability, positions = Student(out).predict_windows(np.stack(windows))
    print(f"[test] {len(test)} windows, sessions {np.unique(groups[test]).tolist()}")
    report("Calibrated + fingerprint teachers", tp, targets, present[test].astype(bool), xy[test])
    report("Neural student only", probability, positions, present[test].astype(bool), xy[test])
    print(f"Student/teacher presence agreement {np.mean((probability >= 0.5) == (tp >= 0.5)):.1%}")


def train_robot(args, data, out, *, checkpoint=None, legacy=None, csv_path=None):
    from simulation.robot_testing.band_filters import HumanRobotClassifier
    from simulation.robot_testing.robot_common import (
        CalibratedDetector as RobotDetector, DomainAdapter as RobotAdapter,
        FingerprintLocalizer as RobotFingerprint, load_sionna_robot,
    )
    from simulation.robot_testing.simulate_human_robot import HIST, clean_history_mask, compute_line_ratios

    csi, present, xy, _, kind = load_sionna_robot(data)
    with np.load(data) as recording:
        if len(np.unique(recording["session_t"])) != 1:
            raise ValueError("Robot spectral replay expects one continuous timeline")
        raw_stream = recording["csi_stream"][:, 0]
    # Split the scripted timeline before calibrating any teacher. Keep a
    # full history buffer between the fitting and evaluation halves.
    changed = np.flatnonzero(np.diff(kind)) + 1
    train_mask = np.zeros(len(kind), dtype=bool)
    test_mask = np.zeros_like(train_mask)
    for start, stop in zip(np.r_[0, changed], np.r_[changed, len(kind)]):
        mid = (start + stop) // 2
        train_mask[start:mid] = True
        test_mask[mid + HIST:stop] = True
    clean = np.logical_or.reduce([clean_history_mask(kind, {k}) for k in range(4)])
    train_mask &= clean
    test_mask &= clean
    if any(not np.any(train_mask & (kind == k)) or not np.any(test_mask & (kind == k)) for k in range(4)):
        raise ValueError("The robot timeline needs train and held-out windows for all four states")
    empty = np.flatnonzero(train_mask & (kind == 0))
    adapter = RobotAdapter(45.0, noise_rel=0.0, agc_rel=0.0)
    adapter.fit(csi[empty])
    bg = adapter.clean(csi[empty]).mean(axis=(0, 2)).astype(np.float32)
    bg_raw = bg / adapter.gain
    detector = RobotDetector(adapter, csi, empty[:80], bg, 200)
    ratios = compute_line_ratios(raw_stream, bg_raw, len(csi))
    indices = np.flatnonzero(train_mask | test_mask)
    windows, hf = {}, {}
    for i in indices:
        windows[i] = adapter.adapt(csi[i], 200)
        hf[i] = adapter._last_hf_energy / (detector.hf_empty + 1e-9)
    by_kind = [np.flatnonzero(train_mask & (kind == k)) for k in range(4)]
    nonrobot = np.r_[by_kind[0], by_kind[1]]
    teacher = HumanRobotClassifier([ratios[i] for i in empty], [ratios[i] for i in nonrobot],
                                   [ratios[i] for i in by_kind[2]])
    teacher.fit_hf([hf[i] for i in nonrobot])
    teacher.fit_separator(*[([ratios[i] for i in ids], [hf[i] for i in ids]) for ids in by_kind[2:]])
    print(teacher.describe())

    survey = np.r_[by_kind[1], by_kind[3]]
    fp = RobotFingerprint(bg, k=7)
    fp.fit(np.stack([fp.features(windows[i]) for i in survey]), xy[survey])
    spectrum = {i: robot_spectrum(ratios[i], hf[i]) for i in indices}
    if checkpoint is None:
        train = np.flatnonzero(train_mask)
        pseudo = np.array([teacher.classify(ratios[i], hf[i])[0] for i in train])
        train_xy = train[np.isin(pseudo, (1, 3))]
        det, det_mean, det_scale = train_mlp(np.stack([spectrum[i] for i in train]), pseudo,
                                           args.epochs, categorical=True)
        loc, xy_mean, xy_scale = train_mlp(np.stack([fp.features(windows[i]) for i in train_xy]),
                                          np.stack([fp.predict(windows[i]) for i in train_xy]), args.epochs)
        out.parent.mkdir(parents=True, exist_ok=True)
        torch.save(dict(kind="robot", detector=det.state_dict(), localizer=loc.state_dict(),
                        det_mean=det_mean, det_scale=det_scale, xy_mean=xy_mean, xy_scale=xy_scale,
                        bg=tensor(bg), bg_raw=tensor(bg_raw), gain=adapter.gain, hf_empty=detector.hf_empty,
                        window=200, hop=25), out)
        checkpoint = out
        print(f"Saved {out}; {len(train)} train and {len(survey)} survey windows")

    test = np.flatnonzero(test_mask)
    classes = np.array([teacher.classify(ratios[i], hf[i])[0] for i in test])
    teacher_xy = np.stack([fp.predict(windows[i]) for i in test])
    student = Student(checkpoint)
    if student.kind != "robot":
        raise ValueError("A robot student checkpoint is required")
    if not np.allclose(student.config["bg_raw"].numpy(), bg_raw, rtol=1e-5, atol=1e-9):
        raise ValueError("The replay's empty-room spectrum differs from the saved checkpoint")
    print(f"Loaded {checkpoint}; detector {sum(p.numel() for p in student.detector.parameters()):,} "
          f"parameters, localizer {sum(p.numel() for p in student.localizer.parameters()):,} parameters")
    if legacy is None:
        p, student_xy = student.predict(np.stack([spectrum[i] for i in test]),
                                        np.stack([fp.features(windows[i]) for i in test]))
    else:
        # In benchmark mode, run the deployed inference entry point on raw
        # packet histories. The student receives no teacher scores or positions.
        ends = 200 + 25 * test
        predictions = [student.predict_robot_history(raw_stream[end - 400:end]) for end in ends]
        p, student_xy = (np.concatenate(parts) for parts in zip(*predictions))
    print(f"[test] {len(test)} embargoed held-out timeline windows")
    for name, prediction, positions in (("Spectral + fingerprint teachers", classes, teacher_xy),
                                        ("Neural student only", p.argmax(1), student_xy)):
        human = np.isin(prediction, (1, 3))
        report(name, human, positions, present[test].astype(bool), xy[test])
        for k, label in enumerate(("empty", "human", "robot", "both")):
            mask = kind[test] == k
            print(f"  {label}: human flagged {human[mask].mean():.1%} "
                  f"({mask.sum()} windows), class accuracy {(prediction[mask] == k).mean():.1%}")
    if legacy is not None:
        score, hits, baseline_xy = evaluate_rba(legacy, [windows[i] for i in test], bg)
        report("Frozen 3DO RBA checkpoints", hits, baseline_xy, present[test].astype(bool), xy[test])
        if csv_path is not None:
            rows = np.column_stack([test, kind[test], xy[test], classes, teacher_xy,
                                    p.argmax(1), p[:, 1] + p[:, 3], student_xy, score, hits, baseline_xy])
            csv_path = Path(csv_path)
            csv_path.parent.mkdir(parents=True, exist_ok=True)
            np.savetxt(csv_path, rows, delimiter=",", fmt="%.8g", comments="",
                       header="window,true_class,true_x,true_y,teacher_class,teacher_x,teacher_y,"
                              "student_class,student_human_probability,student_x,student_y,"
                              "rba_human_probability,rba_human_decision,rba_x,rba_y")
            print(f"Per-window results saved to {csv_path}")


@torch.inference_mode()
def evaluate_rba(checkpoints, windows, bg):
    from simulation.robot_testing.simulate_human_robot import RX_WORLD, TX_WORLD
    from models.train_localization import MultiTargetLocalizer, csi_features, decode
    from simulation.sionna_common import NNDetector

    det = NNDetector(checkpoints[0], "cpu")
    loc = MultiTargetLocalizer(checkpoints[1], device="cpu")
    # Keep the trained frame and align the original model's link to the test
    # link, as in the walking replay. Neither checkpoint is fine-tuned.
    scale, rotation, shift = loc._room_to_world(RX_WORLD, TX_WORLD)
    scores, positions = [], []
    for start in range(0, len(windows), 32):
        batch = windows[start:start + 32]
        scores.append(det.prob(np.stack([det.features(w[-det.window:]) for w in batch])))
        features = np.stack([csi_features(w[-loc.window:], bg) for w in batch])
        logits, _ = loc.net(tensor(features))
        positions.append(scale * (decode(logits, loc.frame) @ rotation.T) + shift)
    score = np.concatenate(scores)
    print(f"Frozen RBA uses its saved presence threshold {det.threshold:.4f}")
    return score, score >= det.threshold, np.concatenate(positions)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenario", choices=("walk", "robot"), default="walk")
    parser.add_argument("--data", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--fp-sessions", type=int, default=3)
    parser.add_argument("--calib", type=int, default=60)
    parser.add_argument("--noise", type=float, default=0.065)
    parser.add_argument("--agc", type=float, default=0.01)
    parser.add_argument("--hop", type=int, default=25)
    parser.add_argument("--legacy-loc-window", type=int, default=100)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if min(args.epochs, args.calib, args.hop, args.legacy_loc_window) < 1:
        parser.error("Epochs, calibration size, hop and localizer window must be positive")
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    if args.scenario == "walk":
        train_walk(args, args.data or Path("datasets/sionna_results/sionna_walk.npz"),
                   args.out or Path("slam_out/sionna_walk_student.pt"))
    else:
        train_robot(args, args.data or Path("datasets/robot_test/sionna_robot.npz"),
                    args.out or Path("slam_out/sionna_robot_student.pt"))


if __name__ == "__main__":
    main()
