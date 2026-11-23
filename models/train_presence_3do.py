"""Train supervised presence and XY networks on measured 3DO labels."""
from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from models.csi_datasets import find_sequences, official_split
from models.train_physics_3do import read_sequence, threshold_for
from models.csi_mlp import mlp, tensor
from simulation.robot_testing.band_filters import FEAT_BANDS


HISTORY = 400
CAL_PACKETS = 12_000
FREQUENCIES = np.fft.rfftfreq(HISTORY, d=0.01)
BAND_MASKS = [(FREQUENCIES >= low) & (FREQUENCIES < high) for low, high in FEAT_BANDS]
TAPER = np.hanning(HISTORY).astype(np.float32)


def window_features(histories, background):
    """Use scale-free spectral evidence and a 156-component XY fingerprint."""
    windows = np.asarray(histories, dtype=np.float32)
    if windows.ndim != 3 or windows.shape[1:] != (HISTORY, 52):
        raise ValueError("Expected CSI [N, 400, 52] at nominal 100 packets/s")
    gain = np.maximum(windows.mean(axis=(1, 2), keepdims=True), 1e-12)
    relative = windows / gain
    shape = relative / np.maximum(relative.mean(axis=2, keepdims=True), 1e-6)
    residual = shape[:, -200:].mean(1) - background

    centered = relative - relative.mean(axis=1, keepdims=True)
    spectrum = np.abs(np.fft.rfft(centered * TAPER[None, :, None], axis=1)) ** 2
    power = spectrum.mean(axis=2) / (HISTORY * np.sum(TAPER**2))
    bands = np.stack([power[:, mask].sum(1) for mask in BAND_MASKS], axis=1)
    high = power[:, BAND_MASKS[-1]]
    motor_concentration = high.max(1) / np.maximum(high.sum(1), 1e-9)
    dynamic = shape.std(axis=1)
    deriv = np.abs(np.diff(shape, axis=1)).mean(axis=1)
    motion = np.column_stack([np.log10(np.maximum(bands, 1e-9)),
                              np.log10(np.maximum(dynamic.mean(1), 1e-6)),
                              np.log10(np.maximum(deriv.mean(1), 1e-6))])
    static = np.stack([np.abs(residual).mean(1), np.sqrt((residual**2).mean(1)),
                       motor_concentration], axis=1)
    return np.concatenate([motion, static], axis=1).astype(np.float32), np.concatenate(
        [residual, dynamic, deriv], axis=1).astype(np.float32)


def frame_batches(packets, ends, batch_size=48):
    offsets = np.arange(-HISTORY, 0)
    for start in range(0, len(ends), batch_size):
        yield packets[ends[start:start + batch_size, None] + offsets]


def calibrate(empty_packets):
    packets = np.asarray(empty_packets, dtype=np.float32)
    if packets.ndim != 2 or packets.shape[1] != 52 or len(packets) < HISTORY:
        raise ValueError("Empty calibration needs at least 400 packets with 52 subcarriers")
    if not np.isfinite(packets).all() or np.mean(packets) <= 0:
        raise ValueError("Empty calibration must contain finite, positive-average amplitude")
    shape = packets / np.maximum(packets.mean(1, keepdims=True), 1e-12)
    background = shape.mean(0)
    ends = np.arange(HISTORY, len(packets) + 1, HISTORY)
    evidence = np.concatenate([window_features(w, background)[0] for w in frame_batches(packets, ends)])
    # Subtract room-level motion and background mismatch at inference. Keep a
    # floor through the network's train-only feature scaling.
    return background, np.median(evidence, axis=0)


def standardized(features, mean, scale):
    return tensor((features - mean) / scale).clamp(-10, 10)


class SupervisedPresenceModel:
    """Load frozen 3DO-trained networks, optionally with a target empty reference."""

    def __init__(self, checkpoint, empty_packets=None):
        config = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if config["kind"] != "robot_3do_binary":
            raise ValueError("Expected a supervised presence checkpoint trained on measured 3DO")
        self.config = config
        self.threshold = config["threshold"]
        self.detector = mlp(config["det_mean"].numel(), 2)
        self.detector.load_state_dict(config["detector"])
        self.detector.eval()
        self.localizer = mlp(config["xy_mean"].numel(), 2)
        self.localizer.load_state_dict(config["localizer"])
        self.localizer.eval()
        if empty_packets is None:
            self.calibration = (config["background"].numpy(), config["empty_evidence"].numpy())
        else:
            self.calibration = calibrate(empty_packets)

    @torch.no_grad()
    def predict_features(self, evidence, fingerprint):
        c = self.config
        p = self.detector(standardized(evidence, c["det_mean"].numpy(), c["det_scale"].numpy())).softmax(1)[:, 1]
        xy = self.localizer(standardized(fingerprint, c["xy_mean"].numpy(), c["xy_scale"].numpy()))
        return p.numpy(), (xy * c["coordinate_scale"] + c["coordinate_mean"]).numpy()

    def predict_histories(self, histories):
        background, empty_evidence = self.calibration
        chunks = []
        for start in range(0, len(histories), 48):
            evidence, fingerprint = window_features(histories[start:start + 48], background)
            chunks.append(self.predict_features(evidence - empty_evidence, fingerprint))
        if not chunks:
            return np.empty(0), np.empty((0, 2))
        return tuple(np.concatenate(column) for column in zip(*chunks))

    def predict_robot_history(self, history):
        p, xy = self.predict_histories(np.asarray(history)[None])
        return float(p[0]), xy[0]


def collect(sequences, calibration, stride, *, reserve=None):
    background, empty_evidence = calibration
    evidence, fingerprint, labels, positions = [], [], [], []
    for seq in sequences:
        packets, present, xy = read_sequence(seq)
        start = reserve[1] if reserve is not None and seq.path == reserve[0] else 0
        ends = np.arange(start + HISTORY, len(packets) + 1, stride)
        for windows in frame_batches(packets, ends):
            d, f = window_features(windows, background)
            evidence.append(d - empty_evidence)
            fingerprint.append(f)
        labels.append(present[ends - 1])
        positions.append(xy[ends - 1])
    return tuple(np.concatenate(group) for group in (evidence, fingerprint, labels, positions))


def fit_network(train_x, train_y, val_x, val_y, epochs, *, detector):
    mean = train_x.mean(0)
    scale = np.maximum(train_x.std(0), 1e-4)
    train_x, val_x = standardized(train_x, mean, scale), standardized(val_x, mean, scale)
    net = mlp(train_x.shape[1], 2)
    optimizer = torch.optim.AdamW(net.parameters(), lr=0.002, weight_decay=0.025)
    if detector:
        train_y = torch.as_tensor(train_y.astype(np.int64))
        val_y = torch.as_tensor(val_y.astype(np.int64))
        counts = train_y.bincount(minlength=2)
        weights = counts.sum() / (2 * counts)
    else:
        train_y, val_y = tensor(train_y), tensor(val_y)
    best_loss, best_epoch, state = float("inf"), 0, None
    for epoch in range(1, epochs + 1):
        for ids in torch.randperm(len(train_x)).split(128):
            predictions = net(train_x[ids] + 0.03 * torch.randn_like(train_x[ids]))
            loss = (F.cross_entropy(predictions, train_y[ids], weight=weights) if detector
                    else F.smooth_l1_loss(predictions, train_y[ids]))
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        with torch.no_grad():
            predictions = net(val_x)
            objective = (F.cross_entropy(predictions, val_y, weight=weights) if detector
                         else (predictions - val_y).norm(dim=1).median())
        if objective.item() < best_loss:
            best_loss, best_epoch = objective.item(), epoch
            state = copy.deepcopy(net.state_dict())
    net.load_state_dict(state)
    print(f"Selected {'presence' if detector else 'XY'} epoch {best_epoch}/{epochs}")
    return net.eval(), tensor(mean), tensor(scale)


def metrics(labels, scores, xy_truth, xy, threshold):
    decision = scores >= threshold
    tp, fp = int((labels & decision).sum()), int((~labels & decision).sum())
    fn, tn = int((labels & ~decision).sum()), int((~labels & ~decision).sum())
    error = np.linalg.norm(xy[labels] - xy_truth[labels], axis=1)
    return dict(windows=len(labels), tp=tp, fp=fp, fn=fn, tn=tn,
                accuracy=(tp + tn) / len(labels), precision=tp / max(1, tp + fp),
                recall=tp / max(1, tp + fn), f1=2 * tp / max(1, 2 * tp + fp + fn),
                false_alarm=fp / max(1, fp + tn),
                median_xy_m=float(np.median(error)), p90_xy_m=float(np.quantile(error, 0.9)))


def background_sequence(group):
    return next(seq for seq in group if seq.kind == "b" and seq.idx == 1)


def calibration_packets(seq):
    packets, present, _ = read_sequence(seq)
    if present[:CAL_PACKETS].any():
        raise ValueError(f"Calibration recording {seq.path} contains occupied packets")
    return packets[:CAL_PACKETS]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, help="3DO directory containing d1, d2 and d3")
    parser.add_argument("--out", type=Path, default=Path("slam_out/3do_presence.pt"))
    parser.add_argument("--metrics", type=Path, default=Path("slam_out/robot_student_3do_metrics.json"))
    parser.add_argument("--epochs", type=int, default=35)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--train-stride", type=int, default=50)
    parser.add_argument("--eval-stride", type=int, default=100)
    parser.add_argument("--pos-scale", type=float, default=1.0, help="3DO coordinate units to metres")
    args = parser.parse_args()
    if min(args.epochs, args.train_stride, args.eval_stride) < 1 or args.pos_scale <= 0:
        parser.error("epochs, strides and position scale must be positive")
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    groups = official_split(find_sequences(args.data))
    source = background_sequence(groups["train"])
    source_packets = calibration_packets(source)
    source_calibration = calibrate(source_packets)
    print("Extracting measured day-1 training and validation windows...", flush=True)
    train_d, train_f, train_y, train_xy = collect(
        groups["train"], source_calibration, args.train_stride, reserve=(source.path, len(source_packets)))
    val_d, val_f, val_y, val_xy = collect(groups["val"], source_calibration, args.eval_stride)
    train_p = train_y & np.isfinite(train_xy).all(1)
    val_p = val_y & np.isfinite(val_xy).all(1)
    train_xy, val_xy = train_xy * args.pos_scale, val_xy * args.pos_scale
    center = train_xy[train_p].mean(0)
    scale = np.maximum(train_xy[train_p].std(0), 1e-3)
    print(f"Fitting on {len(train_y)} training windows ({train_p.sum()} with human XY), "
          f"validating on {len(val_y)}.", flush=True)
    detector, det_mean, det_scale = fit_network(train_d, train_y, val_d, val_y, args.epochs, detector=True)
    localizer, xy_mean, xy_scale = fit_network(
        train_f[train_p], (train_xy[train_p] - center) / scale, val_f[val_p], (val_xy[val_p] - center) / scale,
        args.epochs, detector=False)
    with torch.no_grad():
        val_scores = detector(standardized(val_d, det_mean.numpy(), det_scale.numpy())).softmax(1)[:, 1].numpy()
    threshold = threshold_for(val_y, val_scores)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(dict(kind="robot_3do_binary", detector=detector.state_dict(), localizer=localizer.state_dict(),
                    det_mean=det_mean, det_scale=det_scale, xy_mean=xy_mean, xy_scale=xy_scale,
                    coordinate_mean=tensor(center), coordinate_scale=tensor(scale), threshold=threshold,
                    background=tensor(source_calibration[0]), empty_evidence=tensor(source_calibration[1]),
                    pos_scale=args.pos_scale, window=HISTORY, training_data="measured_3DO_day_1"), args.out)
    print(f"Saved {args.out} | fixed validation threshold {threshold:.6f}", flush=True)

    model = SupervisedPresenceModel(args.out)
    result = {}
    for name in ("test_d1", "test_d2", "test_d3"):
        sequences = groups[name]
        reserved = None
        calibrations = {"source": source_calibration}
        if name != "test_d1":
            empty = background_sequence(sequences)
            empty_packets = calibration_packets(empty)
            reserved = empty.path, len(empty_packets)
            calibrations["target_empty"] = calibrate(empty_packets)
        result[name] = {}
        for mode, calibration in calibrations.items():
            d, f, y, xy = collect(sequences, calibration, args.eval_stride, reserve=reserved)
            p, prediction = model.predict_features(d, f)
            result[name][mode] = metrics(y, p, xy * args.pos_scale, prediction, threshold)
            print(name, mode, json.dumps(result[name][mode]), flush=True)
    args.metrics.parent.mkdir(parents=True, exist_ok=True)
    args.metrics.write_text(json.dumps(result, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
