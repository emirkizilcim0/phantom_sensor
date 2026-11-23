"""Robot-aware human detector for one room, trained from labelled CSI recordings of that room.

A small neural network scores the last four seconds of CSI from one receive antenna.
It is trained with three kinds of windows from the room it will run in: empty, a person
walking, and a robot driving with no person. Robot-only and empty windows are both
"no human", so the network has to learn what separates a person from another mover.

Inputs (all relative to an empty-room reference measured in the same room):

* level and shape statistics over the last 1 s, 2 s and 4 s, and
* a Butterworth band-pass bank: the energy of the common (all-subcarrier) motion and
  of the frequency-selective motion in each band of ``FEAT_BANDS``.

Every training window is also used played backwards. A reversed walk is a valid walk in
the opposite direction, and without it the network leans on the order in which the
survey happened to be walked.

Training is leave-one-recording-out: each recording is scored by networks that never
saw it. Those held-out scores set the decision threshold and are the reported
development metrics. The saved model is the ensemble of all per-fold networks.

    python -m models.transfer_room_detector            # train, validate and save
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np
from scipy import signal

try:
    from models.numpy_mlp import MLP, softmax, train_classifier
except ImportError:                                    # also allow running from inside models/
    from numpy_mlp import MLP, softmax, train_classifier


HISTORY = 400
SAMPLE_RATE = 100
HOP = 25
SUBCARRIERS = 52
SPANS = (100, 200, HISTORY)
# Same bands as simulation/robot_testing/band_filters.FEAT_BANDS.
FEAT_BANDS = ((0.2, 0.5), (0.5, 1.2), (1.2, 3.0), (3.0, 8.0), (8.0, 15.0), (20.0, 45.0))
BAND_SOS = tuple(signal.butter(4, band, btype="bandpass", fs=SAMPLE_RATE, output="sos") for band in FEAT_BANDS)
GROUPS = ("empty", "human", "robot")
KIND = "room_robot_aware_detector"
DEFAULT_DEV = Path("datasets/robot_test/transfer_development")
DEFAULT_OUT = Path("slam_out/transfer_room_detector.npz")
DEFAULT_METRICS = Path("slam_out/transfer_room_detector_dev.json")


# --------------------------------------------------------------------------- features
def empty_reference(packets):
    """Mean amplitude spectrum of an empty-room capture: the room's reference level."""
    packets = np.asarray(packets, dtype=np.float64)
    if packets.ndim != 2 or packets.shape[1] != SUBCARRIERS or len(packets) < HISTORY:
        raise ValueError("Empty reference needs at least 400 packets with 52 amplitudes each")
    reference = packets.mean(axis=0)
    if not np.isfinite(reference).all() or reference.mean() <= 0:
        raise ValueError("Empty reference must be finite with a positive mean amplitude")
    return np.maximum(reference, 0.01 * reference.mean())


def feature_names():
    names = []
    for span in SPANS:
        tag = f"{span // SAMPLE_RATE}s"
        names += [f"level_q{q}_{tag}" for q in (10, 50, 90)]
        names += [f"abs_shift_sc{g}_{tag}" for g in range(4)]
        names += [f"shift_sc{g}_{tag}" for g in range(4)]
        names += [f"log_std_sc{g}_{tag}" for g in range(4)]
        names += [f"log_step_change_{tag}", f"log_packet_change_{tag}"]
    for low, high in FEAT_BANDS:
        names += [f"butter_{low:g}-{high:g}Hz_common", f"butter_{low:g}-{high:g}Hz_selective"]
    return names


FEATURE_GROUPS = {
    "level_and_shape": [i for i, name in enumerate(feature_names()) if not name.startswith("butter")],
    "butterworth_bank": [i for i, name in enumerate(feature_names()) if name.startswith("butter")],
}


def features(histories, background):
    """Describe each 4 s history [N, 400, 52] by level, spectral shape and band energies."""
    histories = np.asarray(histories, dtype=np.float64)
    if histories.ndim != 3 or histories.shape[1:] != (HISTORY, SUBCARRIERS):
        raise ValueError("Expected CSI amplitude histories shaped [N, 400, 52]")
    residual = np.clip(histories / background, 0.02, 20.0) - 1.0
    count = len(residual)
    blocks = []
    for span in SPANS:
        recent = residual[:, -span:]
        mean = recent.mean(axis=1)
        common = recent.mean(axis=2)
        steps = recent.reshape(count, span // 10, 10, SUBCARRIERS).mean(axis=2)
        blocks += [
            np.quantile(common, (0.1, 0.5, 0.9), axis=1).T,
            np.abs(mean).reshape(count, 4, 13).mean(axis=2),
            mean.reshape(count, 4, 13).mean(axis=2),
            np.log(np.maximum(recent.std(axis=1).reshape(count, 4, 13).mean(axis=2), 1e-5)),
            np.log(np.maximum(np.abs(np.diff(steps, axis=1)).mean(axis=(1, 2)), 1e-5))[:, None],
            np.log(np.maximum(np.abs(np.diff(recent, axis=1)).mean(axis=(1, 2)), 1e-5))[:, None],
        ]
    # Butterworth bank: split the motion into what all subcarriers share and what differs
    # between them, band-pass both, and keep the log energy per band.
    common = residual.mean(axis=2)
    selective = residual - common[:, :, None]
    for sos in BAND_SOS:
        blocks.append(np.log(np.maximum((signal.sosfiltfilt(sos, common, axis=1) ** 2).mean(axis=1), 1e-10))[:, None])
        blocks.append(np.log(np.maximum((signal.sosfiltfilt(sos, selective, axis=1) ** 2).mean(axis=(1, 2)), 1e-10))[:, None])
    return np.concatenate(blocks, axis=1)


def batched_features(histories, background, batch=64):
    if not len(histories):
        return np.empty((0, len(feature_names())))
    return np.concatenate([features(histories[i:i + batch], background) for i in range(0, len(histories), batch)])


# --------------------------------------------------------------------------- inference
class RoomDetector:
    """Ensemble of small MLPs that outputs P(human) for 4 s CSI histories of one room."""

    def __init__(self, checkpoint, empty_packets=None):
        with np.load(checkpoint, allow_pickle=False) as data:
            if str(data["kind"]) != KIND:
                raise ValueError(f"{checkpoint} is not a room detector checkpoint")
            self.threshold = float(data["threshold"])
            self.mean, self.scale = data["mean"], data["scale"]
            self.geometry = data["geometry"]
            self.train_files = [str(name) for name in data["train_files"]]
            self.members = [MLP.from_state_dict({key.split("__", 1)[1]: data[key] for key in data.files
                                                 if key.startswith(f"member{i}__")})
                            for i in range(int(data["members"]))]
            stored_background = data["background"]
        self.background = stored_background if empty_packets is None else empty_reference(empty_packets)

    @property
    def parameter_count(self):
        return sum(member.parameter_count for member in self.members)

    def predict_features(self, values):
        values = np.asarray(values, dtype=np.float64)
        scores = [softmax(member.forward(np.clip((values - mean) / scale, -8, 8)))[:, 1]
                  for member, mean, scale in zip(self.members, self.mean, self.scale)]
        return np.mean(scores, axis=0)

    def predict_histories(self, histories):
        """P(human) for histories shaped [N, 400, 52]."""
        histories = np.asarray(histories)
        if not len(histories):
            return np.empty(0)
        return self.predict_features(batched_features(histories, self.background))

    def predict_history(self, history):
        return float(self.predict_histories(np.asarray(history)[None])[0])


class PresenceFilter:
    """Two-state (human / no human) forward filter that steadies frame-by-frame scores.

    Each score is turned into evidence relative to its model's own threshold, so a score
    at the threshold is neutral. With several scores the weakest evidence counts: every
    model has to agree before the belief moves towards "human".
    """

    def __init__(self, stay=0.95, floor=1e-3):
        self.stay, self.floor = float(stay), float(floor)
        self.reset()

    def reset(self):
        self.belief = 0.0

    @staticmethod
    def log_odds(p):
        p = np.clip(p, 1e-6, 1 - 1e-6)
        return np.log(p) - np.log1p(-p)

    def update(self, scores, thresholds):
        evidence = min(self.log_odds(p) - self.log_odds(t) for p, t in zip(scores, thresholds))
        prior = self.stay * self.belief + (1 - self.stay) * (1 - self.belief)
        prior = float(np.clip(prior, self.floor, 1 - self.floor))
        self.belief = float(1 / (1 + np.exp(-np.clip(self.log_odds(prior) + evidence, -30, 30))))
        return self.belief


# --------------------------------------------------------------------------- data
@dataclass
class Recording:
    path: Path
    csi: np.ndarray            # [packets, 52] amplitude, receive antenna 0
    state: np.ndarray          # per packet: 0 empty, 1 human, 2 robot
    calibration: int
    background: np.ndarray
    geometry: np.ndarray       # rows: Tx xy, Rx xy, room size

    def ends(self, hop=HOP, clean=True):
        """Window end indices after the calibration prefix; clean = one state per history."""
        ends = np.arange(self.calibration + HISTORY, len(self.csi) + 1, hop)
        if clean:
            changes = np.r_[0, np.cumsum(self.state[1:] != self.state[:-1])]
            ends = ends[changes[ends - 1] == changes[ends - HISTORY]]
        return ends

    def histories(self, ends):
        return self.csi[ends[:, None] + np.arange(-HISTORY, 0)]


def load_recording(path):
    """Read one Sionna recording with exclusive empty / human / robot periods."""
    path = Path(path)
    with np.load(path, allow_pickle=False) as data:
        fs = float(data["fs"]) if "fs" in data else SAMPLE_RATE
        csi = np.abs(data["csi_stream"][:, 0]).astype(np.float32)
        human = np.asarray(data["present_t"], dtype=bool)
        robot = (np.asarray(data["robot_present_t"], dtype=bool) if "robot_present_t" in data
                 else np.zeros(len(human), dtype=bool))
        calibration = int(data["calibration_packets"])
        geometry = np.asarray([data[name][:2] for name in ("tx", "rx", "room")], dtype=np.float64)
    if fs != SAMPLE_RATE or csi.shape != (len(human), SUBCARRIERS) or (human & robot).any():
        raise ValueError(f"{path} must be a 100 packets/s, 52-subcarrier recording with separate human and robot periods")
    if not HISTORY <= calibration < len(csi) or (human[:calibration] | robot[:calibration]).any():
        raise ValueError(f"{path} needs an empty calibration prefix of at least 400 packets")
    return Recording(path, csi, human.astype(np.int64) + 2 * robot.astype(np.int64), calibration,
                     empty_reference(csi[:calibration]), geometry)


# --------------------------------------------------------------------------- training
def group_metrics(group, detected):
    truth = group == 1
    tp, fp = int((detected & truth).sum()), int((detected & ~truth).sum())
    fn, tn = int((~detected & truth).sum()), int((~detected & ~truth).sum())

    def rate(mask):
        return float(detected[mask].mean()) if mask.any() else None

    return dict(windows=int(len(group)), tp=tp, fp=fp, fn=fn, tn=tn,
                accuracy=(tp + tn) / max(1, len(group)), precision=tp / max(1, tp + fp),
                recall=tp / max(1, tp + fn), f1=2 * tp / max(1, 2 * tp + fp + fn),
                false_alarm=fp / max(1, fp + tn), empty_false_alarm=rate(group == 0),
                robot_false_alarm=rate(group == 2))


def choose_threshold(group, scores, tolerance=0.002):
    """Minimise the mean error over empty, human and robot-only windows (each weighs 1/3).

    The error is often flat over a range of cutoffs, so the middle of the range within
    ``tolerance`` of the minimum is used; a cutoff at its edge would hinge on a few windows.
    """
    present = [g for g in range(3) if (group == g).any()]
    candidates = np.r_[0.0, np.unique(scores), 1.0]
    midpoints = (candidates[1:] + candidates[:-1]) / 2
    detected = scores[None, :] >= midpoints[:, None]
    loss = sum((~detected[:, group == g]).mean(axis=1) if g == 1 else detected[:, group == g].mean(axis=1)
               for g in present) / len(present)
    best = int(loss.argmin())
    low = high = best
    while low > 0 and loss[low - 1] <= loss[best] + tolerance:
        low -= 1
    while high < len(loss) - 1 and loss[high + 1] <= loss[best] + tolerance:
        high += 1
    cutoff = float(np.clip((midpoints[low] + midpoints[high]) / 2, 0.02, 0.98))
    return cutoff, float(loss[np.abs(midpoints - cutoff).argmin()])


def fit_member(x, group, *, sizes, epochs, weight_decay, noise, seed):
    mean = x.mean(axis=0)
    scale = np.maximum(x.std(axis=0), 1e-4)
    targets = np.eye(2)[(group == 1).astype(int)]
    weights = len(group) / (3.0 * np.bincount(group, minlength=3)[group])      # each state weighs 1/3
    net, history = train_classifier(np.clip((x - mean) / scale, -8, 8), targets, sizes=sizes, weights=weights,
                                    epochs=epochs, batch=64, lr=2e-3, weight_decay=weight_decay,
                                    noise=noise, seed=seed)
    return net, mean, scale, history


def member_scores(net, mean, scale, x):
    return softmax(net.forward(np.clip((x - mean) / scale, -8, 8)))[:, 1]


def fit_fold(data, held_out, columns, *, networks, sizes, epochs, weight_decay, noise, seed):
    """Train ``networks`` MLPs on every recording but one, with each window also played backwards.

    Returns the networks, their mean score on the held-out recording as recorded and played
    backwards, and the number of training windows.
    """
    rest = [d for i, d in enumerate(data) if i != held_out]
    x = np.concatenate([d[k][:, columns] for d in rest for k in (0, 2)])
    group = np.concatenate([d[1] for d in rest for _ in (0, 2)])
    members = [fit_member(x, group, sizes=sizes, epochs=epochs, weight_decay=weight_decay, noise=noise,
                          seed=seed + 1000 * k + held_out) for k in range(networks)]
    scores, backwards = (np.mean([member_scores(net, mean, scale, data[held_out][k][:, columns])
                                  for net, mean, scale, _ in members], axis=0) for k in (0, 2))
    return members, scores, backwards, len(group)


def train(recordings, *, sizes=(64, 32), epochs=60, weight_decay=0.05, noise=0.15, networks_per_fold=3,
          hop=HOP, seed=0, log=print):
    """Leave-one-recording-out training. Returns (checkpoint arrays, report)."""
    if len(recordings) < 3:
        raise ValueError("Need at least three recordings to hold one out at a time")
    geometry = recordings[0].geometry
    if not all(np.allclose(r.geometry, geometry, atol=1e-6) for r in recordings):
        raise ValueError("All recordings must share the Tx, Rx and room geometry")
    data = []
    for rec in recordings:
        ends = rec.ends(hop)
        group = rec.state[ends - 1]
        if len(np.unique(group)) != 3:
            raise ValueError(f"{rec.path} needs clean empty, human and robot-only windows")
        histories = rec.histories(ends)
        data.append((batched_features(histories, rec.background), group,
                     batched_features(histories[:, ::-1], rec.background)))
        log(f"  {rec.path.name}: {len(group)} windows "
            f"({(group == 0).sum()} empty, {(group == 1).sum()} human, {(group == 2).sum()} robot)")

    settings = dict(networks=networks_per_fold, sizes=sizes, epochs=epochs, weight_decay=weight_decay,
                    noise=noise, seed=seed)
    every = np.arange(data[0][0].shape[1])
    members, held_scores, held_backwards, held_groups, folds = [], [], [], [], []
    for index, rec in enumerate(recordings):
        fitted, scores, backwards, train_windows = fit_fold(data, index, every, **settings)
        members += [(net, mean, scale) for net, mean, scale, _ in fitted]
        held_scores.append(scores)
        held_backwards.append(backwards)
        held_groups.append(data[index][1])
        folds.append(dict(held_out=rec.path.name, train_windows=int(train_windows),
                          final_train_loss=float(np.mean([m[3][-1]["train_loss"] for m in fitted]))))
    threshold, balanced_error = choose_threshold(np.concatenate(held_groups), np.concatenate(held_scores))
    for fold, scores, group in zip(folds, held_scores, held_groups):
        fold.update(group_metrics(group, scores >= threshold))
        log(f"  held out {fold['held_out']}: recall {fold['recall']:.1%} | robot false alarms "
            f"{fold['robot_false_alarm']:.1%} | empty false alarms {fold['empty_false_alarm']:.1%}")
    pooled = group_metrics(np.concatenate(held_groups), np.concatenate(held_scores) >= threshold)
    pooled_backwards = group_metrics(np.concatenate(held_groups), np.concatenate(held_backwards) >= threshold)

    # Which inputs matter: retrain without one feature group and score the held-out recordings.
    ablation = {}
    for name, columns in FEATURE_GROUPS.items():
        keep = np.setdiff1d(every, columns)
        scores = [fit_fold(data, index, keep, **settings)[1] for index in range(len(recordings))]
        cutoff, _ = choose_threshold(np.concatenate(held_groups), np.concatenate(scores))
        result = group_metrics(np.concatenate(held_groups), np.concatenate(scores) >= cutoff)
        ablation[f"without_{name}"] = {k: result[k] for k in ("recall", "robot_false_alarm", "empty_false_alarm")}

    arrays = dict(kind=KIND, members=len(members), threshold=threshold,
                  mean=np.stack([m[1] for m in members]), scale=np.stack([m[2] for m in members]),
                  background=np.mean([r.background for r in recordings], axis=0), geometry=geometry,
                  train_files=np.array([str(r.path) for r in recordings]),
                  feature_names=np.array(feature_names()), bands_hz=np.array(FEAT_BANDS),
                  layer_sizes=np.array(members[0][0].sizes), networks_per_fold=networks_per_fold,
                  window=HISTORY)
    for i, (net, _, _) in enumerate(members):
        for key, value in net.state_dict().items():
            arrays[f"member{i}__{key}"] = value
    report = dict(model="ensemble of leave-one-recording-out MLPs", layer_sizes=members[0][0].sizes,
                  networks=len(members), networks_per_fold=networks_per_fold,
                  parameters=sum(m[0].parameter_count for m in members),
                  inputs=len(feature_names()), epochs=epochs, weight_decay=weight_decay, input_noise=noise,
                  threshold=threshold, balanced_error=balanced_error,
                  note="Every recording below was scored only by networks that never saw it.",
                  held_out_pooled=pooled, held_out_pooled_played_backwards=pooled_backwards,
                  held_out_by_recording=folds, feature_group_ablation=ablation)
    return arrays, report


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--recordings", type=Path, nargs="+",
                        default=[DEFAULT_DEV / f"seed_{s}.npz" for s in (101, 103, 107, 109, 113)],
                        help="labelled recordings of the room (empty, human and robot-only periods)")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--metrics", type=Path, default=DEFAULT_METRICS)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if len({p.resolve() for p in args.recordings}) != len(args.recordings):
        parser.error("Each recording may be listed only once")
    if args.epochs < 1:
        parser.error("epochs must be positive")
    print(f"Training the robot-aware detector on {len(args.recordings)} recordings (leave one out):", flush=True)
    arrays, report = train([load_recording(p) for p in args.recordings], epochs=args.epochs, seed=args.seed)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out, **arrays)
    args.metrics.parent.mkdir(parents=True, exist_ok=True)
    args.metrics.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    for label, key in (("Held-out total", "held_out_pooled"), ("Played backwards", "held_out_pooled_played_backwards")):
        pooled = report[key]
        print(f"{label}: recall {pooled['recall']:.1%} | robot false alarms {pooled['robot_false_alarm']:.1%} | "
              f"empty false alarms {pooled['empty_false_alarm']:.1%} | threshold {report['threshold']:.3f}")
    print(f"Saved {args.out} ({report['networks']} networks, {report['parameters']} weights) and {args.metrics}")


if __name__ == "__main__":
    main()
