"""Benchmark and replay CSI human detection and localization in a held-out Sionna layout.

The default pipeline (``room_adapted``) pairs the presence network trained on measured 3DO
with two networks fitted to a survey of this room: a robot-aware human detector and a
heatmap localizer with a grid tracker. The frozen 3DO-only models stay available for
comparison.
"""
from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
import json
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
sys.path.append(str(ROOT / "models"))

from models.train_localization import CsiLocalizer, Frame as GridFrame, csi_features, decode
from simulation.robot_testing.robot_student_replay import Frame, HISTORY, HOP, ReplayView, SAMPLE_RATE


@dataclass
class Scene:
    csi: np.ndarray
    human: np.ndarray
    robot: np.ndarray
    xy: np.ndarray
    robot_xy: np.ndarray
    tx: np.ndarray
    rx: np.ndarray
    room: np.ndarray
    calibration_packets: int
    partition: tuple[np.ndarray, np.ndarray] | None = None


def load_scene(path, reverse_walks=False):
    with np.load(path) as z:
        if float(z["fs"]) != SAMPLE_RATE or len(np.unique(z["session_t"])) != 1:
            raise ValueError("Expected one 100 Hz Sionna stream")
        scene = Scene(np.abs(z["csi_stream"][:, 0]).astype(np.float32),
                      z["present_t"].astype(bool), z["robot_present_t"].astype(bool),
                      z["xy_t"], z["robot_xy_t"], z["tx"][:2], z["rx"][:2],
                      z["room"][:2], int(z["calibration_packets"]),
                      (z["partition_xy"], z["partition_size"])
                      if "partition_xy" in z and "partition_size" in z else None)
    n = len(scene.csi)
    if (scene.csi.shape != (n, 52) or scene.human.shape != (n,) or scene.robot.shape != (n,)
            or scene.xy.shape != (n, 2) or scene.robot_xy.shape != (n, 2)):
        raise ValueError("CSI and ground-truth arrays must align")
    if (scene.human & scene.robot).any():
        raise ValueError("This test requires separate human and robot periods")
    stop = scene.calibration_packets
    if not HISTORY <= stop < n or (scene.human[:stop] | scene.robot[:stop]).any():
        raise ValueError("The designated calibration period must be empty and at least 400 packets")
    if reverse_walks:
        # Play every human and robot period backwards: the same paths in the opposite direction.
        state = scene.human.astype(int) + 2 * scene.robot.astype(int)
        edges = np.r_[0, np.flatnonzero(np.diff(state)) + 1, n]
        for a, b in zip(edges[:-1], edges[1:]):
            if state[a]:
                for values in (scene.csi, scene.xy, scene.robot_xy):
                    values[a:b] = values[a:b][::-1].copy()
    return scene


def test_endpoints(scene):
    ends = np.arange(HISTORY, len(scene.csi) + 1, HOP)
    # Exclude all histories that use a calibration packet or cross a state transition.
    state = scene.human.astype(int) + 2 * scene.robot.astype(int)
    changed = np.r_[0, np.cumsum(state[1:] != state[:-1])]
    keep = (ends - HISTORY >= scene.calibration_packets) & (changed[ends - 1] == changed[ends - HISTORY])
    return ends[keep]


def window_batch(csi, ends):
    return csi[ends[:, None] + np.arange(-HISTORY, 0)]


def align_xy(points, source_tx, source_rx, target_tx, target_rx):
    """Register coordinate frames using the provided link anchors."""
    source = np.asarray(source_rx) - source_tx
    target = target_rx - target_tx
    if np.linalg.norm(source) == 0 or np.linalg.norm(target) == 0:
        raise ValueError("Tx and Rx must be distinct in each coordinate frame")
    angle = np.arctan2(target[1], target[0]) - np.arctan2(source[1], source[0])
    c, s = np.cos(angle), np.sin(angle)
    rotation = np.array([[c, -s], [s, c]])
    scale = np.linalg.norm(target) / np.linalg.norm(source)
    return scale * ((points - source_tx) @ rotation.T) + target_tx


class ThreeDOLocalizer:
    def __init__(self, checkpoint, empty_packets, use_target_spectrum):
        state = torch.load(checkpoint, map_location="cpu", weights_only=False)
        cfg = state["config"]
        self.frame = GridFrame.from_dict(cfg["frame"])
        self.window = int(cfg["window"])
        self.threshold = float(cfg["threshold"])
        self.net = CsiLocalizer(self.frame.grid)
        self.net.load_state_dict(state["model"])
        self.net.eval()
        source = np.asarray(cfg["background"], np.float32)
        target = empty_packets.mean(0)
        # Measured 3DO amplitudes and simulated amplitudes use different units.
        # Match scalar gain in both runs; only the per-subcarrier reference changes.
        self.gain = source.mean() / target.mean()
        self.reference = target * self.gain if use_target_spectrum else source

    @torch.inference_mode()
    def predict_histories(self, histories):
        x = np.stack([csi_features(w[-self.window:] * self.gain, self.reference) for w in histories])
        logits, presence = self.net(torch.from_numpy(x))
        return torch.sigmoid(presence).numpy(), decode(logits, self.frame)


def metrics(truth, robot, score, detected, truth_xy, xy):
    tp = int((detected & truth).sum())
    fp = int((detected & ~truth).sum())
    fn = int((~detected & truth).sum())
    tn = int((~detected & ~truth).sum())

    def ratio(a, b):
        return a / b if b else None

    def quantile(values, q):
        return float(np.quantile(values, q)) if len(values) else None

    errors = np.linalg.norm(xy - truth_xy, axis=1)
    delta = score[truth, None] - score[None, ~truth]
    return dict(windows=len(truth), tp=tp, fp=fp, fn=fn, tn=tn,
                accuracy=ratio(tp + tn, len(truth)), precision=ratio(tp, tp + fp),
                recall=ratio(tp, tp + fn), f1=ratio(2 * tp, 2 * tp + fp + fn),
                false_alarm=ratio(fp, fp + tn),
                robot_false_alarm=ratio(int(detected[robot].sum()), int(robot.sum())),
                empty_false_alarm=ratio(int(detected[~truth & ~robot].sum()), int((~truth & ~robot).sum())),
                auc=float((delta > 0).mean() + 0.5 * (delta == 0).mean()) if delta.size else None,
                xy_median_m=quantile(errors[truth], 0.5),
                xy_p90_m=quantile(errors[truth], 0.9),
                xy_detected_median_m=quantile(errors[truth & detected], 0.5))


class CombinedModel:
    """Gate the heatmap position with the dedicated presence network."""

    def __init__(self, detector, localizer, require_agreement=False):
        self.detector = detector
        self.localizer = localizer
        self.require_agreement = require_agreement
        self.threshold = 0.5 if require_agreement else detector.threshold

    def predict_histories(self, histories):
        score, xy, _ = self.predict_with_components(histories)
        return score, xy

    def predict_with_components(self, histories):
        detection, _ = self.detector.predict_histories(histories)
        corroboration, xy = self.localizer.predict_histories(histories)
        components = np.column_stack([detection, corroboration])
        if not self.require_agreement:
            return detection, xy, components
        # Align the operating thresholds before combining the scores.
        # The combined score is a decision score, not a calibrated probability.
        score = 0.5 + 0.5 * np.minimum(detection - self.detector.threshold,
                                       corroboration - self.localizer.threshold)
        return score, xy, components


class MotorBandGuard:
    """Optional veto for a strong, narrow high-frequency motor signature."""

    def __init__(self, empty):
        from scipy.signal import butter

        self.sos = butter(4, (20, 45), btype="bandpass", fs=SAMPLE_RATE, output="sos")
        self.threshold = max(0.35, float(np.quantile(self.score(window_batch(
            empty, np.arange(HISTORY, len(empty) + 1, HOP))), 0.99)))

    def score(self, histories):
        from scipy.signal import sosfiltfilt

        normalized = histories / np.maximum(histories.mean(axis=1, keepdims=True), 1e-8) - 1
        motor = sosfiltfilt(self.sos, normalized, axis=1)
        power = (np.abs(np.fft.rfft(motor * np.hanning(HISTORY)[None, :, None], axis=1)) ** 2).mean(2)
        band = power[:, 80:181]  # 20–45 Hz at 0.25 Hz per FFT bin.
        return band.max(1) / np.maximum(band.sum(1), 1e-12)


class RoomAdaptedPipeline:
    """3DO presence network + room robot filter + room localizer, run frame by frame.

    Each frame uses the newest four seconds of CSI. The 3DO-trained network reports whether
    anything is moving, the room detector reports whether that mover is a person, and a
    two-state filter needs both to agree. The localizer's floor map is tracked over time
    and forgets its track while nobody is present.
    """

    labels = ("3DO presence network", "Room robot filter", "Human (models agree)")
    colors = ("#3259ba", "#d18a11", "#087f69")
    forget_frames = 8      # frames (2 s) without a person before the position track is dropped

    def __init__(self, args, scene, empty):
        from models.transfer_room_detector import PresenceFilter, RoomDetector
        from models.transfer_room_localizer import TransferRoomLocalizer

        self.detector = RoomDetector(args.room_detector, empty_packets=empty)
        self.localizer = TransferRoomLocalizer(args.room_localizer, empty)
        self.gate = None
        if args.gate_3do:
            from models.train_presence_3do import SupervisedPresenceModel

            self.gate = SupervisedPresenceModel(args.presence, empty_packets=empty)
        if self.gate is None:
            self.labels, self.colors = ("Room robot filter", "Human (filtered)"), self.colors[1:]
        self.filter = PresenceFilter()
        self.threshold = 0.5
        self.absent = self.forget_frames
        expected = np.stack([scene.tx, scene.rx, scene.room])
        for model in (self.detector, self.localizer):
            if not np.allclose(model.geometry, expected, atol=1e-6):
                raise ValueError("Room checkpoint geometry differs from this recording. Use a survey for this layout.")

    def reset(self):
        self.filter.reset()
        self.localizer.reset()
        self.absent = self.forget_frames

    def step(self, history):
        """One frame, in time order: (P(human), tracked human XY, the plotted model scores)."""
        room = self.detector.predict_history(history)
        scores, thresholds = [room], [self.detector.threshold]
        if self.gate is not None:
            motion = float(self.gate.predict_histories(history[None])[0][0])
            scores.insert(0, motion)
            thresholds.insert(0, float(self.gate.threshold))
        belief = self.filter.update(scores, thresholds)
        # Keep the position track through short detection gaps; drop it once the room is clear.
        self.absent = 0 if belief >= self.threshold else self.absent + 1
        xy = self.localizer.track(history, presence=float(self.absent < self.forget_frames))
        return belief, xy, np.array([*scores, belief])

    def run(self, csi, calibration_packets, ends):
        """Process the recording causally and return the outputs at the requested frame ends."""
        self.reset()
        wanted = {int(end): i for i, end in enumerate(ends)}
        score = np.full(len(ends), np.nan)
        xy = np.full((len(ends), 2), np.nan)
        parts = np.full((len(ends), len(self.labels)), np.nan)
        for end in range(HISTORY, len(csi) + 1, HOP):
            if end - HISTORY < calibration_packets:
                continue
            belief, position, components = self.step(csi[end - HISTORY:end])
            if end in wanted:
                score[wanted[end]], xy[wanted[end]], parts[wanted[end]] = belief, position, components
        if np.isnan(score).any():
            raise ValueError("Requested frames must lie on the 0.25 s frame grid after calibration")
        return score, xy, parts


def load_model(name, reference, args, empty, scene=None):
    if name == "room_adapted":
        return RoomAdaptedPipeline(args, scene, empty)
    target = reference == "target_empty"
    if name in ("presence", "combined", "agreement"):
        from models.train_presence_3do import SupervisedPresenceModel

        detector = SupervisedPresenceModel(args.presence, empty_packets=empty if target else None)
        if name == "presence":
            return detector
        return CombinedModel(detector, ThreeDOLocalizer(args.localizer, empty, target),
                             require_agreement=name == "agreement")
    return ThreeDOLocalizer(args.localizer, empty, target)


def predict(model, histories, args, scene):
    score, source_xy = model.predict_histories(histories)
    world_xy = align_xy(source_xy, args.source_tx, args.source_rx, scene.tx, scene.rx)
    return np.asarray(score).reshape(-1), world_xy


def benchmark(args, scene):
    ends = test_endpoints(scene)
    truth, robot, xy = scene.human[ends - 1], scene.robot[ends - 1], scene.xy[ends - 1]
    if not truth.any() or truth.all():
        raise ValueError("The transfer test needs both human and no-human windows")
    empty = scene.csi[:scene.calibration_packets]
    guard = MotorBandGuard(empty) if args.motor_guard else None
    guard_score = guard.score(window_batch(scene.csi, ends)) if guard else np.zeros(len(ends))
    veto = guard_score > guard.threshold if guard else np.zeros(len(ends), bool)
    results, rows = {}, []
    modes = {name: ("source", "target_empty") for name in
             ("presence", "localization_3do", "combined", "agreement")}
    if args.room_detector.is_file() and args.room_localizer.is_file():
        modes["room_adapted"] = ("room_survey",)
    if args.only:
        modes = {name: references for name, references in modes.items() if name in args.only}
    for name, references in modes.items():
        for ref in references:
            model = load_model(name, ref, args, empty, scene)
            parts = np.full((len(ends), 2), np.nan)
            if name == "room_adapted":
                # Stateful pipeline: run the whole recording in time order, then score these frames.
                score, estimate, components = model.run(scene.csi, scene.calibration_packets, ends)
                parts = components[:, -3:-1] if model.gate is not None else np.column_stack(
                    [np.full(len(ends), np.nan), components[:, 0]])
            else:
                batches = [predict(model, window_batch(scene.csi, ends[i:i + 32]), args, scene)
                           for i in range(0, len(ends), 32)]
                score, estimate = (np.concatenate(chunk) for chunk in zip(*batches))
            detected = (score >= model.threshold) & ~veto
            result = metrics(truth, robot, score, detected, xy, estimate)
            result["threshold"] = float(model.threshold)
            if name == "room_adapted":
                baseline = np.linalg.norm(model.localizer.mean_position - xy[truth], axis=1)
                result["xy_mean_position_baseline_median_m"] = float(np.median(baseline))
                result["gate_3do"] = model.gate is not None
            results[f"{name}:{ref}"] = result
            print(f"{name:17} {ref:12} | accuracy {result['accuracy']:.1%} | recall {result['recall']:.1%} | "
                  f"F1 {result['f1'] if result['f1'] is not None else float('nan'):.3f} | "
                  f"FA {result['false_alarm']:.1%} | XY median {result['xy_median_m']:.2f} m", flush=True)
            rows.extend((name, ref, int(end), end / SAMPLE_RATE, int(y), int(r), *point,
                         float(p), int(hit), *pred, float(g), int(v),
                         *("" if np.isnan(c) else float(c) for c in part))
                        for end, y, r, point, p, hit, pred, g, v, part in
                        zip(ends, truth, robot, xy, score, detected, estimate, guard_score, veto, parts))

    args.out.mkdir(parents=True, exist_ok=True)
    record = dict(data=str(args.data), reverse_walks=bool(args.reverse_walks),
                  presence=str(args.presence), localizer=str(args.localizer),
                  room_detector=str(args.room_detector) if "room_adapted" in modes else None,
                  room_localizer=str(args.room_localizer) if "room_adapted" in modes else None,
                  calibration_packets=scene.calibration_packets, human_windows=int(truth.sum()),
                  robot_windows=int(robot.sum()), empty_windows=int((~truth & ~robot).sum()),
                  motor_guard=(dict(threshold=guard.threshold, human_vetoes=int(veto[truth].sum()),
                                    robot_vetoes=int(veto[robot].sum()),
                                    empty_vetoes=int(veto[~truth & ~robot].sum())) if guard else None),
                  reference_protocol=dict(presence="source or target per-subcarrier spectrum; gain-invariant features",
                                          localization_3do="both runs share target empty scalar gain",
                                          room_adapted="networks fitted to separate survey recordings of this room; "
                                                       "empty reference from this recording's calibration packets"),
                  xy_registration=dict(source_tx=args.source_tx, source_rx=args.source_rx,
                                       target_tx=scene.tx.tolist(), target_rx=scene.rx.tolist(),
                                       note="Only 3DO-only XY errors depend on these estimated source anchors."),
                  results=results)
    with (args.out / "metrics.json").open("w", encoding="utf-8") as f:
        json.dump(record, f, indent=2, allow_nan=False)
    with (args.out / "predictions.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(("model", "reference", "packet_end", "time_s", "human", "robot",
                         "true_x", "true_y", "human_score", "detected_human", "pred_x", "pred_y",
                         "motor_score", "motor_veto", "presence_3do_score", "room_filter_score"))
        writer.writerows(rows)
    print(f"Saved {args.out / 'metrics.json'} and {args.out / 'predictions.csv'}")


def replay(args, scene):
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation
    from matplotlib.patches import Rectangle

    empty = scene.csi[:scene.calibration_packets]
    model = load_model(args.model, args.reference, args, empty, scene)
    guard = MotorBandGuard(empty) if args.motor_guard else None
    calibrated = args.reference == "target_empty" or args.model != "presence" or guard is not None
    paired = isinstance(model, CombinedModel)
    streaming = isinstance(model, RoomAdaptedPipeline)
    labels = model.labels if streaming else ("Presence network", "CsiLocalizer presence") if paired else {
        "presence": ("Presence network",),
        "localization_3do": ("CsiLocalizer presence",),
    }[args.model]
    view = ReplayView(binary=True, room=scene.room, tx=scene.tx, rx=scene.rx,
                      title=f"Sionna replay · {args.model.replace('_', ' ')}", score_labels=labels,
                      score_colors=model.colors if streaming else None,
                      threshold=model.threshold if streaming else None,
                      warmup="Calibrating empty room and buffering CSI" if calibrated else "Collecting 4 s of CSI")
    view.prob.set_ylabel("Human-presence probability")
    if scene.partition is not None:
        center, size = scene.partition
        view.map.add_patch(Rectangle(center - size / 2, *size, facecolor="#d6dbe4", edgecolor="#526175"))

    def frames():
        for end in range(HOP, len(scene.csi) + 1, HOP):
            p = position = decision = components = None
            ready = end >= (scene.calibration_packets + HISTORY if calibrated else HISTORY)
            if ready and streaming:
                # Stateful pipeline: frames arrive in time order, one step per frame.
                history = scene.csi[end - HISTORY:end]
                belief, xy, components = model.step(history)
                p = np.array([1 - belief, belief])
                decision = bool(belief >= model.threshold)
                if guard is not None and guard.score(history[None])[0] > guard.threshold:
                    decision = False
                position = xy if decision else None
            elif ready:
                histories = window_batch(scene.csi, np.array([end]))
                if paired:
                    probability, source_xy, raw = model.predict_with_components(histories)
                    components = raw[0]
                else:
                    probability, source_xy = model.predict_histories(histories)
                    components = probability
                xy = align_xy(source_xy, args.source_tx, args.source_rx, scene.tx, scene.rx)
                p = np.array([1 - probability[0], probability[0]])
                decision = bool(probability[0] >= model.threshold)
                if guard is not None and guard.score(histories)[0] > guard.threshold:
                    decision = False
                position = xy[0] if decision else None
            yield Frame(end / SAMPLE_RATE, p, position, int(scene.human[end - 1]), scene.xy[end - 1],
                        scene.robot_xy[end - 1] if scene.robot[end - 1] else None, decision, components)

    animation = FuncAnimation(view.fig, view.update, frames=frames(), init_func=lambda: (),
                              interval=1000 * HOP / (SAMPLE_RATE * args.speed),
                              cache_frame_data=False, repeat=False)
    plt.show()
    return animation


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("datasets/robot_test/sionna_binary_transfer.npz"))
    parser.add_argument("--presence", "--student", dest="presence", type=Path,
                        default=Path("slam_out/3do_presence.pt"))
    parser.add_argument("--localizer", type=Path, default=Path("slam_out/localization_3do_transfer.pt"))
    parser.add_argument("--room-detector", type=Path, default=Path("slam_out/transfer_room_detector.npz"))
    parser.add_argument("--room-localizer", type=Path, default=Path("slam_out/transfer_room_localizer.npz"))
    parser.add_argument("--out", type=Path, default=Path("slam_out/3do_sionna_combined"))
    parser.add_argument("--source-tx", nargs=2, type=float, default=(-1.35, 0.0),
                        help="Tx XY in the measured 3DO coordinate frame (estimated default)")
    parser.add_argument("--source-rx", nargs=2, type=float, default=(5.85, 0.0),
                        help="Rx XY in the measured 3DO coordinate frame (estimated default)")
    parser.add_argument("--gui", action="store_true")
    parser.add_argument("--motor-guard", action="store_true",
                        help="experimental veto for a narrow 20–45 Hz motor line")
    parser.add_argument("--model", choices=("room_adapted", "presence", "localization_3do", "combined",
                                            "agreement", "student"),
                        default="room_adapted", help="pipeline shown by --gui (default: room_adapted)")
    parser.add_argument("--no-3do-gate", dest="gate_3do", action="store_false",
                        help="run room_adapted without the 3DO presence network")
    parser.add_argument("--only", nargs="+", choices=("room_adapted", "presence", "localization_3do",
                                                      "combined", "agreement"),
                        help="benchmark only these pipelines")
    parser.add_argument("--reverse-walks", action="store_true",
                        help="play each human and robot period backwards (same paths, opposite direction)")
    parser.add_argument("--reference", choices=("source", "target_empty"), default="target_empty")
    parser.add_argument("--speed", type=float, default=4)
    args = parser.parse_args()
    if args.motor_guard and args.out == Path("slam_out/3do_sionna_combined"):
        args.out = Path("slam_out/3do_sionna_motor_guard")
    if args.reverse_walks and args.out == Path("slam_out/3do_sionna_combined"):
        args.out = Path("slam_out/3do_sionna_reversed_walks")
    if not np.isfinite(args.speed) or args.speed <= 0:
        parser.error("--speed must be positive and finite")
    if args.model == "student":
        args.model = "presence"
    wanted = {args.model} if args.gui else set(args.only or ("room_adapted", "presence", "localization_3do",
                                                             "combined", "agreement"))
    rooms = (args.room_detector, args.room_localizer)
    if "room_adapted" in wanted and not all(path.is_file() for path in rooms):
        if args.gui or args.only:
            parser.error(f"Missing {rooms[0]} or {rooms[1]}. Train them with "
                         "'python -m models.transfer_room_detector' and 'python -m models.transfer_room_localizer'.")
        wanted.discard("room_adapted")      # the full benchmark still compares the 3DO-only models
    required = [args.data]
    if wanted & {"presence", "combined", "agreement"} or ("room_adapted" in wanted and args.gate_3do):
        required.append(args.presence)
    if wanted & {"localization_3do", "combined", "agreement"}:
        required.append(args.localizer)
    for path in required:
        if not path.is_file():
            parser.error(f"Missing file: {path}")
    torch.set_num_threads(1)
    scene = load_scene(args.data, args.reverse_walks)
    if args.gui:
        replay(args, scene)
    else:
        benchmark(args, scene)


if __name__ == "__main__":
    main()
