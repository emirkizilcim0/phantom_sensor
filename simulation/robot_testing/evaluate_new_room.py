"""What the models do in room B: empty, human, robot and human + robot.

Room B (``sionna_new_room_experiment.py``) was never used to design or train the models
from room A. Three pipelines are compared on the same test recording; all three get the
empty-room reference from the recording's first eight seconds:

* ``presence_only``  the 3DO presence network alone (trained on measured 3DO only)
* ``zero_shot``      3DO network + room-A robot filter + room-A localizer, used in room B
                     without any room-B training: what happens if you just move the system
* ``calibrated``     3DO network + robot filter and localizer retrained on room-B survey
                     recordings: the intended way to set up a new room

Survey recordings never include human + robot together, so that state is new to every
model. A window counts as "human" in the human and human + robot states.

    python -m models.transfer_room_detector --recordings datasets/robot_test/new_room/survey_seed_201.npz datasets/robot_test/new_room/survey_seed_203.npz datasets/robot_test/new_room/survey_seed_207.npz datasets/robot_test/new_room/survey_seed_209.npz datasets/robot_test/new_room/survey_seed_211.npz --out slam_out/room_b_detector.npz --metrics slam_out/room_b_detector_dev.json
    python -m models.transfer_room_localizer --recordings datasets/robot_test/new_room/survey_seed_201.npz datasets/robot_test/new_room/survey_seed_203.npz datasets/robot_test/new_room/survey_seed_207.npz datasets/robot_test/new_room/survey_seed_209.npz datasets/robot_test/new_room/survey_seed_211.npz --out slam_out/room_b_localizer.npz --metrics slam_out/room_b_localizer_dev.json
    python .\\simulation\\robot_testing\\evaluate_new_room.py
    python .\\simulation\\robot_testing\\evaluate_new_room.py --gui --pipeline calibrated --speed 4
    python .\\simulation\\robot_testing\\evaluate_new_room.py --gui --pipeline zero_shot --speed 4
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from models.transfer_room_detector import PresenceFilter, RoomDetector
from models.transfer_room_localizer import TransferRoomLocalizer
from simulation.robot_testing.robot_student_replay import Frame, HISTORY, HOP, ReplayView, SAMPLE_RATE

STATES = ("empty", "human", "robot", "human_and_robot")
FORGET_FRAMES = 8                      # 2 s without a person before the position track is dropped


def region_projection(grid, room, cell_m):
    """Map mass by fractional floor position, assuming uniform mass within each source cell."""
    axes = []
    for count, source_length, target_length in zip(grid.shape, grid.room, room):
        source = np.arange(count + 1, dtype=float) * grid.cell
        source[-1] = source_length
        source *= target_length / source_length
        target = np.minimum(np.arange(int(np.ceil(target_length / cell_m)) + 1) * cell_m, target_length)
        overlap = (np.minimum(target[1:, None], source[None, 1:])
                   - np.maximum(target[:-1, None], source[None, :-1]))
        axes.append(np.maximum(overlap, 0) / np.diff(source))
    return axes


def region_target(xy, shape, cell_m):
    index = np.minimum(np.maximum(np.floor(np.asarray(xy) / cell_m).astype(int), 0), shape - 1)
    return int(index[0] * shape[1] + index[1])


class Recording:
    def __init__(self, path, links=None):
        with np.load(path, allow_pickle=False) as z:
            if float(z["fs"]) != SAMPLE_RATE:
                raise ValueError("Expected a 100 packets/s recording")
            self.csi = np.abs(z["csi_stream"][:, 0]).astype(np.float32)
            self.human = z["present_t"].astype(bool)
            self.robot = z["robot_present_t"].astype(bool)
            self.xy, self.robot_xy = z["xy_t"].astype(float), z["robot_xy_t"].astype(float)
            self.tx, self.rx, self.room = (np.asarray(z[k][:2], float) for k in ("tx", "rx", "room"))
            self.calibration = int(z["calibration_packets"])
            self.obstacles = (list(zip(z["obstacle_xy"], z["obstacle_size"])) if "obstacle_xy" in z.files else [])
            # Every ESP32 receiver (antenna 0): [packets, K, 52]; Rx 0 is the detector's link.
            if "csi_links" in z.files:
                self.links = np.abs(z["csi_links"][:, :links]).astype(np.float32)
                self.rx_list = np.asarray(z["rx_list"][:links, :2], float)
            else:
                self.links, self.rx_list = self.csi[:, None], self.rx[None]
        self.state = self.human.astype(int) + 2 * self.robot.astype(int)
        if not HISTORY <= self.calibration < len(self.csi) or self.state[:self.calibration].any():
            raise ValueError("The first calibration packets must be empty and at least 400 packets long")
        self.empty = self.csi[:self.calibration]
        self.empty_links = self.links[:self.calibration]
        self.calibration_source = f"live: first {self.calibration / SAMPLE_RATE:.0f} s of this recording"
        self.geometry = np.stack([self.tx, self.rx, self.room])
        self._check_calibration()

    def _check_calibration(self):
        """Motion check of the empty-room reference (works without labels, as on hardware)."""
        from models.room_calibration import MOTION_LIMIT, calibration_motion

        self.calibration_motion = calibration_motion(self.empty_links)
        self.calibration_ok = self.calibration_motion <= MOTION_LIMIT
        if not self.calibration_ok:
            print(f"WARNING: motion during calibration (ratio {self.calibration_motion:.2f} > {MOTION_LIMIT}); "
                  "every model's empty-room reference is unreliable. Recalibrate with the room empty.")

    def use_calibration(self, path):
        """Take the empty-room reference from a saved calibration file instead of this recording.

        Scoring then starts as soon as 4 s of CSI are buffered, as it would at a hardware start-up."""
        from models.room_calibration import check_geometry, load_calibration

        cal = load_calibration(path)
        check_geometry(cal, self.tx, self.rx_list, self.room)
        self.empty_links = cal["empty_links"][:, :len(self.rx_list)]
        self.empty = self.empty_links[:, 0]
        self.calibration = 0
        self.calibration_source = f"saved: {Path(path).name}"
        self._check_calibration()

    def scored_ends(self):
        """Frame ends after calibration whose 4 s history lies in one state."""
        ends = np.arange(self.calibration + HISTORY, len(self.csi) + 1, HOP)
        changed = np.r_[0, np.cumsum(self.state[1:] != self.state[:-1])]
        return ends[changed[ends - 1] == changed[ends - HISTORY]]


class Pipeline:
    """3DO presence network, optionally gated by a robot filter, plus an optional localizer."""

    def __init__(self, name, recording, presence_path, detector_path=None, localizer_path=None, cell_m=1.0,
                 *, domain_models=False, adapt=False):
        from models.train_presence_3do import SupervisedPresenceModel

        self.name = name
        self.cell_m = cell_m
        self.domain_models = domain_models
        self.presence = SupervisedPresenceModel(presence_path, empty_packets=recording.empty)
        if domain_models:
            from models.domain_presence import DomainPresence
            from models.domain_localizer import DomainLocalizer

            # Multi-link detector: every receiver's empty reference and position.
            self.detector = DomainPresence(detector_path, recording.empty_links, adapt=bool(adapt),
                                           tta_mode=adapt if isinstance(adapt, str) else "class",
                                           geometry=recording.geometry, receivers=recording.rx_list)
            self.localizer = DomainLocalizer(localizer_path, recording.empty_links, recording.tx, recording.rx_list,
                                             recording.room, recording.obstacles)
        else:
            self.detector = None if detector_path is None else RoomDetector(detector_path, empty_packets=recording.empty)
            self.localizer = None if localizer_path is None else TransferRoomLocalizer(localizer_path, recording.empty)
        if self.localizer is not None:
            self.xy_scale = recording.room / self.localizer.grid.room
            self.region_x, self.region_y = region_projection(self.localizer.grid, recording.room, cell_m)
        self.same_room = {}
        for label, model in (("robot filter", self.detector), ("localizer", self.localizer)):
            if model is not None:
                geometries = model.train_geometries if domain_models else [model.geometry]
                self.same_room[label] = any(np.allclose(g, recording.geometry, atol=1e-6) for g in geometries)
        detector_label = "Multi-room detector" if domain_models else "Robot filter"
        self.labels = ("3DO presence network",) + ((detector_label,) if self.detector else ()) + ("Human (final)",)
        self.colors = ("#3259ba",) + (("#d18a11",) if self.detector else ()) + ("#087f69",)
        self.filter = PresenceFilter()
        self.threshold = 0.5
        self.reset()

    def reset(self):
        self.filter.reset()
        if hasattr(self.detector, "reset"):
            self.detector.reset()
        self.absent = FORGET_FRAMES
        if self.localizer is not None:
            self.localizer.reset()

    def step(self, history, robot=None, links=None):
        scores = [float(self.presence.predict_histories(history[None])[0][0])]
        thresholds = [float(self.presence.threshold)]
        if self.detector is not None:
            if self.domain_models:
                # Every receiver + (for pose-aware checkpoints) the robot's SLAM pose over the window.
                scores.append(self.detector.predict_history(history if links is None else links, robot))
            else:
                scores.append(self.detector.predict_history(history))
            thresholds.append(self.detector.threshold)
        belief = self.filter.update(scores, thresholds)
        self.absent = 0 if belief >= self.threshold else self.absent + 1
        xy = None
        if self.localizer is not None:
            # The multi-link localizer uses every receiver; the old Room A localizer only Rx 0.
            source = links if self.domain_models and links is not None else history
            xy = self.localizer.track(source, presence=float(self.absent < FORGET_FRAMES))
            xy = xy * self.xy_scale
        return belief, xy, np.array([*scores, belief])

    def frames(self, rec):
        """Causal replay, one step per 0.25 s after the calibration period."""
        self.reset()
        for end in range(HOP, len(rec.csi) + 1, HOP):
            truth = int(rec.human[end - 1])
            robot_xy = rec.robot_xy[end - 1] if rec.robot[end - 1] else None
            if end - HISTORY < rec.calibration:
                yield Frame(end / SAMPLE_RATE, None, None, truth, rec.xy[end - 1], robot_xy), None
                continue
            # Robot pose over the window (from LiDAR SLAM on hardware); used only by pose-aware detectors.
            robot = (rec.robot_xy[end - HISTORY:end], rec.robot[end - HISTORY:end])
            belief, xy, scores = self.step(rec.csi[end - HISTORY:end], robot, rec.links[end - HISTORY:end])
            decision = bool(belief >= self.threshold)
            regions = None
            if self.localizer is not None:
                fine = self.localizer.tracker.belief.reshape(self.localizer.grid.shape)
                regions = (self.region_x @ fine @ self.region_y.T).ravel()
            yield (Frame(end / SAMPLE_RATE, np.array([1 - belief, belief]), xy if decision else None, truth,
                         rec.xy[end - 1], robot_xy, decision, scores), (end, belief, decision, xy, scores, regions))


def score(pipeline, rec):
    wanted = set(rec.scored_ends().tolist())
    rows, stream_ends, calls, latencies = [], [], [], []
    frames = iter(pipeline.frames(rec))
    while True:
        start = perf_counter()
        item = next(frames, None)
        if item is None:
            break
        duration = perf_counter() - start
        _, out = item
        if out is not None:
            stream_ends.append(out[0])
            calls.append(out[2])
            latencies.append(duration * 1000)
            if out[0] in wanted:
                rows.append(out)
    if not rows:
        raise ValueError("Recording has no complete single-state evaluation windows after calibration")
    end = np.array([r[0] for r in rows])
    state = rec.state[end - 1]
    decision = np.array([r[2] for r in rows])
    truth = np.isin(state, (1, 3))
    confusion = dict(tp=int((decision & truth).sum()), tn=int((~decision & ~truth).sum()),
                     fp=int((decision & ~truth).sum()), fn=int((~decision & truth).sum()))
    result = dict(windows=int(len(end)), same_room_as_training=pipeline.same_room,
                  confusion=confusion,
                  called_human_by_state={STATES[s]: float(decision[state == s].mean()) for s in range(4)
                                         if (state == s).any()},
                  windows_by_state={STATES[s]: int((state == s).sum()) for s in range(4) if (state == s).any()},
                  accuracy=float((decision == truth).mean()), recall=float(decision[truth].mean()) if truth.any() else None,
                  precision=float(decision[truth].sum() / max(1, decision.sum())),
                  f1=float(2 * (decision & truth).sum() / max(1, decision.sum() + truth.sum())))
    stream_ends = np.asarray(stream_ends)
    present = rec.human[stream_ends - 1]
    calls = np.asarray(calls)
    alarms = calls & ~present
    starts = np.flatnonzero(rec.human & ~np.r_[False, rec.human[:-1]])
    stops = np.flatnonzero(rec.human & ~np.r_[rec.human[1:], False]) + 1
    delays = []
    for first, stop in zip(starts, stops):
        hits = stream_ends[(stream_ends > first) & (stream_ends <= stop) & calls]
        delays.append(float((hits[0] - first) / SAMPLE_RATE) if len(hits) else None)
    episodes = int((alarms & ~np.r_[False, alarms[:-1]]).sum())
    negative_minutes = (~present).sum() * HOP / SAMPLE_RATE / 60
    result["stream"] = dict(frames=len(calls), accuracy=float((calls == present).mean()),
                            f1=float(2 * (calls & present).sum() / max(1, calls.sum() + present.sum())),
                            false_alarm_episodes=episodes,
                            false_alarm_episodes_per_negative_minute=episodes / negative_minutes if negative_minutes else None,
                            human_entry_to_first_positive_s=delays, replay_step_p95_ms=float(np.percentile(latencies, 95)))
    if pipeline.detector is not None:
        raw = np.array([r[4][1] >= pipeline.detector.threshold for r in rows])
        result["detector_before_fusion"] = dict(f1=float(2 * (raw & truth).sum() / max(1, raw.sum() + truth.sum())),
                                                threshold=float(pipeline.detector.threshold),
                                                called_human_by_state={STATES[s]: float(raw[state == s].mean())
                                                                       for s in range(4) if (state == s).any()})
        if getattr(pipeline.detector, "adapt", False):
            result["detector_before_fusion"]["adaptation_updates"] = int(pipeline.detector.updates)
    if pipeline.localizer is not None and truth.any():
        xy = np.array([r[3] for r in rows])
        guess = rec.xy[rec.human].mean(axis=0)     # oracle reference, for descriptive comparison only
        for s in (1, 3):
            mask = state == s
            if not mask.any():
                continue
            error = np.linalg.norm(xy[mask] - rec.xy[end[mask] - 1], axis=1)
            baseline = np.linalg.norm(guess - rec.xy[end[mask] - 1], axis=1)
            result[f"xy_{STATES[s]}"] = dict(median_m=float(np.median(error)), p90_m=float(np.quantile(error, 0.9)),
                                             average_position_guess_median_m=float(np.median(baseline)))
        shape = np.ceil(rec.room / pipeline.cell_m).astype(int)
        maps = np.stack([r[5] for r in rows])
        targets = np.array([region_target(point, shape, pipeline.cell_m) for point in rec.xy[end[truth] - 1]], dtype=int)
        ranked = np.argsort(-maps[truth], axis=1, kind="stable")
        correct = ranked[:, 0] == targets
        top3 = (ranked[:, :3] == targets[:, None]).any(1)
        mass = maps[truth][np.arange(len(targets)), targets]
        free = np.ones(shape.prod(), dtype=bool)
        centres = (np.stack(np.unravel_index(np.arange(shape.prod()), tuple(shape)), 1) + 0.5) * pipeline.cell_m
        for centre, size in rec.obstacles:
            free &= ~np.all(np.abs(centres - np.asarray(centre)) <= np.asarray(size) / 2, axis=1)
        result["grid"] = dict(cell_m=pipeline.cell_m, shape=shape.tolist(), windows=int(truth.sum()),
                            chance_top1=float(1 / free.sum()), chance_top3=float(min(1, 3 / free.sum())),
                            note="Tracked mass on the recording floor grid; scored on human truth. Calibration unverified.",
                            top1_accuracy=float(correct.mean()), top3_accuracy=float(top3.mean()),
                            mean_true_cell_mass=float(mass.mean()),
                            detection_and_correct_cell=float((decision[truth] & correct).mean()))
    details = [(pipeline.name, int(e), e / SAMPLE_RATE, STATES[rec.state[e - 1]], int(d), float(b),
                *(("", "") if xy is None else (float(xy[0]), float(xy[1]))), *rec.xy[e - 1],
                s[0], s[1] if len(s) == 3 else "", s[-1],
                int(m.argmax()) if m is not None else "",
                region_target(rec.xy[e - 1], shape, pipeline.cell_m) if m is not None and rec.human[e - 1] else "")
               for e, b, d, xy, s, m in rows]
    return result, details


def benchmark(args, rec, pipelines):
    results, details = {}, []
    for pipeline in pipelines:
        result, rows = score(pipeline, rec)
        results[pipeline.name] = result
        details += rows
        called = result["called_human_by_state"]
        line = (f"{pipeline.name:14} called human: " + " | ".join(f"{k} {v:5.1%}" for k, v in called.items())
                + f" || accuracy {result['accuracy']:.1%} | F1 {result['f1']:.3f}")
        if "grid" in result:
            grid = result["grid"]
            line += f" | grid top-1 {grid['top1_accuracy']:.1%}, top-3 {grid['top3_accuracy']:.1%}"
        for s in ("human", "human_and_robot"):
            if f"xy_{s}" in result:
                xy = result[f"xy_{s}"]
                line += f" | XY {s} {xy['median_m']:.2f} m (guess {xy['average_position_guess_median_m']:.2f} m)"
        print(line)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "metrics.json").write_text(json.dumps(dict(
        data=str(args.data), room=dict(tx=rec.tx.tolist(), rx=rec.rx.tolist(), size=rec.room.tolist()),
        note="'called human' should be 0% for empty and robot, 100% for human and human_and_robot",
        results=results), indent=2) + "\n", encoding="utf-8")
    with (args.out / "predictions.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(("pipeline", "end_packet", "time_s", "state", "called_human", "final_probability",
                         "pred_x", "pred_y", "true_x", "true_y", "presence_3do_score", "detector_score",
                         "final_score", "predicted_cell", "true_cell"))
        writer.writerows(details)
    print(f"Saved {args.out / 'metrics.json'} and {args.out / 'predictions.csv'}")


def replay(args, rec, pipeline):
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation
    from matplotlib.patches import Rectangle

    status = "OK" if rec.calibration_ok else "MOTION - recalibrate"
    title = (f"{Path(args.data).parent.name} · {pipeline.name.replace('_', ' ')} · {len(rec.rx_list)} Rx · "
             f"calibration {rec.calibration_source.split(':')[0]} {status}")
    view = ReplayView(binary=True, room=rec.room, tx=rec.tx, rx=rec.rx, title=title,
                      score_labels=pipeline.labels, score_colors=pipeline.colors, threshold=pipeline.threshold,
                      warmup=("Calibrating empty room and buffering CSI" if rec.calibration
                              else "Saved calibration loaded: buffering 4 s of CSI"))
    for k, r in enumerate(rec.rx_list):
        # Dotted Tx -> Rx lines: the links whose CSI the models read.
        view.map.plot([rec.tx[0], r[0]], [rec.tx[1], r[1]], ls=":", lw=0.9, color="#8e6bb3", alpha=0.7, zorder=1)
        if k:
            view.map.scatter(*r, marker="v", s=60, color="#d18a11", zorder=5)
            view.map.annotate(f"Rx{k}", r, textcoords="offset points", xytext=(6, -10), fontsize=8)
    print(f"Calibration: {rec.calibration_source}, motion ratio {rec.calibration_motion:.2f} ({status})", flush=True)
    for centre, size in rec.obstacles:
        view.map.add_patch(Rectangle(np.asarray(centre) - np.asarray(size) / 2, *size,
                                     facecolor="#cfd6e0", edgecolor="#526175", zorder=1))
    view.prob.set_ylabel("Human-presence probability")
    view.summary.set_position((1.03, 0.45))      # beside the map: the Tx sits in room B's top-left corner
    if args.localization == "grid" and pipeline.localizer is not None:
        shape = np.ceil(rec.room / args.grid_cell_m).astype(int)
        xedges = np.minimum(np.arange(shape[0] + 1) * args.grid_cell_m, rec.room[0])
        yedges = np.minimum(np.arange(shape[1] + 1) * args.grid_cell_m, rec.room[1])
        heatmap = view.map.pcolormesh(xedges, yedges, np.zeros(shape[::-1]), cmap="Oranges",
                                      vmin=0, vmax=1, alpha=0.65, zorder=0)
        selected = Rectangle((0, 0), args.grid_cell_m, args.grid_cell_m, fill=False,
                             edgecolor="#dd5131", linewidth=2, visible=False)
        view.map.add_patch(selected)
        # Runners-up: localization is uncertain, so the 2nd and 3rd most likely cells are outlined too.
        runners = [Rectangle((0, 0), args.grid_cell_m, args.grid_cell_m, fill=False, edgecolor="#dd5131",
                             linewidth=1, linestyle="--", visible=False) for _ in range(2)]
        for patch in runners:
            view.map.add_patch(patch)
        view.estimate.set_label("_nolegend_")
        view.map.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0))
        view.fig.colorbar(heatmap, ax=view.map, label="Tracked cell probability mass",
                          orientation="horizontal", fraction=0.045, pad=0.14, shrink=0.65)

    def update(item):
        frame, out = item
        artists = view.update(frame)
        if args.localization == "grid" and pipeline.localizer is not None:
            visible = out is not None and bool(out[2])
            selected.set_visible(visible)
            view.estimate.set_data([], [])
            for patch in runners:
                patch.set_visible(False)
            if visible:
                mass = out[5]
                heatmap.set_array(mass.reshape(shape).T.ravel())
                ranked = np.argsort(-mass, kind="stable")[:3]
                for patch, flat in zip((selected, *runners), ranked):
                    i, j = np.unravel_index(int(flat), tuple(shape))
                    patch.set_xy((xedges[i], yedges[j]))
                    patch.set_width(xedges[i + 1] - xedges[i])
                    patch.set_height(yedges[j + 1] - yedges[j])
                    patch.set_visible(True)
                index = np.unravel_index(int(ranked[0]), tuple(shape))
                view.summary.set_text(f"Model: Human\nMost likely cell: {index[0]}, {index[1]}\n"
                                      f"Cell mass: {mass[ranked[0]]:.1%} (top 3: {mass[ranked].sum():.0%})\n"
                                      f"Cell size: {args.grid_cell_m:g} m")
            else:
                heatmap.set_array(np.zeros(shape.prod()))
            return (*artists, heatmap, selected, *runners)
        return artists

    animation = FuncAnimation(view.fig, update, frames=pipeline.frames(rec),
                              init_func=lambda: (), interval=1000 * HOP / (SAMPLE_RATE * args.speed),
                              cache_frame_data=False, repeat=False)
    plt.show()
    return animation


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, default=Path("datasets/robot_test/new_room/test_seed_251.npz"))
    parser.add_argument("--presence", type=Path, default=Path("slam_out/3do_presence.pt"))
    parser.add_argument("--room-a-detector", type=Path, default=Path("slam_out/transfer_room_detector.npz"))
    parser.add_argument("--room-a-localizer", type=Path, default=Path("slam_out/transfer_room_localizer.npz"))
    parser.add_argument("--room-b-detector", type=Path, default=Path("slam_out/room_b_detector.npz"))
    parser.add_argument("--room-b-localizer", type=Path, default=Path("slam_out/room_b_localizer.npz"))
    parser.add_argument("--out", type=Path, default=Path("slam_out/room_b_test"))
    parser.add_argument("--pipeline", choices=("calibrated", "zero_shot", "presence_only"), default="calibrated",
                        help="pipeline shown by --gui")
    parser.add_argument("--gui", action="store_true")
    parser.add_argument("--speed", type=float, default=4)
    parser.add_argument("--localization", choices=("grid", "xy"), default="grid")
    parser.add_argument("--grid-cell-m", type=float, default=1.0,
                        help="display and score room regions in metres (multiple of trained 0.5 m grid)")
    args = parser.parse_args()
    if (not np.isfinite(args.grid_cell_m) or args.grid_cell_m < 0.5
            or not np.isclose(args.grid_cell_m / 0.5, round(args.grid_cell_m / 0.5))):
        parser.error("--grid-cell-m must be a positive multiple of 0.5 m")
    if not np.isfinite(args.speed) or args.speed <= 0:
        parser.error("--speed must be positive and finite")
    for path in (args.data, args.presence):
        if not path.is_file():
            parser.error(f"Missing {path}. See the commands at the top of this file.")
    rec = Recording(args.data)
    available = {"presence_only": (None, None), "zero_shot": (args.room_a_detector, args.room_a_localizer),
                 "calibrated": (args.room_b_detector, args.room_b_localizer)}
    missing = {name for name, paths in available.items() if any(p is not None and not p.is_file() for p in paths)}
    if args.gui and args.pipeline in missing:
        parser.error(f"Missing checkpoints for {args.pipeline}. See the commands at the top of this file.")
    for name in sorted(missing):
        print(f"Skipping {name}: checkpoints not found ({', '.join(str(p) for p in available[name])})")
    names = [args.pipeline] if args.gui else [n for n in available if n not in missing]
    pipelines = [Pipeline(n, rec, args.presence, *available[n], cell_m=args.grid_cell_m) for n in names]
    for pipeline in pipelines:
        if pipeline.name == "calibrated" and not all(pipeline.same_room.values()):
            parser.error("The room-B checkpoints were trained on another room. Retrain them on room-B surveys.")
    if args.gui:
        replay(args, rec, pipelines[0])
    else:
        benchmark(args, rec, pipelines)


if __name__ == "__main__":
    main()
