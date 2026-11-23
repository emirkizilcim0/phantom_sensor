"""Human localizer for one room, trained from a labelled CSI survey of that room.

A neural network (NumPy MLP) turns the last two seconds of CSI from one receive antenna
into a probability map over the floor. A grid filter then tracks the person: it carries
the previous map forward with a walking-speed motion model and multiplies in the new
map, so a single ambiguous reading cannot make the estimate jump across the room.

CSI amplitude fingerprints depend on the room, so this model is fitted to recordings
with known positions taken in the room where it will run (a site survey). Every survey
walk is also used played backwards: a reversed walk is a valid walk in the opposite
direction, and without it the network memorises the direction the survey was walked in.

Training is leave-one-recording-out: every recording is localized by networks that
never saw it, and those held-out errors are the reported development metrics. The
saved model is the ensemble of all per-fold networks.

    python -m models.transfer_room_localizer           # train, validate and save
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np

try:
    from models.numpy_mlp import MLP, softmax, train_classifier
except ImportError:                                    # also allow running from inside models/
    from numpy_mlp import MLP, softmax, train_classifier


HISTORY = 400
SAMPLE_RATE = 100
HOP = 25
SUBCARRIERS = 52
BLOCK = 25                    # packets averaged into one spectrum (0.25 s)
BLOCKS = 8                    # spectra given to the network (2 s of context)
CONTEXT = BLOCK * BLOCKS
CELL_M = 0.5                  # floor grid resolution
TARGET_SIGMA_M = 0.4          # width of the training target around the true position
MOTION_SIGMA_M = 0.35         # how far a person may drift between two frames (0.25 s)
KIND = "room_heatmap_localizer"
DEFAULT_DEV = Path("datasets/robot_test/transfer_development")
DEFAULT_OUT = Path("slam_out/transfer_room_localizer.npz")
DEFAULT_METRICS = Path("slam_out/transfer_room_localizer_dev.json")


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


def spectrogram(histories, reference):
    """Log amplitude relative to the empty room for the last eight 0.25 s blocks: [N, 8 * 52]."""
    histories = np.asarray(histories, dtype=np.float64)
    if histories.ndim != 3 or histories.shape[1] < CONTEXT or histories.shape[2] != SUBCARRIERS:
        raise ValueError("Expected CSI amplitude histories shaped [N, >=200, 52]")
    blocks = histories[:, -CONTEXT:].reshape(len(histories), BLOCKS, BLOCK, SUBCARRIERS).mean(axis=2)
    return np.log(np.clip(blocks / reference, 0.05, 20.0)).reshape(len(histories), -1)


# --------------------------------------------------------------------------- floor grid
class FloorGrid:
    """Square cells covering the room floor, with helpers for maps over those cells."""

    def __init__(self, room, cell=CELL_M):
        self.room = np.asarray(room, dtype=np.float64)[:2]
        self.cell = float(cell)
        x = np.arange(self.cell / 2, self.room[0], self.cell)
        y = np.arange(self.cell / 2, self.room[1], self.cell)
        self.shape = (len(x), len(y))
        self.cells = np.column_stack([np.repeat(x, len(y)), np.tile(y, len(x))])

    def gaussian(self, xy, sigma):
        """One normalised map per position: a Gaussian bump centred on it."""
        xy = np.atleast_2d(np.asarray(xy, dtype=np.float64))
        maps = np.exp(-((self.cells[None] - xy[:, None]) ** 2).sum(axis=2) / (2 * sigma ** 2))
        return maps / maps.sum(axis=1, keepdims=True)

    def transition(self, sigma):
        """Per-axis Gaussian step matrices of the motion model (a person stays inside the room)."""
        steps = []
        for count in self.shape:
            offset = (np.arange(count)[:, None] - np.arange(count)[None, :]) * self.cell
            step = np.exp(-offset ** 2 / (2 * sigma ** 2))
            steps.append(step / step.sum(axis=0, keepdims=True))
        return steps

    def diffuse(self, belief, steps):
        """Move a map one frame forward with the matrices from ``transition``."""
        return (steps[0] @ belief.reshape(self.shape) @ steps[1].T).ravel()

    def mean(self, belief):
        return belief @ self.cells


class GridTracker:
    """Bayes filter over the floor grid: predict with the motion model, update with a map."""

    def __init__(self, grid, prior, motion_sigma=MOTION_SIGMA_M):
        self.grid, self.prior = grid, prior / prior.sum()
        self.steps = grid.transition(float(motion_sigma))
        self.reset()

    def reset(self):
        self.belief = self.prior.copy()

    def update(self, heatmap, presence=1.0):
        """Fold in one network map. ``presence`` in [0, 1] forgets the track when nobody is there."""
        presence = float(np.clip(presence, 0.0, 1.0))
        predicted = presence * self.grid.diffuse(self.belief, self.steps) + (1 - presence) * self.prior
        belief = (predicted + 1e-9) * heatmap
        self.belief = belief / belief.sum()
        return self.grid.mean(self.belief)


# --------------------------------------------------------------------------- inference
class TransferRoomLocalizer:
    """Ensemble of heatmap MLPs plus the grid tracker for one surveyed room."""

    def __init__(self, checkpoint, empty_packets=None):
        with np.load(checkpoint, allow_pickle=False) as data:
            if str(data["kind"]) != KIND:
                raise ValueError(f"{checkpoint} is not a room localizer checkpoint")
            self.geometry = data["geometry"]
            self.grid = FloorGrid(self.geometry[2], float(data["cell_m"]))
            self.mean, self.scale = data["mean"], data["scale"]
            self.prior = data["prior"]
            self.mean_position = data["mean_position"]
            self.motion_sigma = float(data["motion_sigma_m"])
            self.train_files = [str(name) for name in data["train_files"]]
            self.members = [MLP.from_state_dict({key.split("__", 1)[1]: data[key] for key in data.files
                                                 if key.startswith(f"member{i}__")})
                            for i in range(int(data["members"]))]
            stored_reference = data["reference"]
        self.reference = stored_reference if empty_packets is None else empty_reference(empty_packets)
        self.tracker = GridTracker(self.grid, self.prior, self.motion_sigma)

    @property
    def parameter_count(self):
        return sum(member.parameter_count for member in self.members)

    def heatmaps(self, histories):
        """Probability map over the floor cells for each history: [N, cells]."""
        values = spectrogram(histories, self.reference)
        maps = [softmax(member.forward(np.clip((values - mean) / scale, -8, 8)))
                for member, mean, scale in zip(self.members, self.mean, self.scale)]
        return np.mean(maps, axis=0)

    def predict_histories(self, histories):
        """Single-frame XY (no tracking): the mean of each network map."""
        return self.heatmaps(histories) @ self.grid.cells

    def reset(self):
        self.tracker.reset()

    def track(self, history, presence=1.0):
        """Tracked XY for the newest history; call once per frame, in time order."""
        return self.tracker.update(self.heatmaps(np.asarray(history)[None])[0], presence)


# --------------------------------------------------------------------------- data
@dataclass
class Survey:
    path: Path
    csi: np.ndarray            # [packets, 52] amplitude, receive antenna 0
    human: np.ndarray          # per packet
    xy: np.ndarray             # per packet human position
    calibration: int
    reference: np.ndarray
    geometry: np.ndarray       # rows: Tx xy, Rx xy, room size

    def phases(self):
        """(start, stop) packet ranges of continuous human presence."""
        edges = np.flatnonzero(np.diff(np.r_[0, self.human.astype(np.int8), 0]))
        return list(zip(edges[::2], edges[1::2]))

    def ends(self, hop, first=BLOCK):
        """Per phase: window ends whose newest ``first`` packets all have the person present."""
        return [np.arange(max(start + first, CONTEXT), stop + 1, hop) for start, stop in self.phases()]

    def histories(self, ends):
        return self.csi[ends[:, None] + np.arange(-CONTEXT, 0)]


def played_backwards(survey):
    """The same survey with every human period reversed in time (the walk in the other direction)."""
    csi, xy = survey.csi.copy(), survey.xy.copy()
    for start, stop in survey.phases():
        csi[start:stop], xy[start:stop] = survey.csi[start:stop][::-1], survey.xy[start:stop][::-1]
    return Survey(survey.path, csi, survey.human, xy, survey.calibration, survey.reference, survey.geometry)


def load_survey(path):
    path = Path(path)
    with np.load(path, allow_pickle=False) as data:
        fs = float(data["fs"]) if "fs" in data else SAMPLE_RATE
        csi = np.abs(data["csi_stream"][:, 0]).astype(np.float32)
        human = np.asarray(data["present_t"], dtype=bool)
        xy = np.asarray(data["xy_t"], dtype=np.float64)
        calibration = int(data["calibration_packets"])
        geometry = np.asarray([data[name][:2] for name in ("tx", "rx", "room")], dtype=np.float64)
    if fs != SAMPLE_RATE or csi.shape != (len(human), SUBCARRIERS) or xy.shape != (len(human), 2):
        raise ValueError(f"{path} must hold 100 packets/s, 52-subcarrier CSI with one XY per packet")
    if not HISTORY <= calibration < len(csi) or human[:calibration].any() or not human.any():
        raise ValueError(f"{path} needs an empty calibration prefix and at least one human period")
    return Survey(path, csi, human, xy, calibration, empty_reference(csi[:calibration]), geometry)


def load_sessions(path, sessions=None):
    """Read a multi-session walk file (e.g. sionna_walk.npz): session 0 is the empty room,
    every later session is one walk. Returns one survey per walking session."""
    path = Path(path)
    with np.load(path, allow_pickle=False) as data:
        if float(data["fs"]) != SAMPLE_RATE:
            raise ValueError(f"{path} must be recorded at 100 packets/s")
        csi = np.abs(data["csi_stream"][:, 0]).astype(np.float32)
        session = np.asarray(data["session_t"]).astype(int)
        human = np.asarray(data["present_t"], dtype=bool)
        xy = np.asarray(data["xy_t"], dtype=np.float64)
        geometry = np.asarray([data[name][:2] for name in ("tx", "rx", "room")], dtype=np.float64)
    if human[session == 0].any():
        raise ValueError(f"{path}: session 0 must be the empty room")
    reference = empty_reference(csi[session == 0])
    surveys = [Survey(Path(f"{path.name} session {s}"), csi[session == s], human[session == s],
                      xy[session == s], 0, reference, geometry)
               for s in np.unique(session) if s > 0 and human[session == s].any()
               and (sessions is None or s in sessions)]
    return surveys


# --------------------------------------------------------------------------- training
def error_summary(estimate, truth):
    error = np.linalg.norm(np.asarray(estimate) - np.asarray(truth), axis=1)
    return dict(count=int(len(error)), median_m=float(np.median(error)), mean_m=float(error.mean()),
                p90_m=float(np.quantile(error, 0.9)), within_1m=float((error <= 1.0).mean()))


def training_set(surveys, hop, both_directions=True):
    x, xy = [], []
    for survey in surveys:
        for walk in (survey, played_backwards(survey)) if both_directions else (survey,):
            for ends in walk.ends(hop):
                x.append(spectrogram(walk.histories(ends), walk.reference))
                xy.append(walk.xy[ends - 1])
    return np.concatenate(x), np.concatenate(xy)


def fit_member(x, xy, grid, *, sizes, epochs, weight_decay, noise, seed):
    mean = x.mean(axis=0)
    scale = np.maximum(x.std(axis=0), 1e-3)
    net, history = train_classifier(np.clip((x - mean) / scale, -8, 8), grid.gaussian(xy, TARGET_SIGMA_M),
                                    sizes=sizes, epochs=epochs, batch=128, lr=2e-3,
                                    weight_decay=weight_decay, noise=noise, seed=seed)
    return net, mean, scale, history


def survey_prior(grid, xy):
    """Where people walked in the survey, widened, plus a uniform floor for unseen cells."""
    visited = grid.gaussian(xy, 0.6).mean(axis=0)
    return 0.8 * visited + 0.2 / len(grid.cells)


def held_out_tracks(survey, networks, grid, prior, motion_sigma):
    """Localize one unseen recording frame by frame; score histories that are fully human."""
    single, tracked, truth = [], [], []
    for ends in survey.ends(HOP):
        values = spectrogram(survey.histories(ends), survey.reference)
        maps = np.mean([softmax(net.forward(np.clip((values - mean) / scale, -8, 8)))
                        for net, mean, scale in networks], axis=0)
        tracker = GridTracker(grid, prior, motion_sigma)
        path = np.array([tracker.update(m) for m in maps])
        scored = ends - ends[0] + BLOCK >= HISTORY          # same rule as the benchmark windows
        single.append((maps @ grid.cells)[scored])
        tracked.append(path[scored])
        truth.append(survey.xy[ends - 1][scored])
    return np.concatenate(single), np.concatenate(tracked), np.concatenate(truth)


def train(surveys, *, sizes=(128, 64), epochs=10, weight_decay=0.05, noise=0.5, networks_per_fold=3,
          train_hop=5, motion_sigma=MOTION_SIGMA_M, seed=0, log=print):
    """Leave-one-recording-out training. Returns (checkpoint arrays, report).

    The short schedule and strong input noise are deliberate: with a survey this small, longer
    training makes the maps over-confident and the tracker then follows wrong peaks. Both
    values were chosen from held-out errors on the development recordings.
    """
    if len(surveys) < 3:
        raise ValueError("Need at least three survey recordings to hold one out at a time")
    geometry = surveys[0].geometry
    if not all(np.allclose(s.geometry, geometry, atol=1e-6) for s in surveys):
        raise ValueError("All survey recordings must share the Tx, Rx and room geometry")
    grid = FloorGrid(geometry[2])
    directions = ("as_recorded", "played_backwards")
    members, folds = [], []
    pooled = {name: dict(single=[], tracked=[], mean_position=[], truth=[]) for name in directions}
    for index, survey in enumerate(surveys):
        rest = [s for i, s in enumerate(surveys) if i != index]
        x, xy = training_set(rest, train_hop)
        fitted = [fit_member(x, xy, grid, sizes=sizes, epochs=epochs, weight_decay=weight_decay,
                             noise=noise, seed=seed + 1000 * k + index) for k in range(networks_per_fold)]
        networks = [(net, mean, scale) for net, mean, scale, _ in fitted]
        prior = survey_prior(grid, xy)
        members += networks
        fold = dict(held_out=survey.path.name, train_windows=int(len(x)),
                    final_train_loss=float(np.mean([m[3][-1]["train_loss"] for m in fitted])))
        for name, walk in zip(directions, (survey, played_backwards(survey))):
            single, tracked, truth = held_out_tracks(walk, networks, grid, prior, motion_sigma)
            baseline = np.broadcast_to(xy.mean(axis=0), truth.shape)
            fold[name] = dict(tracked=error_summary(tracked, truth), single_frame=error_summary(single, truth),
                              mean_position_baseline=error_summary(baseline, truth))
            for key, value in (("single", single), ("tracked", tracked), ("mean_position", baseline),
                               ("truth", truth)):
                pooled[name][key].append(value)
        folds.append(fold)
        log(f"  held out {survey.path.name}: tracked median {fold['as_recorded']['tracked']['median_m']:.2f} m "
            f"(played backwards {fold['played_backwards']['tracked']['median_m']:.2f} m) | "
            f"single frame {fold['as_recorded']['single_frame']['median_m']:.2f} m | "
            f"mean-position baseline {fold['as_recorded']['mean_position_baseline']['median_m']:.2f} m")
    summary = {}
    for name in directions:
        truth = np.concatenate(pooled[name]["truth"])
        summary[name] = dict(tracked=error_summary(np.concatenate(pooled[name]["tracked"]), truth),
                             single_frame=error_summary(np.concatenate(pooled[name]["single"]), truth),
                             mean_position_baseline=error_summary(np.concatenate(pooled[name]["mean_position"]), truth))
    all_x, all_xy = training_set(surveys, train_hop)
    arrays = dict(kind=KIND, members=len(members), geometry=geometry, cell_m=grid.cell,
                  mean=np.stack([m[1] for m in members]), scale=np.stack([m[2] for m in members]),
                  prior=survey_prior(grid, all_xy), mean_position=all_xy.mean(axis=0),
                  motion_sigma_m=motion_sigma, reference=np.mean([s.reference for s in surveys], axis=0),
                  train_files=np.array([str(s.path) for s in surveys]),
                  layer_sizes=np.array(members[0][0].sizes), networks_per_fold=networks_per_fold,
                  blocks=BLOCKS, block_packets=BLOCK)
    for i, (net, _, _) in enumerate(members):
        for key, value in net.state_dict().items():
            arrays[f"member{i}__{key}"] = value
    report = dict(model="ensemble of leave-one-recording-out heatmap MLPs + grid tracker",
                  layer_sizes=members[0][0].sizes, networks=len(members), networks_per_fold=networks_per_fold,
                  parameters=sum(m[0].parameter_count for m in members),
                  grid_cells=len(grid.cells), cell_m=grid.cell, context_s=CONTEXT / SAMPLE_RATE,
                  epochs=epochs, weight_decay=weight_decay, input_noise=noise, motion_sigma_m=motion_sigma,
                  note="Every recording below was localized only by networks that never saw it, "
                       "once as recorded and once played backwards (the walk in the other direction).",
                  held_out_pooled=summary, held_out_by_recording=folds)
    return arrays, report


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--recordings", type=Path, nargs="+",
                        default=[DEFAULT_DEV / f"seed_{s}.npz" for s in (101, 103, 107, 109, 113)],
                        help="survey recordings of the room with known human positions")
    parser.add_argument("--sessions-file", type=Path,
                        help="train from one multi-session walk file instead (session 0 = empty room), "
                             "e.g. datasets/sionna_results/sionna_walk.npz")
    parser.add_argument("--train-sessions", type=int, nargs="+",
                        help="with --sessions-file: only these walking sessions are used for training")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--metrics", type=Path, default=DEFAULT_METRICS)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if len({p.resolve() for p in args.recordings}) != len(args.recordings):
        parser.error("Each recording may be listed only once")
    if args.epochs < 1:
        parser.error("epochs must be positive")
    surveys = load_sessions(args.sessions_file, args.train_sessions) if args.sessions_file else [load_survey(p) for p in args.recordings]
    print(f"Training the room localizer on {len(surveys)} survey recordings (leave one out):", flush=True)
    arrays, report = train(surveys, epochs=args.epochs, seed=args.seed)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out, **arrays)
    args.metrics.parent.mkdir(parents=True, exist_ok=True)
    args.metrics.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    for label, key in (("Held-out total", "as_recorded"), ("Played backwards", "played_backwards")):
        pooled = report["held_out_pooled"][key]
        print(f"{label}: tracked median {pooled['tracked']['median_m']:.2f} m (p90 {pooled['tracked']['p90_m']:.2f} m) | "
              f"single frame {pooled['single_frame']['median_m']:.2f} m | "
              f"mean-position baseline {pooled['mean_position_baseline']['median_m']:.2f} m")
    print(f"Saved {args.out} ({report['networks']} networks, {report['parameters']} weights) and {args.metrics}")


if __name__ == "__main__":
    main()
