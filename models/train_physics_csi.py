"""Train and evaluate a CSI detector/localizer using the bistatic channel model.

Run from the repository root with python -m models.train_physics_csi.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass
class Recording:
    amplitude: np.ndarray  # [window, antenna, subcarrier, packet]
    present: np.ndarray
    xy: np.ndarray
    link: np.ndarray  # [Tx/Rx, x/y], metres
    sessions: np.ndarray | None = None


def load_recording(path: Path, window: int = 200, hop: int = 50) -> Recording:
    with np.load(path) as data:
        link = np.stack([data["tx"], data["rx"]]).astype(float)[:, :2]
        if "csi_stream" not in data:
            amplitude = np.abs(data["csi"])
            if amplitude.shape[2] != 52:
                amplitude = amplitude.swapaxes(-1, -2)
            return Recording(amplitude, data["presence"].astype(bool), data["xy"], link)

        stream = np.abs(data["csi_stream"])
        sessions, present, xy = data["session_t"], data["present_t"].astype(bool), data["xy_t"]
    windows, labels, positions, groups = [], [], [], []
    boundaries = np.flatnonzero(np.diff(sessions)) + 1
    for start, stop in zip(np.r_[0, boundaries], np.r_[boundaries, len(sessions)]):
        for end in range(start + window, stop + 1, hop):
            label = present[end - 1]
            if np.all(present[end - window:end] == label):
                windows.append(stream[end - window:end].transpose(1, 2, 0))
                labels.append(label)
                positions.append(xy[end - 1])
                groups.append(sessions[start])
    return Recording(np.stack(windows), np.asarray(labels), np.asarray(positions), link, np.asarray(groups))


def split_recording(recording: Recording, seed: int) -> tuple[np.ndarray, ...]:
    """Keep overlapping windows and nearby snapshot positions within one split."""
    rng = np.random.default_rng(seed)
    present = recording.present
    if recording.sessions is not None:
        sessions = recording.sessions
        occupied_sessions = np.unique(sessions[present])
        if len(occupied_sessions) < 3:
            raise ValueError("Training requires at least three occupied sessions")
        train, val, test = np.split(rng.permutation(occupied_sessions), [-2, -1])
        train = np.r_[train, np.setdiff1d(sessions, occupied_sessions)]
        return tuple(np.flatnonzero(np.isin(sessions, group)) for group in (train, val, test))

    occupied = np.flatnonzero(present)
    tiles = np.floor(recording.xy[occupied] / 0.5).astype(int)
    _, group = np.unique(tiles, axis=0, return_inverse=True)
    group = group.ravel()
    tiles = rng.permutation(group.max() + 1)
    empty = rng.permutation(np.flatnonzero(~present))
    tiles = np.split(tiles, [int(0.6 * len(tiles)), int(0.8 * len(tiles))])
    empty = np.split(empty, [int(0.6 * len(empty)), int(0.8 * len(empty))])
    return tuple(np.r_[occupied[np.isin(group, g)], e] for g, e in zip(tiles, empty))


def empty_reference(amplitude: np.ndarray) -> np.ndarray:
    """Mean empty-room power per antenna/subcarrier."""
    if len(amplitude) == 0:
        raise ValueError("An empty-room calibration recording is required")
    return np.square(amplitude).mean(axis=(0, 3))


def features(amplitude: np.ndarray, reference: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Features derived from normalized |H_empty + H_human|^2."""
    power = np.square(amplitude)
    normalized = power / np.maximum(reference, 0.01 * reference.mean())[..., None]
    delta = normalized.mean(axis=-1) - 1
    temporal = normalized.std(axis=-1)
    # High-frequency packet noise also contributes to variance. Averaging blocks
    # of 10 packets exposes slower changes, including motion and shadowing.
    block = 10
    count = normalized.shape[-1] // block
    if count < 2:
        raise ValueError("At least 20 CSI packets are required per window")
    slow = normalized[..., -count * block:].reshape(*delta.shape, count, block).mean(axis=-1).std(axis=-1)
    score = np.sqrt(np.mean(delta**2 + slow**2, axis=(1, 2)))
    x = np.concatenate([part.reshape(len(delta), -1) for part in (delta, temporal, slow)], axis=1)
    return x.astype(float), score


def link_basis(link: np.ndarray) -> tuple[np.ndarray, float, np.ndarray]:
    axis = link[1] - link[0]
    half = np.linalg.norm(axis) / 2
    if half == 0:
        raise ValueError("Tx and Rx must occupy distinct positions")
    axis /= 2 * half
    return link.mean(axis=0), half, np.array([axis, [-axis[1], axis[0]]])


def link_coordinates(xy: np.ndarray, link: np.ndarray, inverse: bool = False) -> np.ndarray:
    """Convert between XY and (axial position, signed sqrt(excess path))."""
    midpoint, half, basis = link_basis(link)
    if inverse:
        along, signed_root = xy.T
        # Along-link coordinate, half the link length, and semi-major axis
        # all use the same units (metres).
        major = np.maximum(half + signed_root**2 / 2, np.abs(along))
        across = np.sign(signed_root) * np.sqrt(
            np.maximum(major**2 - half**2, 0) * np.maximum(1 - (along / major)**2, 0)
        )
        return np.column_stack([along, across]) @ basis + midpoint
    along, across = ((xy - midpoint) @ basis.T).T
    length = np.linalg.norm(xy - link[0], axis=1) + np.linalg.norm(xy - link[1], axis=1)
    return np.column_stack([along, np.sign(across) * np.sqrt(np.maximum(length - 2 * half, 0))])


def kernel(x: np.ndarray, y: np.ndarray, bandwidth: float) -> np.ndarray:
    distance2 = (x*x).sum(1)[:, None] + (y*y).sum(1)[None, :] - 2 * x @ y.T
    return np.exp(-np.maximum(distance2, 0) / bandwidth)


def decision_threshold(labels: np.ndarray, scores: np.ndarray) -> float:
    """Maximize validation balanced accuracy, breaking ties by fewer false alarms."""
    thresholds = np.r_[np.inf, np.unique(scores)[::-1]]
    hits = scores[None, :] >= thresholds[:, None]
    objective = hits[:, labels].mean(1) - hits[:, ~labels].mean(1)
    return float(thresholds[objective.argmax()])


@dataclass
class PhysicsCSI:
    mean: np.ndarray
    scale: np.ndarray
    support: np.ndarray
    bandwidth: float
    detector: np.ndarray
    localization: np.ndarray
    thresholds: np.ndarray
    reference: np.ndarray
    link: np.ndarray

    def predict(self, amplitude: np.ndarray, reference=None, link=None) -> dict:
        """Predict from raw magnitude windows; overrides require known scene calibration/geometry."""
        reference = self.reference if reference is None else reference
        link = self.link if link is None else link
        x, analytic = features(amplitude, reference)
        k = kernel((x - self.mean) / self.scale, self.support, self.bandwidth)
        score = k @ self.detector
        coordinates = k @ self.localization
        midpoint, _, basis = link_basis(link)
        return {
            "analytic_score": analytic,
            "analytic_present": analytic >= self.thresholds[0],
            "presence_score": score,
            "present": score >= self.thresholds[1],
            "xy": link_coordinates(coordinates[:, :2], link, inverse=True),
            "cartesian_xy": coordinates[:, 2:] @ basis + midpoint,
        }

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, **vars(self))

    @classmethod
    def load(cls, path: Path) -> PhysicsCSI:
        with np.load(path) as data:
            return cls(**{key: data[key] for key in data.files})


def fit(recording: Recording, splits: tuple[np.ndarray, ...]) -> PhysicsCSI:
    train, val, _ = splits
    y = recording.present
    if any(np.unique(y[idx]).size != 2 for idx in splits):
        raise ValueError("Each split needs both empty and occupied windows")
    reference = empty_reference(recording.amplitude[train[~y[train]]])
    train_x, _ = features(recording.amplitude[train], reference)
    val_x, val_analytic = features(recording.amplitude[val], reference)
    mean = train_x.mean(axis=0)
    scale = np.maximum(train_x.std(axis=0), 1e-3)
    train_x, val_x = (train_x - mean) / scale, (val_x - mean) / scale
    bandwidth = float(2 * train_x.shape[1])
    gram = kernel(train_x, train_x, bandwidth)
    val_gram = kernel(val_x, train_x, bandwidth)

    positive = y[train]
    pos_xy = recording.xy[train[positive]]
    midpoint, _, basis = link_basis(recording.link)
    local_xy = (pos_xy - midpoint) @ basis.T
    targets = np.column_stack([link_coordinates(pos_xy, recording.link), local_xy])
    loc_gram = gram[np.ix_(positive, positive)]
    best_det, best_loc = -np.inf, np.inf
    for ridge in (0.001, 0.01, 0.1, 1.0):
        det_weights = np.linalg.solve(gram + ridge * np.eye(len(train)), positive)
        val_scores = val_gram @ det_weights
        threshold = decision_threshold(y[val], val_scores)
        predicted = val_scores >= threshold
        quality = predicted[y[val]].mean() - predicted[~y[val]].mean()
        if quality > best_det:
            best_det, detector, det_threshold = quality, det_weights, threshold

        weights = np.linalg.solve(loc_gram + ridge * np.eye(len(targets)), targets)
        decoded = link_coordinates((val_gram[:, positive] @ weights)[:, :2], recording.link, inverse=True)
        error = np.median(np.linalg.norm(decoded[y[val]] - recording.xy[val[y[val]]], axis=1))
        if error < best_loc:
            best_loc = error
            localization = np.zeros((len(train), targets.shape[1]))
            localization[positive] = weights

    return PhysicsCSI(mean, scale, train_x, bandwidth, detector, localization,
                      np.array([decision_threshold(y[val], val_analytic), det_threshold]), reference, recording.link)


def report(name: str, model: PhysicsCSI, recording: Recording, idx: np.ndarray, reference=None) -> None:
    y = recording.present[idx]
    result = model.predict(recording.amplitude[idx], reference, recording.link)
    print(f"{name} | {len(y)} windows ({y.sum()} occupied)")
    for key, threshold in zip(("analytic_score", "presence_score"), model.thresholds):
        score = result[key]
        predicted = score >= threshold
        differences = score[y, None] - score[None, ~y]
        auc = (differences > 0).mean() + 0.5 * (differences == 0).mean()
        print(f"  {key}: AUC {auc:.3f}, recall {predicted[y].mean():.3f}, "
              f"false alarm {predicted[~y].mean():.3f}")
    for key in ("xy", "cartesian_xy"):
        error = np.linalg.norm(result[key][y] - recording.xy[idx[y]], axis=1)
        hits = result["present"][y]
        detected = f"{np.median(error[hits]):.3f} m" if hits.any() else "n/a"
        print(f"  {key}: median {np.median(error):.3f} m, p90 {np.quantile(error, 0.9):.3f} m, "
              f"detected-only median {detected}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path,
                        default=Path("datasets/sionna_results/synthetic_csi_dataset.npz"))
    parser.add_argument("--transfer", type=Path, help="Stream dataset with an independent empty calibration session")
    parser.add_argument("--out", type=Path, default=Path("slam_out/physics_csi.npz"))
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    source = load_recording(args.train)
    splits = split_recording(source, args.seed)
    model = fit(source, splits)
    model.save(args.out)
    model = PhysicsCSI.load(args.out)
    print(f"Saved {args.out}")
    report("Held-out source", model, source, splits[2])
    train, _, test = splits
    center = source.xy[train[source.present[train]]].mean(axis=0)
    error = np.linalg.norm(source.xy[test[source.present[test]]] - center, axis=1)
    print(f"  training-mean position: median {np.median(error):.3f} m, p90 {np.quantile(error, 0.9):.3f} m")

    if args.transfer is not None:
        target = load_recording(args.transfer)
        if target.sessions is None:
            parser.error("--transfer requires session IDs for independent empty-room calibration")
        calibration = ~np.isin(target.sessions, np.unique(target.sessions[target.present]))
        test = np.flatnonzero(~calibration)
        report("Transfer with source reference", model, target, test)
        reference = empty_reference(target.amplitude[calibration])
        report("Transfer with target empty reference", model, target, test, reference)


if __name__ == "__main__":
    main()
