"""Train a physics-constrained presence classifier on Sionna or measured 3DO."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from models.csi_datasets import find_sequences, official_split
from models.train_physics_3do import prepare, read_sequence, sigmoid, threshold_for
from models.train_physics_csi import empty_reference, features, load_recording, split_recording


def physics_score(amplitude, reference):
    """Score raw amplitude windows [N, antennas, 52, packets]."""
    return np.concatenate([features(amplitude[i:i + 128], reference)[1]
                           for i in range(0, len(amplitude), 128)])


def fit(scores, labels, val_scores, val_labels, reference):
    """Fit a positive logistic slope and intercept with balanced log loss."""
    if not labels.any() or labels.all():
        raise ValueError("Training requires both occupied and empty windows")
    center = float(scores.mean())
    scale = max(float(scores.std()), 1e-8)
    x = np.column_stack([(scores - center) / scale, np.ones(len(scores))])
    weights = np.where(labels, 0.5 / labels.sum(), 0.5 / (~labels).sum())
    parameters = np.array([1., 0.])
    # The logistic loss is convex in alpha and beta. This step size bounds
    # the gradient's Lipschitz constant using the weighted design matrix.
    ridge = 1e-3
    step = 1 / (0.25 * np.sum(weights[:, None] * x**2) + ridge)
    for _ in range(2000):
        gradient = x.T @ (weights * (sigmoid(x @ parameters) - labels))
        gradient[0] += ridge * parameters[0]
        parameters -= step * gradient
        parameters[0] = max(parameters[0], 1e-6)
    return dict(alpha=parameters[0], beta=parameters[1], center=center, scale=scale,
                score_threshold=threshold_for(val_labels, val_scores), reference=reference)


def predict(model, amplitude, reference=None):
    """Return learned presence probabilities and calibrated decisions."""
    reference = model["reference"] if reference is None else reference
    if amplitude.shape[1:3] != reference.shape:
        raise ValueError("Window antenna and subcarrier axes must match the calibration")
    score = physics_score(amplitude, reference)
    probability = sigmoid(model["alpha"] * (score - model["center"]) / model["scale"] + model["beta"])
    return probability, score >= model["score_threshold"]


def report(name, model, scores, labels):
    predicted = scores >= model["score_threshold"]
    print(f"{name}: {len(labels):,} windows, recall {predicted[labels].mean():.1%}, "
          f"false alarms {predicted[~labels].mean():.1%}")


def save_model(path, model):
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **model)
    print(f"Saved {path} | alpha {model['alpha']:.4f}, beta {model['beta']:.4f}, "
          f"physics cutoff {model['score_threshold']:.6g}")


def fit_sionna(data, transfer, out):
    source = load_recording(data)
    train, val, test = split_recording(source, seed=0)
    y = source.present
    reference = empty_reference(source.amplitude[train[~y[train]]])
    scores = physics_score(source.amplitude, reference)
    model = fit(scores[train], y[train], scores[val], y[val], reference)
    save_model(out, model)
    report("Held-out source", model, scores[test], y[test])
    if transfer:
        target = load_recording(transfer)
        if target.sessions is None:
            raise ValueError("Transfer requires an independent empty-room session")
        y = target.present
        calibration = ~np.isin(target.sessions, np.unique(target.sessions[y]))
        reference_target = empty_reference(target.amplitude[calibration])
        windows, labels = target.amplitude[~calibration], y[~calibration]
        report("Transfer with source reference", model, physics_score(windows, reference), labels)
        report("Transfer with target empty reference", model, physics_score(windows, reference_target), labels)


def fit_3do(data, out):
    groups = official_split(find_sequences(data))

    def calibration(group):
        empty = next(s for s in group if s.kind == "b" and s.idx == 1)
        amplitude, labels, _ = read_sequence(empty)
        reference = empty_reference(amplitude[~labels].T[None, None])
        return empty, reference

    def score_windows(windows, reference):
        return physics_score(windows.transpose(0, 2, 1)[:, None], reference)

    def extract(group, stride, reference):
        scores, labels, _, _ = prepare(group, 200, stride, reference, feature_fn=score_windows)
        return scores, labels

    _, reference = calibration(groups["train"])
    train_scores, train_labels = extract(groups["train"], 50, reference)
    val_scores, val_labels = extract(groups["val"], 100, reference)
    model = fit(train_scores, train_labels, val_scores, val_labels, reference)
    save_model(out, model)
    report("3DO day 1", model, *extract(groups["test_d1"], 100, reference))
    for day in (2, 3):
        group = groups[f"test_d{day}"]
        empty, day_reference = calibration(group)
        test = [seq for seq in group if seq.name != empty.name]
        report(f"3DO day {day}, with day-1 reference", model, *extract(test, 100, reference))
        report(f"3DO day {day}, with same-day empty reference", model, *extract(test, 100, day_reference))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--domain", choices=("3do", "sionna"), required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--transfer", type=Path, help="Sionna walking dataset with an empty calibration session")
    args = parser.parse_args()
    out = args.out or Path(f"slam_out/physics_presence_{args.domain}.npz")
    if args.domain == "sionna":
        fit_sionna(args.data, args.transfer, out)
    elif args.transfer:
        parser.error("--transfer is for Sionna; 3DO uses its day-2/3 splits")
    else:
        fit_3do(args.data, out)


if __name__ == "__main__":
    main()
