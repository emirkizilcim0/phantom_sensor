"""Train a joint presence detector and XY localizer from measured 3DO CSI."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from models.csi_datasets import _read_csv_columns, complex_cache_name, find_sequences, official_split, parse_csi_strings


def read_sequence(sequence):
    directory = Path(sequence.path)
    cache = directory / complex_cache_name()            # per CSI byte layout (models/csi_datasets.py)
    columns = ["class", "x", "y"]
    if not cache.exists():
        columns.append("data")
    table = _read_csv_columns(directory / "csiposreg.csv", columns)
    csi = np.load(cache) if cache.exists() else parse_csi_strings(table["data"])
    if not cache.exists() and "data" in table:          # save the parsed sequence for next time
        np.save(cache, csi)
    if cache.exists() and len(csi) != len(table["class"]):
        # A stale cache can shift the labels for every packet after a dropped row.
        table = _read_csv_columns(directory / "csiposreg.csv", ["class", "x", "y", "data"])
        csi = parse_csi_strings(table["data"])
    xy = np.column_stack([table["x"], table["y"]]).astype(np.float32)
    present = table["class"].astype(int) > 0
    if len(csi) != len(xy) or csi.ndim != 2 or csi.shape[1] != 52:
        raise ValueError(f"{sequence.name}: expected one 52-subcarrier CSI packet per label")
    return np.abs(csi).astype(np.float32), present, xy


def empty_reference(packets):
    if len(packets) == 0:
        raise ValueError("Empty-room calibration requires CSI packets")
    amplitude = np.sqrt(np.mean(np.asarray(packets, np.float32) ** 2, axis=0))
    if not np.isfinite(amplitude).all() or amplitude.mean() <= 0:
        raise ValueError("Invalid empty-room CSI")
    return np.maximum(amplitude, 0.01 * amplitude.mean())


def physics_features(windows, reference):
    """[windows, packets, 52] to linear, quadratic, and dynamics terms."""
    r = windows / reference - 1
    linear = 2 * r.mean(axis=1)
    quadratic = (r**2).mean(axis=1)
    # Relative spectral shape cancels a common multiplicative packet gain.
    gain = windows.mean(axis=2, keepdims=True)
    shape = windows / np.maximum(gain, 1e-6)
    blocks = shape.shape[1] // 10
    slow = shape[:, -10 * blocks:].reshape(len(windows), blocks, 10, 52).mean(axis=2)
    reference_shape = reference / reference.mean()
    dynamics = np.concatenate([shape.mean(1) - reference_shape, shape.std(1), slow.std(1)], axis=1)
    return np.concatenate([linear, quadratic, dynamics], axis=1)


def prepare(sequences, window, stride, reference, feature_fn=physics_features):
    xs, present, xy, kinds = [], [], [], []
    for sequence in sequences:
        amplitude, labels, positions = read_sequence(sequence)
        ends = np.arange(window - 1, len(amplitude), stride)
        offsets = np.arange(1 - window, 1)
        for block in range(0, len(ends), 128):
            end = ends[block:block + 128]
            xs.append(feature_fn(amplitude[end[:, None] + offsets], reference))
        present.append(labels[ends])
        xy.append(positions[ends])
        kinds.extend([sequence.kind] * len(ends))
    if not xs:
        raise ValueError("No windows available for a dataset split")
    return np.concatenate(xs), np.concatenate(present), np.concatenate(xy), np.asarray(kinds)


def sigmoid(x):
    return 1 / (1 + np.exp(-np.clip(x, -40, 40)))


def forward(x, parameters):
    alpha, beta, gamma, bias, output, output_bias = parameters
    hidden = np.tanh(x[:, :52] @ alpha + x[:, 52:104] @ beta + x[:, 104:] @ gamma + bias)
    return hidden, hidden @ output + output_bias


def power_score(features):
    relative_power = features[:, :52] + features[:, 52:104]
    return np.sqrt(np.mean(relative_power**2, axis=1))


def threshold_for(y, scores):
    if not y.any() or y.all():
        raise ValueError("Threshold calibration needs occupied and empty windows")
    order = np.argsort(-scores, kind="stable")
    labels = y[order]
    scores = scores[order]
    ends = np.r_[np.flatnonzero(scores[:-1] != scores[1:]), len(scores) - 1]
    objective = labels.cumsum()[ends] / y.sum() - (~labels).cumsum()[ends] / (~y).sum()
    return float(scores[ends[objective.argmax()]]) if objective.max() > 0 else float(np.inf)


def fit(train, validation, reference, epochs, seed, window, position_scale):
    x, present, xy, _ = train
    xy = xy * position_scale
    sv, yv, xyv, _ = validation
    xyv = xyv * position_scale
    rng = np.random.default_rng(seed)
    mean, scale = x.mean(0), np.maximum(x.std(0), 1e-5)
    x = np.clip((x - mean) / scale, -8, 8)
    sv = np.clip((sv - mean) / scale, -8, 8)
    has_xy = present & np.isfinite(xy).all(1)
    val_has_xy = yv & np.isfinite(xyv).all(1)
    if not present.any() or present.all() or not yv.any() or yv.all():
        raise ValueError("Train and validation splits need both presence classes")
    if not has_xy.any() or not val_has_xy.any():
        raise ValueError("Train and validation splits need occupied windows with valid XY")
    center = xy[has_xy].mean(0)
    xy_scale = np.maximum(xy[has_xy].std(0), 0.1)
    target = (xy - center) / xy_scale

    width = 64
    weights = [rng.normal(0, 1 / np.sqrt(x.shape[1]), (n, width)).astype(np.float32)
               for n in (52, 52, x.shape[1] - 104)]
    parameters = [*weights, np.zeros(width, np.float32),
                  rng.normal(0, 1 / np.sqrt(width), (width, 3)).astype(np.float32),
                  np.zeros(3, np.float32)]
    first = [np.zeros_like(p) for p in parameters]
    second = [np.zeros_like(p) for p in parameters]
    occupancy_weight = np.where(present, 0.5 / present.mean(), 0.5 / (~present).mean())
    step, best_loss = 0, np.inf
    for epoch in range(1, epochs + 1):
        order = rng.permutation(len(x))
        for start in range(0, len(x), 128):
            i = order[start:start + 128]
            batch = x[i]
            hidden, out = forward(batch, parameters)
            valid = has_xy[i]
            grad = np.zeros_like(out)
            grad[:, 0] = (sigmoid(out[:, 0]) - present[i]) * occupancy_weight[i] / len(i)
            grad[valid, 1:] = np.clip(out[valid, 1:] - target[i[valid]], -1, 1) / max(valid.sum(), 1)
            dh = (grad @ parameters[-2].T) * (1 - hidden**2)
            gradients = [batch[:, :52].T @ dh, batch[:, 52:104].T @ dh, batch[:, 104:].T @ dh,
                         dh.sum(0), hidden.T @ grad, grad.sum(0)]
            step += 1
            for p, m, v, g in zip(parameters, first, second, gradients):
                m *= 0.9
                m += 0.1 * g
                v *= 0.999
                v += 0.001 * g**2
                p -= 0.001 * (m / (1 - 0.9**step)) / (np.sqrt(v / (1 - 0.999**step)) + 1e-8)

        _, val = forward(sv, parameters)
        bce = np.logaddexp(0, val[:, 0]) - yv * val[:, 0]
        residual = val[val_has_xy, 1:] - (xyv[val_has_xy] - center) / xy_scale
        abs_error = np.abs(residual)
        huber = np.where(abs_error <= 1, 0.5 * residual**2, abs_error - 0.5)
        loss = 0.5 * (bce[yv].mean() + bce[~yv].mean()) + huber.sum(axis=1).mean()
        if loss < best_loss:
            best_loss, best_epoch = loss, epoch
            best = [p.copy() for p in parameters]

    _, val = forward(sv, best)
    print(f"Selected epoch {best_epoch}/{epochs}; validation loss {best_loss:.3f}")
    model = dict(zip(("alpha", "beta", "gamma", "bias", "output", "output_bias"), best))
    return dict(model, mean=mean, scale=scale, center=center, xy_scale=xy_scale, reference=reference,
                threshold=threshold_for(yv, sigmoid(val[:, 0])),
                power_threshold=threshold_for(yv, power_score(validation[0])),
                window=window, position_scale=position_scale)


def predict_features(model, features):
    names = ("alpha", "beta", "gamma", "bias", "output", "output_bias")
    x = np.clip((features - model["mean"]) / model["scale"], -8, 8)
    _, result = forward(x, [model[name] for name in names])
    score = sigmoid(result[:, 0])
    return score, score >= model["threshold"], result[:, 1:] * model["xy_scale"] + model["center"]


def predict_windows(model, windows, reference=None):
    """Predict from raw 3DO-format magnitudes [N, window, 52]. XY is in metres."""
    windows = np.asarray(windows, np.float32)
    if windows.ndim != 3 or windows.shape[1:] != (int(model["window"]), 52):
        raise ValueError("Expected [N, checkpoint window length, 52] magnitude windows")
    ref = model["reference"] if reference is None else reference
    return predict_features(model, physics_features(windows, ref))


def report(name, model, dataset):
    features, present, xy, kinds = dataset
    xy = xy * model["position_scale"]
    _, predicted, positions = predict_features(model, features)
    valid = present & np.isfinite(xy).all(1)
    error = np.linalg.norm(positions[valid] - xy[valid], axis=1)
    baseline = np.linalg.norm(model["center"] - xy[valid], axis=1)
    print(f"{name} ({len(present):,} windows): recall {predicted[present].mean():.1%}, "
          f"false alarm {predicted[~present].mean():.1%}, "
          f"XY median {np.median(error):.2f} m / p90 {np.quantile(error, 0.9):.2f} m "
          f"(training-mean baseline {np.median(baseline):.2f} m)")
    direct = power_score(features) >= model["power_threshold"]
    print(f"  direct power baseline: recall {direct[present].mean():.1%}, "
          f"false alarm {direct[~present].mean():.1%}")
    for kind, label in zip("wsl", ("walking", "sitting", "lying")):
        mask = present & (kinds == kind)
        if mask.any():
            print(f"  {label}: recall {predicted[mask].mean():.1%} ({mask.sum():,} occupied)")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, help="3DO directory containing d1, d2 and d3")
    parser.add_argument("--out", type=Path, default=Path("slam_out/physics_3do.npz"))
    parser.add_argument("--window", type=int, default=200)
    parser.add_argument("--stride", type=int, default=50)
    parser.add_argument("--eval-stride", type=int, default=100)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--compare-day-calibration", action="store_true",
                        help="Compare references on identical day-2/3 windows, reserving b1 for calibration")
    parser.add_argument("--pos-scale", type=float, default=1.0, help="coordinate units to metres")
    args = parser.parse_args()
    if min(args.stride, args.eval_stride, args.epochs) < 1 or args.window < 20 or args.pos_scale <= 0:
        parser.error("Use positive strides, epochs and position scale, and a window of at least 20 packets")
    groups = official_split(find_sequences(args.data))
    if any(not group for group in groups.values()):
        parser.error("The official split needs recordings for training, validation and all three test days")
    calibration = next((s for s in groups["train"] if s.kind == "b"), None)
    if calibration is None:
        parser.error("The day-1 training background recording d1/b1 is required")
    amplitude, occupied, _ = read_sequence(calibration)
    reference = empty_reference(amplitude[~occupied])
    train = prepare(groups["train"], args.window, args.stride, reference)
    val = prepare(groups["val"], args.window, args.eval_stride, reference)
    model = fit(train, val, reference, args.epochs, args.seed, args.window, args.pos_scale)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out, **model)
    print(f"Saved {args.out}")
    with np.load(args.out) as checkpoint:
        model = dict(checkpoint)
    print(f"Frozen validation threshold {float(model['threshold']):.3f}; "
          f"alpha/beta norms {np.linalg.norm(model['alpha']):.3f}/{np.linalg.norm(model['beta']):.3f}")
    for name in ("test_d1", "test_d2", "test_d3"):
        report(name, model, prepare(groups[name], args.window, args.eval_stride, reference))
        if args.compare_day_calibration and name in ("test_d2", "test_d3"):
            empty = next(s for s in groups[name] if s.kind == "b" and s.idx == 1)
            packets, labels, _ = read_sequence(empty)
            day_reference = empty_reference(packets[~labels])
            remaining = [s for s in groups[name] if s.name != empty.name]
            report(f"{name} matched, day-1 reference", model,
                   prepare(remaining, args.window, args.eval_stride, reference))
            report(f"{name} matched, same-day reference", model,
                   prepare(remaining, args.window, args.eval_stride, day_reference))


if __name__ == "__main__":
    main()
