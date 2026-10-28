"""
test_localization.py: Standalone test for localization_3do.pt using the 3DO dataset.
Bypasses SLAM entirely. Just CSV -> CSI -> Model -> (x, y) plot.

Works with checkpoints produced by train_localization.py:
  - uses the presence threshold chosen during training (cfg['threshold'])
  - if the checkpoint has no empty-room baseline (cfg['bg_train'] / cfg['bg_by_day']),
    derives it from '<root>/d<day>/b1' using the same CALIB_SECONDS window that
    train_localization.split_recordings() uses.

Usage:
    python test_localization.py --ckpt localization_3do.pt \
        --csv "D:\\...\\3DO\\d2\\w1\\csiposreg.csv"
"""

import argparse
import csv
from pathlib import Path

import numpy as np
import torch
import matplotlib.pyplot as plt

from train_localization import (
    CsiLocalizer, Frame, csi_features, parse_packet, decode, load_calibration,
)


def load_3do_csv(path, max_rows=3000):
    """Reads the 3DO CSV and extracts amplitude [N, 52] and ground-truth (x, y)."""
    print(f"Loading {path}...")
    csi_strings, xyz, cls = [], [], []
    with open(path, "r") as f:
        reader = csv.DictReader(f)
        for i, row in enumerate(reader):
            if i >= max_rows:
                break
            csi_strings.append(row["data"])
            xyz.append([float(row["x"]), float(row["y"])])
            cls.append(int(row["class"]))

    amp = np.stack([
        parse_packet(np.array(str(s).strip()[1:-1].split(","), dtype=np.float32))
        for s in csi_strings
    ])
    return amp, np.array(xyz, dtype=np.float64), np.array(cls, dtype=np.int64)


def _to_numpy(b):
    return b.cpu().numpy().astype(np.float32) if hasattr(b, "cpu") else np.asarray(b, np.float32)


def resolve_bg(cfg, csv_path):
    """Return the empty-room baseline [52] used by csi_features().

    Priority:
      1. cfg['bg_train']   explicit single baseline (older formats)
      2. cfg['bg_by_day']  per-day dict, written by newer train_localization.py
      3. derive from '<root>/d<day>/b1' using the same CALIB_SECONDS window
         that train_localization.split_recordings() uses.
    """
    # 1. explicit single baseline
    if "bg_train" in cfg:
        print("[bg] using cfg['bg_train'] from checkpoint")
        return _to_numpy(cfg["bg_train"])

    # Locate <root>, <day> from the CSV path: <root>/d<day>/<rec>/csiposreg.csv
    csv_path = Path(csv_path).resolve()
    day_dir = csv_path.parent.parent
    day = int(day_dir.name[1:]) if (day_dir.name.startswith("d")
                                    and day_dir.name[1:].isdigit()) else None
    root = day_dir.parent

    # 2. per-day baseline from checkpoint
    if "bg_by_day" in cfg and isinstance(cfg["bg_by_day"], dict) and day is not None:
        for k, v in cfg["bg_by_day"].items():
            if int(k) == day:
                print(f"[bg] using cfg['bg_by_day'][{day}] from checkpoint")
                return _to_numpy(v)

    # 3. derive from <root>/d<day>/b1
    if day is not None and (root / f"d{day}" / "b1").is_dir():
        print(f"[bg] not in checkpoint -> deriving from {root / f'd{day}' / 'b1'}")
        return load_calibration(str(root), day=day)

    raise ValueError(
        "No empty-room baseline available.\n"
        "  - the checkpoint has neither 'bg_train' nor 'bg_by_day', and\n"
        f"  - '{root / f'd{day}' / 'b1' if day is not None else '<root>/d<day>/b1'}' was not found.\n"
        "Pass --csv pointing at '<root>/d<day>/<rec>/csiposreg.csv' so the baseline "
        "can be derived from '<root>/d<day>/b1', or re-train with a train_localization.py "
        "that stores 'bg_by_day' in the checkpoint."
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", default="localization_3do.pt", help="Path to trained model")
    parser.add_argument("--csv", required=True, help="Path to a 3DO csiposreg.csv file")
    parser.add_argument("--out", default="localization_test.png")
    parser.add_argument("--max-rows", type=int, default=3000,
                        help="Cap on CSV rows read (the file can be large)")
    parser.add_argument("--stride", type=int, default=25, help="Window stride in packets")
    parser.add_argument("--threshold", type=float, default=None,
                        help="Override the presence threshold (default: cfg['threshold'])")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 1. Load model configuration
    print(f"Loading model {args.ckpt}...")
    ck = torch.load(args.ckpt, map_location=device)
    cfg = ck["config"]

    frame = Frame.from_dict(cfg["frame"])
    window = int(cfg["window"])
    pos_scale = float(cfg["pos_scale"])
    threshold = float(args.threshold if args.threshold is not None
                      else cfg.get("threshold", 0.5))
    print(f"[cfg] grid={frame.grid}, window={window}, pos_scale={pos_scale}, "
          f"threshold={threshold:.2f}")

    # Baseline for csi_features(): from checkpoint if present, else derived from d<day>/b1
    bg = resolve_bg(cfg, args.csv)
    print(f"[bg] mean={bg.mean():.1f}, min={bg.min():.1f}, max={bg.max():.1f}")

    model = CsiLocalizer(frame.grid).to(device)
    model.load_state_dict(ck["model"])
    model.eval()

    # 2. Load data
    amp, gt_xy, cls = load_3do_csv(args.csv, max_rows=args.max_rows)
    gt_xy_scaled = gt_xy * pos_scale
    print(f"[data] {len(amp)} packets, "
          f"{int((cls > 0).sum())} with a person, "
          f"gt XY span {np.ptp(gt_xy_scaled, axis=0).round(2).tolist()} m")

    if len(amp) < window:
        raise ValueError(f"CSV has only {len(amp)} packets; need >= window={window}")

    # 3. Slide window and predict
    print(f"Running inference (window={window}, stride={args.stride})...")
    pred_x, pred_y = [], []
    gt_x_aligned, gt_y_aligned = [], []
    prob_list, heatmaps = [], []

    with torch.no_grad():
        for i in range(0, len(amp) - window, args.stride):
            win = amp[i:i + window]
            x = csi_features(win, bg)                          # [2, 52, T]
            x_tensor = torch.from_numpy(x).unsqueeze(0).to(device)

            logits, pres = model(x_tensor)
            prob = torch.sigmoid(pres)[0].item()
            xy_hat = decode(logits, frame)[0]

            heat_prob = (torch.softmax(logits.flatten(1), dim=1)
                         .view(frame.grid, frame.grid).cpu().numpy())
            heatmaps.append(heat_prob)
            prob_list.append(prob)

            if prob > threshold:
                pred_x.append(xy_hat[0])
                pred_y.append(xy_hat[1])
            else:
                pred_x.append(np.nan)
                pred_y.append(np.nan)

            # Ground truth: mean position over the window (matches the training label)
            gt_x_aligned.append(float(gt_xy_scaled[i:i + window, 0].mean()))
            gt_y_aligned.append(float(gt_xy_scaled[i:i + window, 1].mean()))

    prob_list = np.asarray(prob_list)
    print(f"[infer] {len(pred_x)} windows, "
          f"{int((prob_list >= threshold).sum())} above threshold "
          f"(mean p={prob_list.mean():.2f}, max p={prob_list.max():.2f})")

    # 4. Plot results
    print("Plotting...")
    fig, axs = plt.subplots(1, 2, figsize=(14, 6))

    xs, ys = frame.centres()
    extent = [xs.min(), xs.max(), ys.min(), ys.max()]

    # Left: heatmap for the window with the highest presence probability
    if heatmaps:
        best_idx = int(np.argmax(prob_list))
        im = axs[0].imshow(heatmaps[best_idx], origin="lower", extent=extent,
                           cmap="hot", vmin=0, vmax=heatmaps[best_idx].max())
        axs[0].set_title(f"Model Heatmap (p={prob_list[best_idx]:.2f})")
        axs[0].set_xlabel("X (m)")
        axs[0].set_ylabel("Y (m)")
        fig.colorbar(im, ax=axs[0])
    else:
        axs[0].set_title("Model Heatmap (no windows)")

    # Right: trajectories
    axs[1].plot(gt_x_aligned, gt_y_aligned, "b-",
                label="Ground Truth (3DO)", linewidth=2, alpha=0.7)
    axs[1].plot(pred_x, pred_y, "r.-",
                label="Model Prediction", markersize=8, linewidth=1)
    for gx, gy, px, py in zip(gt_x_aligned, gt_y_aligned, pred_x, pred_y):
        if not np.isnan(px):
            axs[1].plot([gx, px], [gy, py], "k-", alpha=0.1)

    axs[1].set_title("Predicted vs True Trajectory")
    axs[1].set_xlabel("Dataset X (m)")
    axs[1].set_ylabel("Dataset Y (m)")
    axs[1].legend()
    axs[1].axis("equal")
    axs[1].grid(True)

    plt.tight_layout()
    plt.savefig(args.out, dpi=200)
    print(f"\nSaved plot to {args.out}")


if __name__ == "__main__":
    main()