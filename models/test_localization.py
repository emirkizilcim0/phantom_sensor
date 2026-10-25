"""
test_localization.py: Standalone test for multitarget.pt using the 3DO dataset.
Bypasses SLAM entirely. Just CSV -> CSI -> Model -> (x, y) plot.

Usage:
    python test_localization.py --ckpt multitarget.pt --csv "D:\...\3DO\d2\w1\csiposreg.csv"
"""

import argparse
import csv
import numpy as np
import torch
import matplotlib.pyplot as plt
from pathlib import Path

# Import the exact model and peak extractor used during training
from train_localization import MultiTargetFusionNet, extract_peaks, render_heatmap, cell_centres

VALID_SUBCARRIERS = list(range(6, 32)) + list(range(33, 59))

def load_3do_csv(path, max_rows=2000):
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
            
    amp = np.zeros((len(csi_strings), 52), dtype=np.float32)
    for i, s in enumerate(csi_strings):
        s = s.strip().strip("[]")
        ints = np.array([int(v) for v in s.split(",") if v], dtype=np.int64)
        for j, sc in enumerate(VALID_SUBCARRIERS):
            re, im = ints[2 * sc], ints[2 * sc - 1]
            amp[i, j] = np.hypot(re, im)
            
    return amp, np.array(xyz), np.array(cls)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", default="multitarget.pt", help="Path to trained model")
    parser.add_argument("--csv", required=True, help="Path to a 3DO csiposreg.csv file")
    parser.add_argument("--out", default="localization_test.png")
    parser.add_argument("--tx-rel", type=float, nargs=2, default=[5.0, 0.0], 
                        help="Assumed Tx position relative to Rx (metres)")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # 1. Load Model
    print(f"Loading model {args.ckpt}...")
    ck = torch.load(args.ckpt, map_location=device)
    use_tx_pos = ck["config"].get("use_tx_pos", True)
    model = MultiTargetFusionNet(use_tx_pos=use_tx_pos).to(device)
    model.load_state_dict(ck["model"])
    model.eval()

    # 2. Load Data
    amp, gt_xy, cls = load_3do_csv(args.csv)
    
    # 3. Calibrate Baseline (First 2 seconds)
    baseline = amp[:200].mean(axis=0)  # [52]
    
    # 4. Slide Window and Predict
    print("Running inference...")
    window = 50
    stride = 25
    pred_x, pred_y = [], []
    gt_x_aligned, gt_y_aligned = [], []
    
    # Dummy map (empty room) and tx_rel
    map_in = torch.zeros((1, 1, 100, 100), dtype=torch.float32).to(device)
    tx_tensor = torch.tensor([args.tx_rel], dtype=torch.float32).to(device)
    
    heatmaps = []
    
    with torch.no_grad():
        for i in range(0, len(amp) - window, stride):
            # Extract window [T, 52]
            win_amp = amp[i:i+window]
            
            # Differential CSI
            d_csi = (win_amp - baseline) / (baseline.mean() + 1e-9)
            
            # Duplicate to 2 Rx channels -> [2, 52, 50]
            csi_in = np.stack([d_csi.T, d_csi.T], axis=0)
            csi_tensor = torch.from_numpy(csi_in).unsqueeze(0).to(device)  # [1, 2, 52, 50]
            
            # Forward pass
            heat = model(map_in, csi_tensor, tx_tensor if use_tx_pos else None)
            
            # Extract peaks
            peaks = extract_peaks(heat, thr=0.3)[0] # [M, 3] (x, y, score)
            
            # Take the highest confidence peak
            if len(peaks) > 0:
                best_peak = peaks[np.argmax(peaks[:, 2])]
                pred_x.append(best_peak[0])
                pred_y.append(best_peak[1])
                heatmaps.append(heat[0, 0].cpu().numpy())
            else:
                pred_x.append(np.nan)
                pred_y.append(np.nan)
                heatmaps.append(heat[0, 0].cpu().numpy())
                
            # Align Ground Truth (position at end of window)
            gt_x_aligned.append(gt_xy[i + window - 1, 0])
            gt_y_aligned.append(gt_xy[i + window - 1, 1])

    # 5. Plot Results
    print("Plotting...")
    fig, axs = plt.subplots(1, 2, figsize=(14, 6))
    
    # Left: Heatmap of the first good detection
    good_idx = next((i for i, p in enumerate(pred_x) if not np.isnan(p)), 0)
    xs, ys = cell_centres()
    extent = [xs.min(), xs.max(), ys.min(), ys.max()]
    
    im = axs[0].imshow(heatmaps[good_idx], origin="lower", extent=extent, cmap="hot", vmin=0, vmax=1)
    axs[0].set_title("Model Heatmap (Robot-Centric)")
    axs[0].set_xlabel("X (m)")
    axs[0].set_ylabel("Y (m)")
    fig.colorbar(im, ax=axs[0])
    
    # Right: Trajectories
    axs[1].plot(gt_x_aligned, gt_y_aligned, "b-", label="Ground Truth (3DO)", linewidth=2, alpha=0.7)
    axs[1].plot(pred_x, pred_y, "r.-", label="Model Prediction", markersize=8, linewidth=1)
    
    # Connect GT to Pred to show error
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
    print("If the red line roughly follows the blue line, your model is localizing the human correctly!")

if __name__ == "__main__":
    main()