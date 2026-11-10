import sys
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import periodogram

root_dir = Path(__file__).resolve().parent.parent.parent
sys.path.append(str(root_dir))
sys.path.append(str(root_dir / "simulation"))
sys.path.append(str(root_dir / "simulation" / "robot_testing"))

from sionna_common import load_sionna, DomainAdapter, CalibratedDetector, window_kind

DATA = "datasets/robot_test/sionna_robot.npz"

csi_rx, presence, xy, groups = load_sionna(DATA, return_groups=True, include_robot=True)
kind = window_kind(DATA, 200, 50, include_robot=True)    # 0=empty, 1=human, 2=robot
assert len(kind) == len(csi_rx), f"kind={len(kind)} vs csi_rx={len(csi_rx)}"

cal_idx = np.flatnonzero(kind == 0)
human_idx = np.flatnonzero(kind == 1)
robot_idx = np.flatnonzero(kind == 2)

adapter = DomainAdapter(45.0, 0.02, 0.01)
adapter.fit(csi_rx[cal_idx])
bg = adapter.clean(csi_rx[cal_idx]).mean(axis=(0, 2)).astype(np.float32)
calib = CalibratedDetector(adapter, csi_rx, cal_idx[:80], bg, 200)

def analyze(idx_sample, label):
    w = adapter.adapt(csi_rx[idx_sample], 200)
    z = calib.z(w)
    p = calib.prob(w)
    hf = adapter._last_hf_energy
    hf_ratio = hf / (calib.hf_empty + 1e-9)
    print(f"{label:8s}: z={z:7.2f}  prob={p:.3f}  hf={hf:.4f} ({hf_ratio:.2f}x)  temporal={np.std(w, axis=0).mean()/np.mean(w):.4f}")
    return w, hf, z, p

print("\n=== Diagnostic (single windows) ===")
w_e, hf_e, z_e, p_e = analyze(cal_idx[100], "empty")
w_h, hf_h, z_h, p_h = analyze(human_idx[100], "human")
w_r, hf_r, z_r, p_r = analyze(robot_idx[100], "robot")

# --- Plot: signal + spectrum per class ---
fig, axes = plt.subplots(2, 3, figsize=(16, 8))
for i, (w, name) in enumerate([(w_e, "empty"), (w_h, "human"), (w_r, "robot")]):
    x_bp = np.zeros_like(w)
    from scipy.signal import filtfilt
    x_bp = filtfilt(adapter._b, adapter._a, w, axis=0)
    hf = w - x_bp
    axes[0, i].plot(w[:, 10], label="raw", alpha=0.5)
    axes[0, i].plot(hf[:, 10] * 10, label="hf*10", color="red", alpha=0.7)
    axes[0, i].set_title(f"{name} — subcarrier 10 time series")
    axes[0, i].set_xlabel("Time (samples)"); axes[0, i].legend()

    f, P = periodogram(w[:, 10], fs=100.0, window="hann", detrend="constant")
    axes[1, i].semilogy(f, P + 1e-12)
    axes[1, i].axvline(8.0, color="green", ls="--", label="BW cutoff 8 Hz")
    axes[1, i].axvline(25.0, color="red", ls="--", label="Motor line 25 Hz")
    axes[1, i].set_title(f"{name} — spectrum")
    axes[1, i].set_xlabel("Hz"); axes[1, i].legend()

fig.suptitle("Empty vs Human vs Robot — time + spectrum", fontsize=14)
fig.tight_layout(); fig.savefig("diagnostic_bands.png", dpi=120)
print("Saved diagnostic_bands.png")

# --- Plot: full stream metrics colored by truth ---
all_z, all_p, all_hfr = [], [], []
for i in range(len(csi_rx)):
    w = adapter.adapt(csi_rx[i], 200)
    all_z.append(calib.z(w)); all_p.append(calib.prob(w))
    all_hfr.append(adapter._last_hf_energy / (calib.hf_empty + 1e-9))
all_z, all_p, all_hfr = map(np.array, (all_z, all_p, all_hfr))

fig2, axs = plt.subplots(3, 1, figsize=(14, 8), sharex=True)
colors = {0: "gray", 1: "green", 2: "red"}
for c, name in [(0, "empty"), (1, "human"), (2, "robot")]:
    m = kind == c
    axs[0].scatter(np.flatnonzero(m), all_z[m], s=6, c=colors[c], label=name, alpha=0.6)
    axs[1].scatter(np.flatnonzero(m), all_p[m], s=6, c=colors[c], alpha=0.6)
    axs[2].scatter(np.flatnonzero(m), all_hfr[m], s=6, c=colors[c], alpha=0.6)

axs[0].axhline(calib.z_thr, color="black", ls="--", label=f"z_thr={calib.z_thr:.1f}")
axs[0].set_ylabel("z-score"); axs[0].set_yscale("symlog"); axs[0].legend()
axs[1].axhline(0.5, color="black", ls="--"); axs[1].set_ylabel("P(present) after veto")
axs[2].axhline(calib.hf_veto_ratio, color="black", ls="--", label=f"veto>={calib.hf_veto_ratio}x")
axs[2].set_ylabel("HF energy / empty"); axs[2].set_xlabel("Window"); axs[2].legend()
fig2.suptitle("Detector output by ground-truth class")
fig2.tight_layout(); fig2.savefig("diagnostic_probs.png", dpi=120)
print("Saved diagnostic_probs.png")