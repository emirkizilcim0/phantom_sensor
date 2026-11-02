"""
inspect_sionna_data.py: Visualizes the synthetic Sionna dataset to verify physical realism.
"""
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

def review_dataset(npz_path: str):
    data = np.load(npz_path)
    csi = data["csi"]           # [N, 2, 200, 52]
    presence = data["presence"] # [N]
    
    # Safely check for both 'xy' and 'xy_rel'
    if "xy" in data:
        xy = data["xy"]
    elif "xy_rel" in data:
        xy = data["xy_rel"]
    else:
        raise KeyError("Could not find 'xy' or 'xy_rel' in the dataset.")
    
    print("="*60)
    print("SIONNA DATASET REVIEW")
    print("="*60)
    print(f"Total samples: {len(csi)}")
    print(f"Empty room samples: {np.sum(presence == 0)}")
    print(f"Human present samples: {np.sum(presence == 1)}")
    print(f"CSI shape: {csi.shape}")
    
    # Split the data
    empty_idx = np.where(presence == 0)[0][0]
    human_idx = np.where(presence == 1)[0][0]
    
    empty_csi = csi[empty_idx] # [2, 200, 52]
    human_csi = csi[human_idx] # [2, 200, 52]
    
    fig = plt.figure(figsize=(15, 10))
    fig.suptitle("Sionna RT Synthetic Dataset Review", fontsize=16)

    # 1. XY Distribution
    ax1 = fig.add_subplot(2, 3, 1)
    ax1.scatter(xy[presence == 0][:, 0], xy[presence == 0][:, 1], c='gray', label='Empty (0,0)', alpha=0.3)
    ax1.scatter(xy[presence == 1][:, 0], xy[presence == 1][:, 1], c='red', label='Human Grid', alpha=0.8)
    ax1.set_title("Ground Truth XY Distribution")
    ax1.set_xlabel("X (m)")
    ax1.set_ylabel("Y (m)")
    ax1.legend()
    ax1.grid(True)

    # 2. Empty Room CSI (Antenna 0, Subcarrier heatmap)
    ax2 = fig.add_subplot(2, 3, 2)
    im1 = ax2.imshow(empty_csi[0].T, aspect='auto', cmap='viridis', origin='lower')
    ax2.set_title("Empty Room: CSI Amplitude\n(Antenna 0)")
    ax2.set_xlabel("Time (frames)")
    ax2.set_ylabel("Subcarrier")
    fig.colorbar(im1, ax=ax2)

    # 3. Human Blocking CSI
    ax3 = fig.add_subplot(2, 3, 3)
    im2 = ax3.imshow(human_csi[0].T, aspect='auto', cmap='viridis', origin='lower')
    ax3.set_title("Human Present: CSI Amplitude\n(Antenna 0)")
    ax3.set_xlabel("Time (frames)")
    ax3.set_ylabel("Subcarrier")
    fig.colorbar(im2, ax=ax3)

    # 4. Temporal Doppler Effect (Single Subcarrier)
    ax4 = fig.add_subplot(2, 3, 4)
    sc = 25 # middle subcarrier
    ax4.plot(empty_csi[0, :, sc], label='Empty', color='gray', alpha=0.7)
    ax4.plot(human_csi[0, :, sc], label='Human Moving', color='red', alpha=0.8)
    ax4.set_title(f"Time Series (Subcarrier {sc})\nDoppler/Motion Effects")
    ax4.set_xlabel("Time (frames)")
    ax4.set_ylabel("Amplitude")
    ax4.legend()
    ax4.grid(True)

    # 5. MIMO Phase Difference (Antenna 0 vs Antenna 1)
    ax5 = fig.add_subplot(2, 3, 5)
    phase_diff_empty = np.angle(np.exp(1j * (np.angle(empty_csi[0]) - np.angle(empty_csi[1]))))
    phase_diff_human = np.angle(np.exp(1j * (np.angle(human_csi[0]) - np.angle(human_csi[1]))))
    ax5.plot(phase_diff_empty[0, :], label='Empty', color='gray', alpha=0.7)
    ax5.plot(phase_diff_human[0, :], label='Human', color='red', alpha=0.8)
    ax5.set_title("MIMO Phase Difference\n(Antenna 0 - Antenna 1)")
    ax5.set_xlabel("Time (frames)")
    ax5.set_ylabel("Phase (radians)")
    ax5.legend()
    ax5.grid(True)

    # 6. Average Amplitude across all 52 subcarriers
    ax6 = fig.add_subplot(2, 3, 6)
    ax6.plot(empty_csi[0].mean(axis=1), label='Empty', color='gray', alpha=0.7)
    ax6.plot(human_csi[0].mean(axis=1), label='Human', color='red', alpha=0.8)
    ax6.set_title("Average Amplitude Over Time")
    ax6.set_xlabel("Time (frames)")
    ax6.set_ylabel("Mean Amplitude")
    ax6.legend()
    ax6.grid(True)

    plt.tight_layout()
    plt.savefig("datasets/sionna_results/dataset_review.png", dpi=150)
    print(f"\n[review] Saved visualization to sionna_results/dataset_review.png")
    plt.show()

if __name__ == "__main__":
    path = Path("datasets/sionna_results/synthetic_csi_dataset.npz")
    if not path.exists():
        print(f"Error: {path} not found. Run the generator first.")
    else:
        review_dataset(str(path))