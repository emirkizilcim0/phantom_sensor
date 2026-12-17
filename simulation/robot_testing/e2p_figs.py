"""E2 pilots figures (CPU). Example selection rule fixed BEFORE results: (a) fold-0 test missions of the rooms at
manifest positions 0, 3, 6, 9 (first test mission each); (b) B's test missions at the 10th / 50th / 90th error
percentile. -> slam_out/v6/e2_pilots/figures/*.png"""
import json, sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "simulation/robot_testing")]
OUT = ROOT / "slam_out/v6/e2_pilots"
FIG = OUT / "figures"
EXT = 4.8


def body_fig():
    fig, ax = plt.subplots(1, 3, figsize=(11, 3.6))
    for a in ax:
        a.set_aspect("equal"); a.set_xlim(-0.4, 0.4); a.set_ylim(-0.4, 0.4); a.set_xlabel("m"); a.grid(alpha=0.3)
    ax[0].add_patch(plt.Rectangle((-0.225, -0.12), 0.45, 0.24, fc="#c8a26b", ec="k")); ax[0].set_title("E: wood box (used)\nshadow -2.6..+0.8 dB, converged")
    ax[1].add_patch(plt.Rectangle((-0.225, -0.12), 0.45, 0.24, fc="#b5524b", ec="k")); ax[1].set_title("F: muscle box\ntotal null (rejected)")
    ax[2].plot([-0.225, 0.225], [0, 0], lw=5, c="#b5524b"); ax[2].plot([0, 0], [-0.12, 0.12], lw=5, c="#b5524b")
    ax[2].set_title("G: muscle cross-plates + diffraction\nshadow 8.6-8.8 dB, NOT converged at 4M")
    fig.suptitle("Body representations (top view, 1.72 m tall); tissue eps_r 52.7, sigma 1.74 S/m")
    fig.tight_layout(); fig.savefig(FIG / "body_representations.png", dpi=130); plt.close(fig)


def rooms_fig(D):
    M = json.loads((OUT / "POSITION_MANIFEST.json").read_text()); S = json.loads((OUT / "POSITION_SPLITS.json").read_text())
    fold_of = {p: f["fold"] for f in S["folds"] for p in f["test"]}
    fig, axs = plt.subplots(3, 4, figsize=(15, 11))
    cols = ["#1b9e77", "#d95f02", "#7570b3", "#e7298a"]
    for ax, ro in zip(axs.flat, M["rooms"]):
        i = next(k for k, m in enumerate(D["meta"]) if m["room"] == ro["room"])
        occ = D["maps"][i][-1][0]
        ax.imshow(occ, origin="lower", extent=[-EXT, EXT, -EXT, EXT], cmap="Greys", alpha=0.6)
        st = np.array(ro["stops_route"]); ax.plot(st[:, 0], st[:, 1], "b-o", ms=4, label="stops")
        ax.plot(*ro["tx_route"], "k^", ms=8, label="Tx")
        for p in ro["positions"]:
            f = fold_of[p["pid"]]
            ax.plot(*p["route"], "o", c=cols[f], ms=9, mec="k" if p["origin"] == "new" else "r", mew=1.5)
            ax.text(p["route"][0] + 0.12, p["route"][1] + 0.12, f"f{f}", fontsize=7)
        ax.set_title(f"{ro['room']} ({ro['source']}, {ro['wall_material']})", fontsize=9); ax.set_xlim(-EXT, EXT); ax.set_ylim(-EXT, EXT)
    axs.flat[0].legend(fontsize=7, loc="lower left")
    fig.suptitle("Pilot rooms (route frame, online LiDAR occupancy at the last stop). Colour = position fold in which it is HELD OUT; "
                 "red edge = reused E1 mirrored pair, black edge = new arbitrary position", fontsize=10)
    fig.tight_layout(); fig.savefig(FIG / "positions_rooms.png", dpi=110); plt.close(fig)


def heat_fig(D):
    f1, f2 = OUT / "runs/B_heat_imp_seed0.npz", OUT / "runs/MAPGEO_heat_imp_seed0.npz"
    if not (f1.is_file() and f2.is_file()):
        return
    B, Mp = np.load(f1), np.load(f2)
    idx = B["test_idx"]
    eb = np.linalg.norm(B["test/xy_arg"] - D["target"][idx], axis=1)
    M = json.loads((OUT / "POSITION_MANIFEST.json").read_text())
    sel = []
    n0 = len(idx) // 4
    for k in (0, 3, 6, 9):
        r = M["rooms"][k]["room"]
        j = next(j for j in range(n0) if D["meta"][idx[j]]["room"] == r)
        sel.append(("fixed room " + r, j))
    order = np.argsort(eb)
    for q in (10, 50, 90):
        sel.append((f"B error p{q}", int(order[int(round(q / 100 * (len(order) - 1)))])))
    fig, axs = plt.subplots(len(sel), 2, figsize=(7.5, 3.3 * len(sel)))
    for row, (lab, j) in enumerate(sel):
        i = idx[j]
        for c, (run, name) in enumerate(((B, "B (CSI+geometry+map)"), (Mp, "map+geometry only"))):
            ax = axs[row, c]
            h = run["test/heat"][j].astype(np.float32).reshape(64, 64)
            ax.imshow(D["maps"][i][-1][0], origin="lower", extent=[-EXT, EXT, -EXT, EXT], cmap="Greys", alpha=0.5)
            ax.imshow(h, origin="lower", extent=[-EXT, EXT, -EXT, EXT], cmap="magma", alpha=0.6)
            ax.plot(*D["target"][i], "c*", ms=14, mec="k", label="truth")
            ax.plot(*run["test/xy_arg"][j], "wx", ms=10, mew=2, label="argmax")
            e = np.linalg.norm(run["test/xy_arg"][j] - D["target"][i])
            ax.set_title(f"{lab} | {name}\n{D['meta'][i]['pid']}: error {e:.2f} m", fontsize=8)
            ax.set_xlim(-EXT, EXT); ax.set_ylim(-EXT, EXT)
    axs[0, 0].legend(fontsize=7)
    fig.tight_layout(); fig.savefig(FIG / "heatmaps_B_vs_maponly.png", dpi=100); plt.close(fig)


def main():
    import e2p_lab as LB
    FIG.mkdir(parents=True, exist_ok=True)
    D = LB.load_data()
    body_fig(); rooms_fig(D); heat_fig(D)
    print("figures in", FIG)


if __name__ == "__main__":
    main()
