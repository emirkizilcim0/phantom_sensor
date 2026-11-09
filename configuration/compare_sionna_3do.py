"""
compare_3do_vs_sionna.py: where exactly do real 3DO windows and Sionna windows differ, as the detector sees them?

Prints raw statistics (amplitude level, temporal fluctuation, static change, fast-motion energy) and the statistics of
the detector's actual INPUT (after normalize_window) for four groups: 3DO empty, 3DO person, Sionna empty, Sionna person.
If the Sionna empties are much quieter than the real empties, the detector is out of distribution on the clean side
(a plausible reason for an inverted score) and --noise should be raised to match the real hardware.
"""
import argparse
import sys
from pathlib import Path

import numpy as np

root_dir = Path(__file__).resolve().parent.parent
sys.path.append(str(root_dir))
sys.path.append(str(root_dir / "models"))

from models.csi_datasets import WindowDataset, compute_global_stats, find_sequences, load_sequence, normalize_window, official_split
from simulation.sionna_common import DomainAdapter, load_sionna

COLS = ["raw mean", "temporal CV", "static change", "fast energy", "input mean", "input std", "input temporal std"]


def group_stats(windows, bg, norm_fn):
    rows = []
    for w in windows:                                   # w: (T, 52)
        m = w.mean(0)
        x = np.asarray(norm_fn(w))                      # (52, T) as fed to the detector
        rows.append([w.mean(), (w.std(0) / (m + 1e-9)).mean(), np.abs(m - bg).mean() / bg.mean(),
                     np.diff(w, axis=0).std() / m.mean(), x.mean(), x.std(), x.std(axis=1).mean()])
    return np.asarray(rows).mean(0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--real-data", required=True, help="the 3DO folder (contains d1, d2, d3)")
    ap.add_argument("--sionna", default="datasets/sionna_results/synthetic_csi_dataset.npz")
    ap.add_argument("--window", type=int, default=200)
    ap.add_argument("--norm", default="rel")
    ap.add_argument("--noise", type=float, default=0.02)
    ap.add_argument("--agc", type=float, default=0.01)
    ap.add_argument("--n", type=int, default=150, help="windows per group")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)

    seqs = find_sequences(args.real_data)
    split = official_split(seqs)
    stats = compute_global_stats(list(split["train"])) if args.norm == "global" else None
    val = list(split["val"])
    for s in val:
        load_sequence(s)
    ds = WindowDataset(val, args.window, args.window, "presence", args.norm, stats)
    labels = np.asarray(ds.labels)
    real = {}
    for name, lab in (("3DO empty", 0), ("3DO person", 1)):
        idx = np.flatnonzero((labels > 0) if lab else (labels == 0))
        idx = rng.choice(idx, min(args.n, len(idx)), replace=False)
        real[name] = [np.asarray(ds.seqs[int(ds.index[i][0])].amp[int(ds.index[i][1]):int(ds.index[i][1]) + args.window], float) for i in idx]
    real_bg = np.mean([w.mean(0) for w in real["3DO empty"]], axis=0)

    csi_rx, presence, _ = load_sionna(args.sionna)
    adapter = DomainAdapter(float(real_bg.mean()), args.noise, args.agc, args.seed)
    adapter.fit(csi_rx[presence == 0])
    sim = {}
    for name, lab in (("Sionna empty", 0), ("Sionna person", 1)):
        idx = np.flatnonzero(presence == lab)
        idx = rng.choice(idx, min(args.n, len(idx)), replace=False)
        sim[name] = [adapter.adapt(csi_rx[i], args.window).astype(float) for i in idx]
    sim_bg = np.mean([w.mean(0) for w in sim["Sionna empty"]], axis=0)

    norm_fn = lambda w: normalize_window(w.astype(np.float32), args.norm, stats)
    print(f"\n{'group':<15}" + "".join(f"{c:>20}" for c in COLS))
    table = {}
    for name, ws, bg in [(k, v, real_bg) for k, v in real.items()] + [(k, v, sim_bg) for k, v in sim.items()]:
        table[name] = group_stats(ws, bg, norm_fn)
        print(f"{name:<15}" + "".join(f"{v:>20.4f}" for v in table[name]))

    cv_real, cv_sim = table["3DO empty"][1], table["Sionna empty"][1]
    print(f"\nTemporal CV of EMPTY windows: real hardware {cv_real:.4f} vs simulation {cv_sim:.4f} (noise {args.noise}, agc {args.agc})")
    if cv_sim < 0.6 * cv_real:
        print(f"-> the simulated empty room is much quieter than the real one. Try --noise {max(args.noise, np.sqrt(max(cv_real ** 2 - cv_sim ** 2, 0) + args.noise ** 2)):.3f} "
              f"(and re-run simulate_online_tta.py with the same --noise).")
    elif cv_sim > 1.6 * cv_real:
        print("-> the simulated empty room is noisier than the real one: lower --noise / --agc.")
    sc, rp = table["3DO person"][2], table["3DO empty"][2]
    print(f"Static change, person vs empty: real {sc:.4f} vs {rp:.4f} | simulation {table['Sionna person'][2]:.4f} vs {table['Sionna empty'][2]:.4f}")
    print("Compare the 'input' columns row by row: any large mismatch between the matching real/Sionna rows is a distribution gap the detector can mis-read.")


if __name__ == "__main__":
    main()