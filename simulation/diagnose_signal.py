"""
diagnose_signal.py: is there ANY learnable information about the person in the Sionna dataset?
Model-free (numpy only, runs in seconds). Put it next to sionna_common.py.

It answers the question that decides what to fix:
  * presence: how well do simple hand-made features separate empty from person windows (held-out split)?
  * position: can a trivial regressor / nearest-neighbour recover WHERE the person is on held-out positions?
  * noise:    at which measurement-noise level does the signal disappear?
Compare the numbers with what the 3DO networks achieved (detector AUC ~0.54, position no better than the mean).
"""
import argparse

import numpy as np

from sionna_common import fit_adapter, load_sionna, split_indices


def auc(y, s):
    P, N = s[y == 1][:, None], s[y == 0][None, :]
    return float((P > N).mean() + 0.5 * (P == N).mean())


def window_features(adapter, csi_rx, idx, bg):
    T, rows = csi_rx.shape[-1], []
    for i in idx:
        x = adapter.adapt(csi_rx[i], T)                           # (T, 52) at full time resolution
        m = x.mean(0)
        rows.append(np.r_[(m - bg) / bg.mean(),                   # static spectrum change vs empty room (52)
                          x.std(0) / (m + 1e-9),                  # temporal fluctuation per subcarrier (52)
                          np.diff(x, axis=0).std() / m.mean()])   # fast-motion energy (1)
    return np.asarray(rows)


def ridge_fit(X, y, lam=10.0):
    mu, sd = X.mean(0), X.std(0) + 1e-9
    Z, yc = (X - mu) / sd, y - y.mean(0)
    w = np.linalg.solve(Z.T @ Z + lam * np.eye(Z.shape[1]), Z.T @ yc)
    return lambda Xn: ((Xn - mu) / sd) @ w + y.mean(0)


def knn_fit(X, y, k=5):
    mu, sd = X.mean(0), X.std(0) + 1e-9
    Z = (X - mu) / sd

    def pred(Xn):
        D = ((((Xn - mu) / sd)[:, None, :] - Z[None]) ** 2).sum(-1)
        return y[np.argsort(D, axis=1)[:, :k]].mean(1)
    return pred


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="datasets/sionna_results/synthetic_csi_dataset.npz")
    ap.add_argument("--rx", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--strength", type=float, default=1.0)
    ap.add_argument("--hop", type=int, default=50)
    args = ap.parse_args()

    csi_rx, presence, xy, groups = load_sionna(args.data, args.rx, args.strength, hop=args.hop, return_groups=True)
    splits = split_indices(presence, xy, args.seed, groups=groups)
    tr, te = splits["train"], splits["test"]
    ptr, pte = tr[presence[tr] == 1], te[presence[te] == 1]
    print(f"train {len(tr)} / test {len(te)} windows; test windows come from recordings (or positions) never seen in train")

    for nz in (0.0, 0.005, 0.02):
        adapter, bg = fit_adapter(csi_rx, presence, splits, noise=nz, agc=nz / 2, seed=args.seed)
        F = window_features(adapter, csi_rx, np.arange(len(csi_rx)), bg)
        y = presence
        print(f"\n--- adapter noise {nz:.3f} (relative, per sample) ---")
        print(f"single features, AUC on test: static change {auc(y[te], np.abs(F[te, :52]).mean(1)):.3f} | "
              f"temporal fluctuation {auc(y[te], F[te, 52:104].mean(1)):.3f} | fast-motion energy {auc(y[te], F[te, 104]):.3f}")
        Fc = np.c_[np.abs(F[:, :52]), F[:, 52:]]     # magnitudes: the sign of the change depends on where the person stands
        clf = ridge_fit(Fc[tr], 2.0 * y[tr] - 1.0, lam=100.0)
        print(f"linear presence classifier, test AUC {auc(y[te], clf(Fc[te])):.3f}")
        base = np.linalg.norm(xy[pte] - xy[ptr].mean(0), axis=1)
        reg = ridge_fit(F[ptr], xy[ptr])
        knn = knn_fit(F[ptr][:, :52], xy[ptr])
        e_r = np.linalg.norm(reg(F[pte]) - xy[pte], axis=1)
        e_k = np.linalg.norm(knn(F[pte][:, :52]) - xy[pte], axis=1)
        print(f"position error on unseen positions (median): ridge {np.median(e_r):.2f} m | kNN fingerprint {np.median(e_k):.2f} m "
              f"| guess-the-mean {np.median(base):.2f} m")

    print("\nHow to read this:")
    print(" * presence AUC ~0.5 even at noise 0   -> the simulated person leaves no trace: fix the simulator (material, size, LoS, motion).")
    print(" * presence AUC high at low noise only  -> the trace is real but buried by noise: lower the simulated noise or strengthen the person.")
    print(" * presence AUC high but the 3DO detector ~0.54 -> the signal exists; the 3DO nets look at cues this data lacks. No TTA setting will fix that.")
    print(" * position: if even kNN fingerprinting is no better than guess-the-mean, nothing can localize in this data; "
          "if it is clearly better, the information exists but the 3DO localizer cannot read it.")


if __name__ == "__main__":
    main()