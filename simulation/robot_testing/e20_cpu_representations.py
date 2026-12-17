"""E2-0 section 9 (CPU only): is transferable along-route side information present in CSI representations that E1.5
did not test? Corrected-geometry E1 renders. Each representation feeds a small LEARNED linear model (L2 logistic
regression), evaluated cross-room with the E1 5-fold cluster split, scored on the 252 pairs with cluster CIs.
Diagnostic only (not a candidate method). Upper bound for clean CSI; one realistic ESP32 draw where stated.

Representations (per stop; concatenated over the 3 stops, plus s3 - s1 differences):
  dyn_std      AM1 dynamic stream: per-subcarrier temporal std                                  (E1.5 family)
  static       time-mean log amplitude minus the window median (static profile incl. person shadow)
  cplx_dyn     complex temporal variation |h(t) - mean h| / |mean h| per subcarrier (amplitude + phase dynamics)
  pinv_dyn     phase-invariant second-order products h_k h_{k+1}^* (h_{k+1} h_{k+2}^*)^* : temporal std of their
               phase (cancels common phase AND linear phase slope -> usable on ESP32 data)
  grp_corr     temporal correlation between 8 subcarrier groups of the dynamic stream (28 values)
  band_pow     dynamic-stream power in 0.1-0.5 / 0.5-1.5 / 1.5-5 Hz for 8 subcarrier groups
    python simulation/robot_testing/e20_cpu_representations.py -> slam_out/v6/e2_0/cpu_representations.json
"""
import json, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "simulation/robot_testing")]
import e15_lab as L
from complex_csi_study import esp32_impair
from e1_data import stable_seed

FS = 100.0


def dyn_np(a):                                   # a [T, 52] amplitude -> AM1 dynamic stream
    x = np.log(np.maximum(a, 1e-3)); x = x - np.median(x)
    d = x - x.mean(0, keepdims=True)
    noise = np.median(np.abs(np.diff(d, axis=0))) + 1e-6
    return np.clip(d / noise, -30, 30)


def feats(h, fs):
    """h complex [3, T, 52] (one mission) -> dict of feature vectors."""
    out = {k: [] for k in ("dyn_std", "static", "cplx_dyn", "pinv_dyn", "grp_corr", "band_pow")}
    for w in range(3):
        c = h[w]; a = np.abs(c)
        d = dyn_np(a)
        out["dyn_std"].append(d.std(0))
        la = np.log(np.maximum(a, 1e-3)); out["static"].append(la.mean(0) - np.median(la))
        m = c.mean(0); out["cplx_dyn"].append(np.abs(c - m).std(0) / (np.abs(m) + 1e-9))
        p1 = c[:, :-1] * np.conj(c[:, 1:]); p2 = p1[:, :-1] * np.conj(p1[:, 1:])
        out["pinv_dyn"].append(np.angle(p2 * np.conj(p2.mean(0, keepdims=True))).std(0))
        gm = d[:, 2:50].reshape(len(d), 8, 6).mean(2)                 # 8 groups of 6 subcarriers (48 central)
        cc = np.corrcoef(gm.T); out["grp_corr"].append(cc[np.triu_indices(8, 1)])
        F = np.abs(np.fft.rfft(gm - gm.mean(0), axis=0)) ** 2; f = np.fft.rfftfreq(len(gm), 1 / fs)
        out["band_pow"].append(np.log(np.concatenate([F[(f >= lo) & (f < hi)].mean(0) for lo, hi in ((0.1, 0.5), (0.5, 1.5), (1.5, 5))]) + 1e-9))
    return {k: np.clip(np.nan_to_num(np.concatenate([np.concatenate(v), v[2] - v[0]]), posinf=0.0, neginf=0.0), -1e4, 1e4) for k, v in out.items()}


def main():
    D = L.load()
    pairs = L.pairs_of(D, np.arange(len(D["meta"])))
    idx = sorted({i for p in pairs for i in p})
    X = {"clean": {}, "esp32_draw16": {}}
    for i in idx:
        cfr = np.asarray(D["cfr"][i])
        X["clean"][i] = feats(cfr.reshape(3, 250, 4, 52).mean(2), 25.0)
        rng = np.random.default_rng([stable_seed(D["meta"][i]["key"]), 16, 2026])              # cached draw 16 seeds
        imp = np.stack([esp32_impair(cfr[w], rng) for w in range(3)])
        X["esp32_draw16"][i] = feats(imp.reshape(3, 250, 4, 52).mean(2), 25.0)
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    cl = np.array([D["cluster"][a] for a, _ in pairs])
    rng = np.random.default_rng(20261215)
    res = {}
    for cond, XX in X.items():
        for rep in XX[idx[0]]:
            p = {}
            for k in range(5):
                tr = [i for i in idx if D["fold"][i] not in (k, (k + 1) % 5)]
                te = [i for i in idx if D["fold"][i] == k]
                sc = StandardScaler().fit([XX[i][rep] for i in tr])
                best, bestC = -1, 1.0
                va = [i for i in idx if D["fold"][i] == (k + 1) % 5]
                for C in (0.01, 0.1, 1.0):                                  # regularisation chosen on VALIDATION only
                    m = LogisticRegression(C=C, max_iter=3000).fit(sc.transform([XX[i][rep] for i in tr]), [D["side"][i] > 0.5 for i in tr])
                    acc = np.mean((m.predict_proba(sc.transform([XX[i][rep] for i in va]))[:, 1] > 0.5) == (D["side"][va] > 0.5))
                    if acc > best:
                        best, bestC = acc, C
                m = LogisticRegression(C=bestC, max_iter=3000).fit(sc.transform([XX[i][rep] for i in tr]), [D["side"][i] > 0.5 for i in tr])
                tra = np.mean(m.predict(sc.transform([XX[i][rep] for i in tr])) == (D["side"][tr] > 0.5))
                for i, q in zip(te, m.predict_proba(sc.transform([XX[i][rep] for i in te]))[:, 1]):
                    p[i] = q
                p.setdefault("_train", []).append(float(tra))
            acc = np.array([(float(p[a] > 0.5) + float(p[b] <= 0.5)) / 2 for a, b in pairs])
            uc = np.unique(cl); ix = {c: np.flatnonzero(cl == c) for c in uc}
            bs = [acc[np.concatenate([ix[c] for c in rng.choice(uc, len(uc))])].mean() for _ in range(5000)]
            res[f"{cond}/{rep}"] = dict(pair_balanced_accuracy=float(acc.mean()), ci95=[float(x) for x in np.percentile(bs, [2.5, 97.5])],
                                        train_accuracy_per_fold=p["_train"], dims=int(len(XX[idx[0]][rep])))
            print(cond, rep, round(acc.mean(), 3), np.round(np.percentile(bs, [2.5, 97.5]), 3), "train", np.round(p["_train"], 2), flush=True)
    (L.ROOT / "slam_out/v6/e2_0/cpu_representations.json").write_text(json.dumps(dict(note=__doc__.strip(), results=res), indent=1))


if __name__ == "__main__":
    main()
