"""Correcting the "31 % below 0.3 Hz" reading (13 Dec 2026, DIAGNOSTIC ONLY).

The v3/v5e network is NOT blind below 0.3 Hz: its spectrum branch keeps 0.25 Hz bins from 0.25 Hz upward (a 4 s window
with a Hann taper, so 0.1-0.3 Hz energy lands in the first bins), and its 0.3-1.2 Hz band filter only attenuates
below 0.3 Hz. What a 4 s window cannot give is RESOLUTION and DURATION: less than one breathing cycle at 0.2 Hz.

Question: how much still-person evidence is genuinely unavailable to the deployed input representation?
Separability (AUC, logistic regression, cross-validated by mission) of still people vs empty stops from
  S4      the v5e spectrum branch of the LAST 4 s (bins 0.25-2 Hz, mean and max over subcarriers)
  S4avg   the same, averaged over the 4 s windows of the stop (what "baseline full" averaging can use)
  S10     a 10 s spectrum 0.1-2 Hz at 0.1 Hz resolution (same normalisation)
  S10hi   S10 restricted to >= 0.3 Hz  (S10 - S10hi = what the 0.1-0.3 Hz part adds)
Data: simulated step-2 stops (still = the person stays within 0.3 m, HIDDEN = no line of sight from the robot) vs
empty stops; and measured 3DO sitting / lying vs empty (near ceiling, reported for completeness).

    python -m models.lowfreq_availability     -> slam_out/complex_csi/lowfreq_availability.json
"""
from __future__ import annotations

import glob
import json
import os
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "2")
import numpy as np


def v5e_spec(w4):
    from models.csi_presence_free import preprocess_batch
    _b, s = preprocess_batch(np.asarray(w4)[None])
    return np.r_[s[0, 0, :8], s[0, 1, :8]]                       # 0.25-2 Hz, mean and max over subcarriers


def spec10(w, lo=0.1):
    x = np.log(np.maximum(np.asarray(w, np.float64), 1e-9))
    x = x - x.mean(0)
    x = x / (np.median(np.abs(np.diff(x, axis=0))) + 1e-9)
    from scipy.signal import detrend
    X = np.abs(np.fft.rfft(detrend(x, axis=0) * np.hanning(len(x))[:, None], n=1000, axis=0)) ** 2
    f = np.fft.rfftfreq(1000, 0.01)
    m = (f >= lo) & (f <= 2.0)
    s = np.log(X[m] + 1e-6)
    return np.r_[s.mean(1), s.max(1)] - np.median(np.log(X[100:400] + 1e-6))


def feats(w):
    w = np.asarray(w)[:1000]
    ends = range(400, len(w) + 1, 100)
    s4 = [v5e_spec(w[e - 400:e]) for e in ends]
    return dict(S4=s4[-1], S4avg=np.mean(s4, 0), S10=spec10(w), S10hi=spec10(w, 0.3))


def sim_rows():
    from simulation.s3dis_robot_mission import Window, line_of_sight
    rows = []
    for f in sorted(glob.glob("datasets/robot_rx/step2_*.npz")):
        z = np.load(f)
        if int(z["n_people"]) != 1:
            continue
        win = Window(z["occ"], z["wall"], z["floor"], float(z["res"]), np.asarray(z["origin"], float))
        for k in range(len(z["sense_csi"])):
            n = int(z["sense_len"][k])
            if n < 1000:
                continue
            pres, xy = z["sense_human_present"][k][:1000], z["sense_human_xy"][k][:1000]
            rx = z["stop_patrol_pose"][k][:2]
            if not pres.any():
                rows.append(dict(m=Path(f).stem, y=0, hidden=False, **feats(z["sense_csi"][k])))
            elif pres.all() and np.ptp(xy, axis=0).max() < 0.3:
                hid = not line_of_sight(win, rx, xy.mean(0))
                rows.append(dict(m=Path(f).stem, y=1, hidden=hid, **feats(z["sense_csi"][k])))
    return rows


def auc_cv(rows, key, sel=lambda r: True):
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    R = [r for r in rows if r["y"] == 0 or sel(r)]
    m = np.array([r["m"] for r in R])
    X, y = np.stack([r[key] for r in R]), np.array([r["y"] for r in R])
    p = np.zeros(len(y))
    groups = np.unique(m)
    for g in np.array_split(np.random.default_rng(0).permutation(groups), 5):
        te = np.isin(m, g)
        if len(set(y[~te])) < 2:
            continue
        p[te] = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=3000)).fit(X[~te], y[~te]).predict_proba(X[te])[:, 1]
    th = np.quantile(p[y == 0], 0.95)
    return dict(auc=round(float(roc_auc_score(y, p)), 4), recall_at_5pct_fa=round(float(np.mean(p[y == 1] > th)), 4),
                n_person=int(y.sum()), n_empty=int((y == 0).sum()))


def main():
    rows = sim_rows()
    res = {"simulated, all still people": {k: auc_cv(rows, k) for k in ("S4", "S4avg", "S10", "S10hi")},
           "simulated, HIDDEN still people": {k: auc_cv(rows, k, lambda r: r["hidden"]) for k in ("S4", "S4avg", "S10", "S10hi")}}
    out = Path("slam_out/complex_csi/lowfreq_availability.json")
    out.write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
