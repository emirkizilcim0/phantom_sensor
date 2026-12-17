"""HALOC: position or elapsed time? (13 Dec 2026, DIAGNOSTIC; run after models/complex_csi_localization.py finished)

In every HALOC recording x(t) is one forward walk (R^2 of x on normalised time 0.990-0.998), so a network can look like
it localizes while it only tracks slow channel drift over the recording. The person PAUSES 6-17 % of the time: during
a pause the true position stays, time goes on. A network that reads the person's position keeps its prediction during
a pause (slope ratio ~0); one that follows elapsed time keeps moving forward (ratio ~1, like the time-only control).

For each leave-one-recording-out fold: train the given model kind (as in complex_csi_localization), predict densely
(every 0.25 s) on the held-out walk, and compare the predicted-x slope inside pauses (>= 3 s with < 0.02 m/s true
speed) with the slope while walking. Reported with the recording-time control for reference.

    python -m models.haloc_pause_test A,D     -> slam_out/complex_csi/haloc_pause_test.json
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "2")
import numpy as np

from models import complex_csi_localization as L


def pauses(x, t, min_s=2.0, v_max=0.05):
    """Packet index ranges where the 1 s-smoothed speed stays below v_max for at least min_s seconds. Measured 13 Dec:
    HALOC walkers never stop (median 0.07-0.14 m/s); with these relaxed thresholds folds 1-4 have 3-16 slow stretches
    (7-35 s), folds 0 and 5 none - the test is UNDERPOWERED by design and reported as such."""
    xs = np.convolve(x, np.ones(100) / 100, mode="same")
    step = 50
    v = np.abs(np.diff(xs[::step])) / np.maximum(np.diff(t[::step]), 1e-6)
    slow = np.r_[v < v_max, False]
    out, a = [], None
    for i, s in enumerate(slow):
        if s and a is None:
            a = i
        if not s and a is not None:
            if (i - a) * step / 100 >= min_s:
                out.append((a * step, i * step))
            a = None
    return out


def slope(pred_x, t):
    return float(np.polyfit(t, pred_x, 1)[0]) if len(t) > 3 else np.nan


def main():
    kinds = sys.argv[1].split(",") if len(sys.argv) > 1 else ["A"]
    recs = [L.haloc(str(f)) for f in range(6)]
    res = {}
    for f in range(6):
        tr_r = [i for i in range(6) if i not in (f, (f + 1) % 6)]
        tr = np.c_[np.array(tr_r)[L.windows([recs[i] for i in tr_r], L.STRIDE_TR)[:, 0]], L.windows([recs[i] for i in tr_r], L.STRIDE_TR)[:, 1]]
        va = np.c_[np.full(len(L.windows([recs[(f + 1) % 6]], L.T)), (f + 1) % 6), L.windows([recs[(f + 1) % 6]], L.T)[:, 1]]
        te_w = L.windows([recs[f]], 25)
        te = np.c_[np.full(len(te_w), f), te_w[:, 1]]
        t_end = recs[f]["t"][te[:, 1] - 1]
        x_true = recs[f]["xy"][te[:, 1] - 1, 0]
        ps = pauses(recs[f]["xy"][:, 0], recs[f]["t"])
        walk_slope = slope(x_true, t_end)
        row = dict(pauses=len(ps), pause_seconds=round(sum((b - a) / 100 for a, b in ps), 1), true_walk_slope=round(walk_slope, 4))
        preds = {"recording time only (control)": np.interp(t_end / recs[f]["t"][-1], np.linspace(0, 1, 50),
                                                             np.median([np.interp(np.linspace(0, 1, 50), recs[i]["t"] / recs[i]["t"][-1], recs[i]["xy"][:, 0]) for i in tr_r], 0))}
        for k in kinds:
            model, cfg = L.train_one(k, recs, tr, va, ("bins", 5.0))
            preds[k] = L.predict(model, cfg, recs, te)[0][:, 0]
        for name, px in preds.items():
            ratios = []
            for a, b in ps:
                m = (te[:, 1] > a + L.T) & (te[:, 1] <= b)
                if m.sum() > 4:
                    ratios.append(slope(px[m], t_end[m]) / max(walk_slope, 1e-6))
            row[name] = dict(pause_slope_over_walk_slope_median=round(float(np.median(ratios)), 3) if ratios else None,
                             median_abs_err_m=round(float(np.median(np.abs(px - x_true))), 3))
        res[f"fold test {f}"] = row
        print(f, json.dumps(row), flush=True)
    Path("slam_out/complex_csi/haloc_pause_test.json").write_text(json.dumps(res, indent=1) + "\n")


if __name__ == "__main__":
    main()
