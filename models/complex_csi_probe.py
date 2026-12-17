"""Complex CSI data-integrity and information audit (13 Dec 2026). DIAGNOSTIC ONLY: the explicit phase, slope,
conjugate-product and ratio computations here are scientific measurements, never inputs of a deployed model.

    python -m models.complex_csi_probe            -> slam_out/complex_csi/audit.json

1. byte layout   which of the 256 bytes are always zero (L-LTF 0-127, HT-LTF 128-255), I/Q pairing check
2. timing        packet interval distribution, gaps, rate per recording
3. phase         per-packet common phase (packet-to-packet change of the mean phasor: uniform = random CFO /
                 offsets), linear phase slope across subcarriers (timing offset) within and across days
4. gain          RSSI steps vs mean amplitude (automatic gain control)
5. complementarity  10 s still-person vs empty windows (3DO): low-frequency (0.15-0.5 Hz) power features from
                 amplitude, from widely-separated relative phase, and both -> logistic regression trained on day 1,
                 tested on days 2 and 3 (are they redundant or complementary for PRESENCE?), plus how much of the
                 relative-phase low-frequency signal a linear map of the amplitude signal explains (R^2).
6. HT-LTF        is the second 128-byte block a second channel estimate, and does it agree with the L-LTF one?
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

os.environ.setdefault("OMP_NUM_THREADS", "2")
D = Path("D:/Capstone Project Datasets/wifi_human_detection_datasets")
DO3 = D / "3DO/3DO/3DO"
HALOC = D / "HALOC/HALOC/HALOC"
OUT = Path("slam_out/complex_csi")
SC = np.r_[np.arange(6, 32), np.arange(33, 59)]


def raw_bytes(csv, n=None):
    t = pd.read_csv(csv, usecols=["data", "local_timestamp", "rssi"], nrows=n)
    b = np.stack([np.array(s.strip()[1:-1].split(","), dtype=np.int16)[:256] for s in t["data"]])
    ts = t.local_timestamp.to_numpy(np.int64)
    return b, np.r_[0, np.cumsum(np.diff(ts) % 2 ** 32)] / 1e6, t.rssi.to_numpy()


def cplx(b, base=0):
    """Espressif pairing: subcarrier k = (imag b[2k], real b[2k+1]) inside the 128-byte block starting at base."""
    k = SC
    return b[:, base + 2 * k + 1].astype(np.float32) + 1j * b[:, base + 2 * k].astype(np.float32)


def byte_layout():
    out = {}
    for name, f in (("3DO d1/s1", DO3 / "d1/s1/csiposreg.csv"), ("HALOC 0", HALOC / "0.csv")):
        b, _, _ = raw_bytes(f, 3000)
        zero = np.flatnonzero((b == 0).all(0))
        out[name] = dict(always_zero_bytes=zero.tolist())
    return out


def timing():
    out = {}
    for f in sorted(DO3.glob("d*/*/csiposreg.csv")) + sorted(HALOC.glob("[0-5].csv")):
        ts = pd.read_csv(f, usecols=["local_timestamp"]).local_timestamp.to_numpy(np.int64)
        dt = (np.diff(ts) % 2 ** 32) / 1e3
        out[str(f.relative_to(D))] = dict(packets=len(ts), rate_hz=round(1000 / float(np.median(dt)), 1),
                                          p99_ms=round(float(np.percentile(dt, 99)), 1), gaps_over_50ms=int((dt > 50).sum()),
                                          max_gap_ms=round(float(dt.max()), 0))
    rates = [v["rate_hz"] for v in out.values()]
    return dict(per_recording=out, rate_range=[min(rates), max(rates)],
                total_gaps_over_50ms=sum(v["gaps_over_50ms"] for v in out.values()))


def phase_stats(h):
    """Common phase rotation and linear phase slope statistics of complex CSI [N, 52]."""
    mean_phasor = h.mean(1)
    dphi = np.angle(mean_phasor[1:] * np.conj(mean_phasor[:-1]))
    R = float(np.abs(np.mean(np.exp(1j * dphi))))                      # 1: stable, 0: uniform random
    ph = np.unwrap(np.angle(h), axis=1)
    x = SC - 32.0
    slope = np.polyfit(x, ph.T, 1)[0]                                   # rad per subcarrier, per packet
    return dict(common_phase_step_resultant=round(R, 3), common_phase_step_std_rad=round(float(np.std(dphi)), 3),
                slope_median=round(float(np.median(slope)), 4), slope_iqr=round(float(np.subtract(*np.percentile(slope, [75, 25]))), 4))


def phase_and_gain():
    out = {}
    for day in ("d1", "d2", "d3"):
        for kind in ("b1", "s1", "w1"):
            f = DO3 / day / kind / "csiposreg.csv"
            b, t, rssi = raw_bytes(f, 6000)
            h = cplx(b)
            amp = np.abs(h).mean(1)
            st = phase_stats(h)
            steps = np.flatnonzero(np.diff(rssi) != 0)
            st.update(rssi_values=sorted(set(rssi.tolist()))[:6], rssi_changes=int(len(steps)),
                      amp_vs_rssi_corr=round(float(np.corrcoef(amp, rssi)[0, 1]), 3) if rssi.std() > 0 else None)
            out[f"{day}/{kind}"] = st
    return out


def lowfreq_features(h, t):
    """Per 10 s window: 0.15-0.5 Hz power per amplitude subcarrier (52) and per wide relative-phase pair (26)."""
    mag = np.abs(h)
    unit = h / np.maximum(mag, 1e-8)
    wide = unit[:, 26:] * unit[:, :26].conj()
    freqs = np.arange(0.15, 0.51, 0.05)
    k = np.hanning(len(t))[:, None] * np.exp(2j * np.pi * freqs[None] * (t - t[0])[:, None])     # [T, F]
    a = mag / (mag.mean(0) + 1e-9)
    pa = (np.abs(k.T @ (a - a.mean(0))) ** 2).mean(0)
    pw = (np.abs(k.T @ (wide - wide.mean(0))) ** 2).mean(0)
    return np.log10(pa + 1e-9), np.log10(pw + 1e-9)


def lowpass_r2(h, t):
    """R^2 of the wide relative-phase low-frequency signal predicted linearly from the amplitude low-frequency signal
    (ridge, within one window): ~1 = the relative phase repeats what the amplitude says."""
    from scipy.signal import butter, sosfiltfilt
    fs = 1 / np.median(np.diff(t))
    sos = butter(2, [0.15, 0.5], btype="bandpass", fs=fs, output="sos")
    mag = np.abs(h)
    unit = h / np.maximum(mag, 1e-8)
    wide = np.angle(unit[:, 26:] * unit[:, :26].conj())
    A = sosfiltfilt(sos, mag / (mag.mean(0) + 1e-9) - 1, axis=0)
    W = sosfiltfilt(sos, np.unwrap(wide, axis=0), axis=0)
    n = len(A) // 2                                                   # fit on the first half, score on the second
    lam = 1e-3 * np.trace(A[:n].T @ A[:n]) / A.shape[1]
    coef = np.linalg.solve(A[:n].T @ A[:n] + lam * np.eye(A.shape[1]), A[:n].T @ W[:n])
    res = W[n:] - A[n:] @ coef
    return float(1 - res.var() / (W[n:].var() + 1e-12))


def complementarity():
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    rows, r2 = [], []
    for day in ("d1", "d2", "d3"):
        for f in sorted((DO3 / day).glob("[bsl]*/csiposreg.csv")):
            h = np.load(f.parent / "csiposreg_complex_espressif.npy")
            tab = pd.read_csv(f, usecols=["class", "local_timestamp"])
            ts = tab.local_timestamp.to_numpy(np.int64)
            t = np.r_[0, np.cumsum(np.diff(ts) % 2 ** 32)] / 1e6
            cls = tab["class"].to_numpy()
            kind = f.parent.name[0]
            for start in np.arange(0, t[-1] - 10, 10):
                i = np.flatnonzero((t >= start) & (t < start + 10))
                if len(i) < 800 or (cls[i] != cls[i][0]).any():
                    continue
                person = cls[i][0] != 0
                if person != (kind != "b"):
                    continue
                fa, fw = lowfreq_features(h[i], t[i])
                rows.append(dict(day=day, kind=kind, y=person, fa=fa, fw=fw))
                if person and len(r2) < 300 and start % 30 == 0:
                    r2.append(lowpass_r2(h[i], t[i]))
    res = dict(windows={d: int(sum(r["day"] == d for r in rows)) for d in ("d1", "d2", "d3")},
               r2_relative_phase_from_amplitude=dict(median=round(float(np.median(r2)), 3),
                                                     p25=round(float(np.percentile(r2, 25)), 3), n=len(r2)))
    tr = [r for r in rows if r["day"] == "d1"]
    for test_day in ("d2", "d3"):
        te = [r for r in rows if r["day"] == test_day]
        for name, fn in (("amplitude", lambda r: r["fa"]), ("relative phase", lambda r: r["fw"]),
                         ("both", lambda r: np.r_[r["fa"], r["fw"]])):
            m = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=3000))
            m.fit(np.stack([fn(r) for r in tr]), [r["y"] for r in tr])
            p = m.predict_proba(np.stack([fn(r) for r in te]))[:, 1]
            y = np.array([r["y"] for r in te])
            th = np.quantile(p[~y], 0.95)
            still = np.array([r["kind"] in "sl" for r in te])
            res[f"train d1 -> test {test_day}: {name}"] = dict(auc=round(float(roc_auc_score(y, p)), 4),
                                                               still_recall_at_5pct_fa=round(float(np.mean(p[y & still] > th)), 4))
    return res


def ht_ltf():
    b, _, _ = raw_bytes(DO3 / "d1/s1/csiposreg.csv", 3000)
    zero_hi = np.flatnonzero((b[:, 128:] == 0).all(0)) + 128
    l = np.abs(cplx(b, 0))
    hcs = np.abs(cplx(b, 128))
    corr = [float(np.corrcoef(l[:, k], hcs[:, k])[0, 1]) for k in range(52)]
    return dict(always_zero_bytes_in_second_block=zero_hi.tolist(),
                amplitude_corr_L_vs_HT_same_index_median=round(float(np.nanmedian(corr)), 3),
                note="If the second block is the HT-LTF estimate, its subcarrier order may differ; correlation near 1 "
                     "means it repeats the L-LTF information")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    res = dict(byte_layout=byte_layout(), timing=timing(), phase_and_gain=phase_and_gain(), ht_ltf=ht_ltf(),
               complementarity_presence=complementarity())
    (OUT / "audit.json").write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps({k: v for k, v in res.items() if k != "timing"}, indent=1))
    print("timing:", res["timing"]["rate_range"], "gaps>50ms total", res["timing"]["total_gaps_over_50ms"])


if __name__ == "__main__":
    main()
