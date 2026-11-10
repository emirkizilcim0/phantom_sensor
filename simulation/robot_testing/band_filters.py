"""
band_filters.py: Butterworth band-pass bank + spectral features + a rule-based
4-class classifier (empty / human / robot / both).

Changes vs. the original version
--------------------------------
1. Classifier is now MACHINE-FIRST. A narrow 20-45 Hz motor line is the one
   thing a human never produces, so if it is present a robot is present.
   Originally "human" was checked first, so any robot whose motion leaked into
   the breath/gait bands was reported as a human and the motor line was ignored.
2. A 4th class (3 = both) was added. When the motor line is present, a human is
   only declared on top of it if the low-frequency motion power exceeds what the
   robot alone produces (calibrated from robot-only windows, or a conservative
   factor over the empty-room threshold if none are available).
3. LineDetector.ratios() also returns "low": absolute 0.2-3 Hz motion power.
   Peak/median line ratios are scale-free, so they cannot tell a weak robot
   movement from a strong human movement; absolute power can.
5. Human-while-robot-present: the robot's own motion swamps the low band, so power alone
   cannot find the human. LineDetector now also returns band powers and the singular-value
   (rank) structure of the CSI motion across subcarriers: one mover is ~rank-1, a second
   mover raises the 2nd component. BothSeparator (logistic regression on these + HF
   ratio) is calibrated from robot-only vs both windows (site-survey style).
6. HF ratio is used as a second ROBOT cue (hf_thr from non-robot windows).
4. Calibration thresholds can be built from separate pools (empty / non-robot /
   robot) so the motor threshold is not polluted by robot windows.
"""
import numpy as np
from scipy import signal

DEFAULT_BANDS = {"breath": (0.2, 0.5), "gait": (1.2, 3.0), "body": (3.0, 15.0), "motor": (20.0, 45.0)}
LOW_BAND = (0.2, 3.0)


def design_sos(fs, bands=DEFAULT_BANDS, order=4):
    out = {}
    for name, (lo, hi) in bands.items():
        hi = min(hi, 0.45 * fs)
        if lo < hi:
            out[name] = signal.butter(order, [lo, hi], btype="bandpass", fs=fs, output="sos")
    return out


class StreamingBandBank:
    def __init__(self, fs=100.0, bands=DEFAULT_BANDS, order=4):
        self.fs, self.bands = fs, bands
        self.sos = design_sos(fs, bands, order)
        self.tau = {b: max(2.0, 3.0 / bands[b][0]) for b in self.sos}
        self.reset()

    def reset(self):
        self.zi = {b: None for b in self.sos}
        self.e = {b: 0.0 for b in self.sos}
        self.n = 0

    def push(self, x):
        x = np.asarray(x, float)
        for b, sos in self.sos.items():
            if self.zi[b] is None:
                self.zi[b] = signal.sosfilt_zi(sos)[:, :, None] * x[0][None, None, :]
            y, self.zi[b] = signal.sosfilt(sos, x, axis=0, zi=self.zi[b])
            p = float((y ** 2).mean())
            a = 1.0 - np.exp(-len(x) / (self.fs * self.tau[b]))
            self.e[b] = p if self.n == 0 else (1.0 - a) * self.e[b] + a * p
        self.n += len(x)
        return dict(self.e)

    @property
    def warm_s(self):
        return self.n / self.fs

    def warmed_up(self, bands=None):
        need = max(self.tau[b] for b in (bands or self.tau))
        return self.warm_s >= need


def window_spectrum(rel_tc, fs=100.0):
    f, P = signal.periodogram(rel_tc, fs=fs, axis=0, window="hann", detrend="constant", scaling="density")
    return f, P.mean(axis=1)


def line_ratio(f, psd, band, ref=None):
    m = (f >= band[0]) & (f <= min(band[1], f[-1]))
    r = ((f >= ref[0]) & (f <= ref[1])) if ref else m
    return float(psd[m].max() / (np.median(psd[r]) + 1e-30))


def band_power(f, psd, band):
    m = (f >= band[0]) & (f <= min(band[1], f[-1]))
    df = float(f[1] - f[0])
    return float(psd[m].sum() * df)


FEAT_BANDS = [(0.2, 0.5), (0.5, 1.2), (1.2, 3.0), (3.0, 8.0), (8.0, 15.0), (20.0, 45.0)]
BP_KEYS = [f"bp_{lo}_{hi}" for lo, hi in FEAT_BANDS]
LINE_BANDS = {"breath": ((0.2, 0.5), (0.7, 1.1)), "gait": ((1.2, 3.0), None), "motor": ((20.0, 45.0), None)}


class LineDetector:
    def __init__(self, fs=100.0, seconds=4.0, bands=LINE_BANDS):
        self.fs, self.n, self.bands = fs, int(seconds * fs), bands
        self.seconds = seconds
        self.lp = signal.butter(4, 5.0, btype="low", fs=fs, output="sos")
        self.reset()

    def reset(self):
        self.buf = None

    def push(self, rel_new):
        x = np.asarray(rel_new, float)
        self.buf = x if self.buf is None else np.vstack([self.buf, x])[-self.n:]

    @property
    def full(self):
        return self.buf is not None and len(self.buf) >= self.n

    def ratios(self):
        f, P = signal.periodogram(self.buf, fs=self.fs, axis=0, window="hann", detrend="constant", scaling="density")
        P = P.mean(axis=1)
        out = {b: line_ratio(f, P, band, ref) for b, (band, ref) in self.bands.items()}
        out["low"] = band_power(f, P, LOW_BAND)      # absolute 0.2-3 Hz motion power
        for key, band in zip(BP_KEYS, FEAT_BANDS):
            out[key] = band_power(f, P, band)
        # rank structure of slow motion across subcarriers (number of movers)
        y = signal.sosfiltfilt(self.lp, self.buf, axis=0)[50:-50]
        y = y - y.mean(axis=0, keepdims=True)
        sv = np.linalg.svd(y, compute_uv=False) ** 2 / len(y)
        tot = float(sv.sum()) + 1e-30
        out["pc1"], out["pc2"] = float(sv[0] / tot), float(sv[1] / tot)
        out["e1"], out["e2"] = float(sv[0]), float(sv[1])
        return out


def feature_vector(r, hf):
    lg = lambda v: np.log10(max(float(v), 1e-12))
    return np.array([lg(r[k]) for k in BP_KEYS] + [lg(r["low"]), lg(r["e1"]), lg(r["e2"]),
                     r["pc1"], r["pc2"], lg(r["gait"]), lg(r["breath"]), lg(hf)])


FEATURE_NAMES = [f"log {k}" for k in BP_KEYS] + ["log low", "log e1", "log e2", "pc1", "pc2",
                                                  "log gait_ratio", "log breath_ratio", "log hf_ratio"]


def feature_auc(Xa, Xb):
    """AUC of each feature for separating class a (low) vs class b (high); 0.5 = useless."""
    from scipy.stats import rankdata
    out = []
    for j in range(Xa.shape[1]):
        ranks = rankdata(np.r_[Xa[:, j], Xb[:, j]])
        u = ranks[len(Xa):].sum() - len(Xb) * (len(Xb) + 1) / 2
        out.append(u / (len(Xa) * len(Xb)))
    return np.array(out)


class BothSeparator:
    """Ridge logistic regression: robot-only (0) vs human+robot (1)."""
    def __init__(self, l2=1.0):
        self.l2 = l2

    def fit(self, Xr, Xb):
        X = np.vstack([Xr, Xb]); y = np.r_[np.zeros(len(Xr)), np.ones(len(Xb))]
        self.mu, self.sd = X.mean(0), X.std(0) + 1e-9
        Z = np.c_[(X - self.mu) / self.sd, np.ones(len(X))]
        sw = np.where(y == 1, 0.5 / len(Xb), 0.5 / len(Xr)) * len(X)      # class balance
        w = np.zeros(Z.shape[1]); R = self.l2 * np.eye(len(w)); R[-1, -1] = 0
        for _ in range(50):
            p = 1 / (1 + np.exp(-np.clip(Z @ w, -30, 30)))
            g = Z.T @ (sw * (p - y)) + R @ w
            H = (Z * (sw * p * (1 - p))[:, None]).T @ Z + R + 1e-6 * np.eye(len(w))
            step = np.linalg.solve(H, g); w -= step
            if np.abs(step).max() < 1e-6: break
        self.w = w
        return self

    def prob(self, r, hf):
        z = np.r_[(feature_vector(r, hf) - self.mu) / self.sd, 1.0]
        return float(1 / (1 + np.exp(-np.clip(z @ self.w, -30, 30))))


def _q(vals, q):
    return float(np.quantile(np.asarray(vals, float), q))


class HumanRobotClassifier:
    """
    Classes: 0 empty, 1 human, 2 robot, 3 both.

    calib_empty    : ratio dicts from CLEAN empty-room windows (required)
    calib_nonrobot : ratio dicts from clean windows with no robot (empty + human-only);
                     used only for the motor threshold (optional)
    calib_robot    : ratio dicts from clean robot-only windows (optional); gives the
                     low-frequency power a robot produces on its own
    """
    NAMES = {0: "empty", 1: "human", 2: "robot", 3: "both"}

    def __init__(self, calib_empty, calib_nonrobot=None, calib_robot=None,
                 q=0.995, margin=1.3, floor=2.0, both_factor=10.0, robot_margin=1.5):
        line = ["breath", "gait", "motor"]
        self.thr = {b: max(floor, margin * _q([r[b] for r in calib_empty], q)) for b in line}
        self.thr["gait"] = max(self.thr["gait"], 3.0)
        self.thr["breath"] = max(self.thr["breath"], 3.0)

        motor_pool = list(calib_empty) + list(calib_nonrobot or [])
        self.thr["motor"] = max(5.0, margin * _q([r["motor"] for r in motor_pool], q))

        self.low_thr = max(1e-12, margin * _q([r["low"] for r in calib_empty], q))
        if calib_robot:
            self.low_robot_thr = max(self.low_thr, robot_margin * _q([r["low"] for r in calib_robot], 0.99))
            self.robot_calibrated = True
        else:
            self.low_robot_thr = both_factor * self.low_thr
            self.robot_calibrated = False
        self.hf_thr = None
        self.sep = None

    def fit_hf(self, hf_nonrobot, margin=1.2):
        """HF ratio above anything seen without a robot -> robot cue."""
        self.hf_thr = margin * float(np.max(hf_nonrobot))

    def fit_separator(self, robot, both, l2=1.0):
        """robot / both = (list_of_ratio_dicts, list_of_hf). Returns per-feature AUC."""
        Xr = np.stack([feature_vector(r, h) for r, h in zip(*robot)])
        Xb = np.stack([feature_vector(r, h) for r, h in zip(*both)])
        self.sep = BothSeparator(l2).fit(Xr, Xb)
        return feature_auc(Xr, Xb)

    def describe(self):
        s = ", ".join(f"{k}>{v:.3g}" for k, v in self.thr.items())
        return (f"[clf] {s}, low>{self.low_thr:.3g}, low_with_robot>{self.low_robot_thr:.3g} "
                f"({'robot-calibrated' if self.robot_calibrated else 'fallback factor'})")

    def classify(self, ratios, hf=None):
        ev = {b: ratios[b] / self.thr[b] for b in ("breath", "gait", "motor")}
        ev["low"] = ratios["low"] / self.low_thr
        ev["low_robot"] = ratios["low"] / self.low_robot_thr

        ev["hf"] = (hf / self.hf_thr) if (hf is not None and self.hf_thr) else 0.0
        robot = ev["motor"] > 1.0 or ev["hf"] > 1.0   # machine cues (25 Hz line OR HF ratio) FIRST
        if robot:
            if self.sep is not None and hf is not None:
                ev["p_both"] = self.sep.prob(ratios, hf)
                human = ev["p_both"] > 0.5
            else:
                human = ev["low_robot"] > 1.0
            return (3 if human else 2), ev
        human = ev["gait"] > 1.0 or ev["breath"] > 1.0 or ev["low"] > 1.0
        return (1 if human else 0), ev