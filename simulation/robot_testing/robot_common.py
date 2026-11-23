"""
robot_common.py: self-contained utilities for the robot/human simulation.
"""
import numpy as np
import torch
from scipy.signal import butter, filtfilt

N_SC = 52

def load_sionna_robot(path, rx=0, window=200, hop=25):
    """Returns (csi_rx, presence, xy, groups, kind) where kind is 0=empty, 1=human, 2=robot, 3=both."""
    d = np.load(path)
    S = np.asarray(d["csi_stream"], np.float32)
    S = S[:, min(rx, S.shape[1] - 1)]
    ses = d["session_t"]
    pres_t = d["present_t"]
    robot_t = d["robot_present_t"] if "robot_present_t" in d.files else np.zeros_like(pres_t)
    xy_t = d["xy_t"]

    wins, lab, pos, grp, kinds = [], [], [], [], []
    for g in np.unique(ses):
        idx = np.flatnonzero(ses == g)
        s_g, p_g, r_g, x_g = S[idx], pres_t[idx], robot_t[idx], xy_t[idx]
        for end in range(window - 1, len(idx), hop):
            lo = end - window + 1
            win = s_g[lo:end + 1].T
            is_h = int(p_g[max(lo, end - 99):end + 1].mean() >= 0.5)
            is_r = int(r_g[max(lo, end - 99):end + 1].mean() >= 0.5)
            seen = np.flatnonzero(p_g[lo:end + 1])
            
            if is_h and is_r: k = 3
            elif is_r: k = 2
            elif is_h: k = 1
            else: k = 0
                
            wins.append(win)
            lab.append(is_h)
            grp.append(int(g))
            kinds.append(k)
            pos.append(x_g[lo + seen[-1]] if is_h and len(seen) else (0.0, 0.0))
            
    csi_rx = np.stack(wins).astype(np.float32)
    presence = np.asarray(lab, int)
    xy = np.asarray(pos, np.float32)
    groups = np.asarray(grp)
    kind = np.asarray(kinds)
    print(f"[data] {len(csi_rx)} windows, T={csi_rx.shape[-1]}; "
          f"empty={int((kind==0).sum())} human={int((kind==1).sum())} robot={int((kind==2).sum())} both={int((kind==3).sum())}")
    return csi_rx, presence, xy, groups, kind


def load_geometry(path):
    d = np.load(path)
    return {
        "tx": np.asarray(d["tx"], float).reshape(-1)[:2] if "tx" in d.files else np.array([0.5, 3.0]),
        "rx": np.asarray(d["rx"], float).reshape(-1)[:2] if "rx" in d.files else np.array([7.0, 3.2]),
        "room": np.asarray(d["room"], float).reshape(-1)[:2] if "room" in d.files else np.array([8.0, 6.0]),
        "wall_x": float(np.asarray(d["wall_x"])) if "wall_x" in d.files else 2.0,
    }


def resample_time(x, n):
    T = x.shape[-1]
    if n == T: return x.T.copy()
    if n < T: return x[:, T - n:].T.copy()
    pos = np.linspace(0, T - 1, n)
    lo = np.floor(pos).astype(int)
    hi = np.minimum(lo + 1, T - 1)
    f = (pos - lo)[None, :]
    return (x[:, lo] * (1 - f) + x[:, hi] * f).T


class DomainAdapter:
    def __init__(self, target_mean=45.0, noise_rel=0.02, agc_rel=0.01, seed=0,
                 lowcut=0.3, highcut=8.0, fs=100.0):
        self.target_mean = target_mean
        self.noise_rel, self.agc_rel = noise_rel, agc_rel
        self.fs = fs
        self.rng = np.random.default_rng(seed)
        self.gain = 1.0
        self._last_hf_energy = 0.0
        nyq = 0.5 * fs
        self._b, self._a = butter(4, [lowcut / nyq, highcut / nyq], btype='band')

    def fit(self, empty_windows):
        self.gain = self.target_mean / float(np.mean(empty_windows))

    def clean(self, w):
        return w * self.gain

    def adapt(self, w, n_t):
        x = resample_time(w * self.gain, n_t)
        if x.shape[0] >= 30:
            x_bp = filtfilt(self._b, self._a, x, axis=0)
            self._last_hf_energy = float(np.std(x - x_bp, axis=0).mean())
        else:
            self._last_hf_energy = 0.0
        x = x * (1.0 + self.rng.normal(0, self.noise_rel, x.shape))
        x = x * (1.0 + self.rng.normal(0, self.agc_rel, (n_t, 1)))
        return np.clip(x, 1e-3, None).astype(np.float32)


class CalibratedDetector:
    def __init__(self, adapter, csi_rx, cal_idx, bg, n_t, hf_veto_ratio=4.4):
        self.bg = bg
        self.adapter = adapter
        self.hf_veto_ratio = hf_veto_ratio
        F = np.stack([self._features(adapter.adapt(csi_rx[i], n_t)) for i in cal_idx])
        self.mu = F.mean(0)
        self.sd = np.maximum(F.std(0), 0.1 * np.abs(self.mu) + 1e-6)
        zc = ((F - self.mu) / self.sd).max(1)
        self.z_thr = max(float(np.quantile(zc, 0.99)), 3.0)
        hf_cal = []
        for i in cal_idx:
            adapter.adapt(csi_rx[i], n_t)
            hf_cal.append(adapter._last_hf_energy)
        self.hf_empty = float(np.mean(hf_cal))
        print(f"[calib] z_thr={self.z_thr:.1f}, hf_empty={self.hf_empty:.4f}, "
              f"veto>={self.hf_veto_ratio * self.hf_empty:.4f}")

    def _features(self, x):
        m = x.mean(0)
        return np.array([np.abs(m - self.bg).mean() / self.bg.mean(),
                         (x.std(0) / (m + 1e-9)).mean(),
                         np.diff(x, axis=0).std() / m.mean()])

    def z(self, x):
        return float(np.max((self._features(x) - self.mu) / self.sd))

    def prob(self, x):
        base = float(1.0 / (1.0 + np.exp(-np.clip((self.z(x) - self.z_thr) / (0.3 * self.z_thr), -50, 50))))
        hf_ratio = self.adapter._last_hf_energy / (self.hf_empty + 1e-9)
        if hf_ratio > self.hf_veto_ratio:
            return 0.0
        return base


def fingerprint_features(x, bg):
    mean = x.mean(0)
    static = (mean - bg) / bg.mean()
    temporal = x.std(0) / (mean + 1e-9)
    derivative = np.abs(np.diff(x, axis=0)).mean(0) / (mean + 1e-9)
    return np.r_[static, temporal, derivative]


class FingerprintLocalizer:
    def __init__(self, bg, k=5):
        self.bg, self.k = bg, k

    def features(self, x):
        return fingerprint_features(x, self.bg)

    def fit(self, F, xy):
        self.mu, self.sd = F.mean(0), F.std(0) + 1e-9
        self.Z, self.xy = (F - self.mu) / self.sd, np.asarray(xy, float)

    def predict(self, x):
        z = (self.features(x) - self.mu) / self.sd
        d = np.linalg.norm(self.Z - z, axis=1)
        nn = np.argsort(d)[:self.k]
        w = 1.0 / (d[nn] + 1e-6)
        return (self.xy[nn] * w[:, None]).sum(0) / w.sum()


def load_ckpt(path, device):
    try:
        return torch.load(path, map_location=device, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=device)


class NNDetector:
    def __init__(self, ckpt_path, device):
        from models.human_detector import HumanDetector
        from models.csi_datasets import normalize_window
        self.ck = ck = load_ckpt(ckpt_path, device)
        cfg = ck["config"]
        self.device = device
        self.model = HumanDetector(cfg["n_classes"], in_channels=1).to(device)
        self.model.load_state_dict(ck["model"])
        self.model.eval()
        self.window = int(cfg["window"])
        self.norm, self.stats = cfg.get("norm", "rel"), cfg.get("stats")
        self._normalize = normalize_window
        self.threshold = 0.5
        for d in (ck, cfg):
            hit = next((k for k in ("threshold", "thr", "best_threshold") if k in d), None)
            if hit:
                self.threshold = float(d[hit])
                break
        print(f"[det] window={self.window} norm={self.norm} threshold={self.threshold:.2f}")

    def features(self, w_tc):
        return np.asarray(self._normalize(w_tc, self.norm, self.stats), np.float32)[None]

    @torch.no_grad()
    def prob(self, feats):
        logits = self.model(torch.from_numpy(feats).to(self.device))
        return (1.0 - torch.softmax(logits, dim=1)[:, 0]).cpu().numpy()
