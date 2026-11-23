"""
sionna_common.py: single source of truth for loading Sionna data, adapting it to the 3DO-trained models,
and splitting it. Both train_dat_offline.py and simulate_sionna_slam.py import this, so they cannot drift apart.

Canonical layout everywhere: csi_rx is (N, 52, T)  (subcarriers, time).  Models get time-major (T, 52) windows.
"""
import numpy as np
import torch

N_SC = 52


# ---------------------------------------------------------------- data
def load_sionna(path, rx=0, strength=1.0, window=200, hop=50, return_groups=False):
    """Returns csi_rx (N, 52, T), presence (N,), xy (N, 2) [, groups (N,)].
    v2 datasets (continuous sessions) are cut into sliding windows: label = person present in at least half of the
    last 100 packets, xy = last seen position; groups = session id (session without a person = calibration recording).
    v1 datasets (independent windows) are returned as they are, groups = None."""
    d = np.load(path)
    groups = None
    if "csi_stream" in d.files:
        S = np.asarray(d["csi_stream"], np.float32)
        S = S[:, min(rx, S.shape[1] - 1)]                               # (n_total, 52)
        ses, pres_t, xy_t = d["session_t"], d["present_t"], d["xy_t"]
        wins, lab, pos, grp = [], [], [], []
        for g in np.unique(ses):
            idx = np.flatnonzero(ses == g)
            s_g, p_g, x_g = S[idx], pres_t[idx], xy_t[idx]
            for end in range(window - 1, len(idx), hop):
                lo = end - window + 1
                present = int(p_g[max(lo, end - 99):end + 1].mean() >= 0.5)
                seen = np.flatnonzero(p_g[lo:end + 1])
                wins.append(s_g[lo:end + 1].T)                          # (52, window)
                lab.append(present); grp.append(int(g))
                pos.append(x_g[lo + seen[-1]] if present and len(seen) else (0.0, 0.0))
        csi_rx = np.stack(wins).astype(np.float32)
        presence, xy, groups = np.asarray(lab, int), np.asarray(pos, np.float32), np.asarray(grp)
    else:
        csi = d["csi"]
        if np.iscomplexobj(csi):
            csi = np.abs(csi)
        csi = csi.astype(np.float32)
        assert csi.ndim == 4, f"expected (N, n_rx, 52, T), got {csi.shape}"
        if csi.shape[2] != N_SC and csi.shape[3] == N_SC:      # (N, n_rx, T, 52) -> (N, n_rx, 52, T)
            csi = csi.transpose(0, 1, 3, 2)
        assert csi.shape[2] == N_SC, f"cannot find the 52-subcarrier axis in {csi.shape}"
        presence = (np.asarray(d["presence"]) > 0.5).astype(int)
        xy = np.asarray(d["xy"], np.float32)
        csi_rx = csi[:, min(rx, csi.shape[1] - 1)].copy()
    if strength != 1.0 and (presence == 0).any():
        E = csi_rx[presence == 0].mean(axis=(0, 2))[:, None]           # (52, 1) empty-room spectrum
        p = presence == 1
        csi_rx[p] = np.maximum(E + strength * (csi_rx[p] - E), 1e-12)   # scale the person's effect (magnitude blend)
        print(f"[data] person effect scaled by {strength:.2f}")
    extra = f", {len(np.unique(groups))} sessions (hop {hop})" if groups is not None else ""
    print(f"[data] {len(csi_rx)} windows, layout (52, T={csi_rx.shape[-1]}); present {presence.sum()} / empty {(1 - presence).sum()}{extra}")
    return (csi_rx, presence, xy, groups) if return_groups else (csi_rx, presence, xy)


def amplitude_report(csi_rx, presence):
    e, p = csi_rx[presence == 0], csi_rx[presence == 1]
    if len(e) == 0 or len(p) == 0:
        return
    print(f"[data] raw amplitude  empty: mean {e.mean():.3e} std {e.std():.3e} | present: mean {p.mean():.3e} std {p.std():.3e}")
    ratio = float(p.mean() / max(e.mean(), 1e-30))
    if not 0.2 < ratio < 5.0:
        print(f"[WARNING] present/empty mean amplitude ratio is {ratio:.2g}. The classes live on different amplitude scales, "
              f"which is a generator bug (e.g. a clip applied only to human windows). Regenerate the dataset.")
    dynamics_report(csi_rx, presence)


def dynamics_report(csi_rx, presence):
    """Does a simulated person change the channel in the way the 3DO-trained models look at it?
    The real-data detector mostly sees TEMPORAL fluctuation (motion). A static ray-traced snapshot has almost none."""
    e, p = csi_rx[presence == 0], csi_rx[presence == 1]
    if not len(e) or not len(p):
        return
    cv = lambda a: float((a.std(axis=-1) / (a.mean(axis=-1) + 1e-30)).mean())
    bg = e.mean(axis=(0, 2))
    shift = lambda a: float((np.abs(a.mean(axis=-1) - bg) / bg.mean()).mean())
    print(f"[data] temporal fluctuation inside a window (std/mean over time): empty {cv(e):.4f} vs present {cv(p):.4f}")
    print(f"[data] static spectrum change vs empty background:               empty {shift(e):.4f} vs present {shift(p):.4f}")
    if cv(p) < 1.5 * cv(e):
        print("[diag] present windows are NOT more dynamic than empty ones: a model that detects motion has nothing to detect here.")


def split_indices(presence, xy, seed=0, val_frac=0.2, test_frac=0.2, groups=None):
    """Deterministic split. With sessions (groups) whole sessions go to one split, so overlapping windows never
    straddle train/test; the person-free calibration session always goes to train. Without sessions, person windows
    are split BY POSITION and empty windows individually."""
    rng = np.random.default_rng(seed)
    out = {"train": [], "val": [], "test": []}
    if groups is not None:
        allg = list(np.unique(groups))
        ids = [g for g in allg if presence[groups == g].sum() > 0]
        n = len(ids)
        if n < 3:
            print(f"[WARNING] only {n} sessions with a person: need at least 3 for train/val/test (--sessions in the generator)")
        nt, nv = max(1, round(n * test_frac)), max(1, round(n * val_frac))
        for rank, k in enumerate(rng.permutation(n)):
            out["test" if rank < nt else "val" if rank < nt + nv else "train"].extend(np.flatnonzero(groups == ids[k]).tolist())
        for g in allg:
            if g not in ids:
                out["train"].extend(np.flatnonzero(groups == g).tolist())
        return {k: np.array(sorted(v), dtype=np.int64) for k, v in out.items()}

    def assign(groups):
        n = len(groups)
        nt, nv = max(1, round(n * test_frac)), max(1, round(n * val_frac))
        for rank, g in enumerate(rng.permutation(n)):
            out["test" if rank < nt else "val" if rank < nt + nv else "train"].extend(groups[g].tolist())

    pres = np.flatnonzero(presence == 1)
    if len(pres):
        _, inv = np.unique(np.round(xy[pres], 3), axis=0, return_inverse=True)
        inv = inv.ravel()
        assign([pres[inv == k] for k in range(inv.max() + 1)])
    assign([np.array([i]) for i in np.flatnonzero(presence == 0)])
    return {k: np.array(sorted(v), dtype=np.int64) for k, v in out.items()}


# ---------------------------------------------------------------- domain adaptation
def resample_time(x, n):
    """(52, T) -> (n, 52). n == T: as is. n < T: keep the most recent n packets (real-time dynamics preserved).
    n > T: linear interpolation along TIME (this STRETCHES the dynamics, so prefer generating windows >= model window)."""
    T = x.shape[-1]
    if n == T:
        return x.T.copy()
    if n < T:
        return x[:, T - n:].T.copy()
    pos = np.linspace(0, T - 1, n)
    lo = np.floor(pos).astype(int)
    hi = np.minimum(lo + 1, T - 1)
    f = (pos - lo)[None, :]
    return (x[:, lo] * (1 - f) + x[:, hi] * f).T


class DomainAdapter:
    """One global gain (fit on empty windows) + measurement noise. Nothing here depends on the individual
    window, so the person's effect on the channel is preserved."""

    def __init__(self, target_mean=45.0, noise_rel=0.02, agc_rel=0.01, seed=0):
        self.target_mean, self.noise_rel, self.agc_rel = target_mean, noise_rel, agc_rel
        self.rng = np.random.default_rng(seed)
        self.gain = 1.0

    def fit(self, empty_windows):
        self.gain = self.target_mean / float(np.mean(empty_windows))

    def clean(self, w):
        return w * self.gain

    def adapt(self, w, n_t):                       # w: (52, T)  ->  (n_t, 52) float32
        x = resample_time(w * self.gain, n_t)
        x = x * (1.0 + self.rng.normal(0, self.noise_rel, x.shape))
        x = x * (1.0 + self.rng.normal(0, self.agc_rel, (n_t, 1)))
        return np.clip(x, 1e-3, None).astype(np.float32)


def fit_adapter(csi_rx, presence, splits, target_mean=45.0, noise=0.02, agc=0.01, seed=0):
    """Fit gain + background on TRAIN empty windows only (the 'empty-room recording')."""
    tr_empty = np.array([i for i in splits["train"] if presence[i] == 0])
    adapter = DomainAdapter(target_mean, noise, agc, seed)
    adapter.fit(csi_rx[tr_empty])
    bg = adapter.clean(csi_rx[tr_empty]).mean(axis=(0, 2)).astype(np.float32)      # (52,)
    print(f"[adapt] gain {adapter.gain:.3g}; background mean {bg.mean():.1f} (from {len(tr_empty)} empty train windows)")
    return adapter, bg


# ---------------------------------------------------------------- checkpoints / detector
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
        self.threshold, src = 0.5, "default"
        for where, d in (("ckpt", ck), ("config", cfg)):
            hit = next((k for k in ("threshold", "thr", "best_threshold") if k in d), None)
            if hit:
                self.threshold, src = float(d[hit]), f"{where}[{hit!r}]"
                break
        print(f"[det] window={self.window} norm={self.norm} threshold={self.threshold:.2f} (from {src})")

    def features(self, w_tc):                      # (T, 52) -> (1, 52, T)
        return np.asarray(self._normalize(w_tc, self.norm, self.stats), np.float32)[None]

    @torch.no_grad()
    def prob(self, feats):                         # (B, 1, 52, T) -> (B,)   score = 1 - P(class 0), as in training
        logits = self.model(torch.from_numpy(feats).to(self.device))
        return (1.0 - torch.softmax(logits, dim=1)[:, 0]).cpu().numpy()


def adapt_batchnorm(model, feats, device, bs=64):
    """AdaBN test-time adaptation: re-estimate BatchNorm statistics on unlabeled target-domain inputs.
    Weights are untouched and nothing is saved to disk."""
    bns = [m for m in model.modules() if isinstance(m, torch.nn.modules.batchnorm._BatchNorm)]
    if not bns:
        return 0
    model.eval()
    for m in bns:
        m.reset_running_stats(); m.momentum = None; m.train()
    with torch.no_grad():
        for i in range(0, len(feats), bs):
            model(torch.from_numpy(feats[i:i + bs]).to(device))
    for m in bns:
        m.eval()
    return len(bns)


def load_geometry(path):
    """TX/RX/room geometry stored in the dataset (older datasets fall back to the original layout)."""
    d = np.load(path)
    g = {"tx": np.array([0.5, 3.0]), "rx": np.array([7.0, 3.2]), "room": np.array([8.0, 6.0]), "wall_x": 2.0}
    for k in ("tx", "rx", "room"):
        if k in d.files:
            g[k] = np.asarray(d[k], float).reshape(-1)[:2]
    if "wall_x" in d.files:
        g["wall_x"] = float(np.asarray(d["wall_x"]))
    return g


def inside_frame(xy_world, frame, s, R, t):
    """True where a Sionna-world point lies inside the localizer's frame (room->world is s*R@room + t)."""
    xy = np.atleast_2d(np.asarray(xy_world, float))
    r = (R.T @ ((xy - t).T / s)).T
    return (np.abs(r[:, 0] - frame.cx) <= frame.half) & (np.abs(r[:, 1] - frame.cy) <= frame.half)


def calibration_features(x, bg):
    """Background deviation, temporal coefficient of variation and fast variation."""
    m = x.mean(0)
    return np.array([np.abs(m - bg).mean() / bg.mean(),
                     (x.std(0) / (m + 1e-9)).mean(),
                     np.diff(x, axis=0).std() / m.mean()])


def fingerprint_features(x, bg):
    return (x.mean(0) - bg) / bg.mean()


class CalibratedDetector:
    """Presence detector with NO training: it learns what the CURRENT environment looks like empty (the calibration
    recording) and flags windows that deviate. Features: static spectrum change vs the empty background, temporal
    fluctuation, fast-motion energy; each is z-scored against the empty windows. Works in any room by construction."""

    def __init__(self, adapter, csi_rx, cal_idx, bg, n_t):
        self.bg = bg
        F = np.stack([self._features(adapter.adapt(csi_rx[i], n_t)) for i in cal_idx])
        self.mu = F.mean(0)
        self.sd = np.maximum(F.std(0), 0.1 * np.abs(self.mu) + 1e-6)
        zc = ((F - self.mu) / self.sd).max(1)
        self.z_thr = max(float(np.quantile(zc, 0.99)), 3.0)

    def _features(self, x):                                   # x: (T, 52)
        return calibration_features(x, self.bg)

    def z(self, x):
        return float(np.max((self._features(x) - self.mu) / self.sd))

    def prob(self, x):                                        # 0.5 exactly at the calibrated threshold
        return float(1.0 / (1.0 + np.exp(-np.clip((self.z(x) - self.z_thr) / (0.3 * self.z_thr), -50, 50))))


def window_fraction(path, window=200, hop=50):
    """Fraction of each window's packets in which the person is present, aligned with load_sionna(..., window, hop).
    0 < fraction < 1 means the window straddles an enter/leave moment. None for old window datasets."""
    d = np.load(path)
    if "csi_stream" not in d.files:
        return None
    ses, pres_t = d["session_t"], d["present_t"]
    out = []
    for g in np.unique(ses):
        p = pres_t[ses == g]
        for end in range(window - 1, len(p), hop):
            out.append(p[end - window + 1:end + 1].mean())
    return np.asarray(out)


class FingerprintLocalizer:
    """Site-survey localizer. A short walk with KNOWN positions in the new room is turned into a fingerprint database
    (static spectrum change vs the empty background); a window is localized by its k nearest fingerprints.
    This is calibration in the room, not offline training on other data."""

    def __init__(self, bg, k=5):
        self.bg, self.k = bg, k

    def features(self, x):                                   # x: (T, 52) adapted window -> (52,)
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
