"""Reference-free Wi-Fi network (v3): is a PERSON moving near the Tx -> robot link? No empty recording,
and devices (fans, motors, moving machines) are told apart from people by frequency.

The network sees only the latest 4 s of CSI (400 packets x 52 subcarriers at 100 Hz) while the robot
stands still. Nothing about the room is needed.

Frequency-domain separation (new in v3)
---------------------------------------
A walking person changes the channel over a broad, irregular spread of low frequencies (body sway,
gait, limb motion: roughly 0.3-12 Hz). A device does something else:
* a motor or fan spins at a fixed rate: a sharp, steady line at 15-45 Hz plus harmonics;
* a slow ceiling fan's blades pass at 1.5-8 Hz: inside the human band, but as a narrow line, not a spread;
* an oscillating fan or a moving machine (robot vacuum) adds slow motion, together with a motor line.
So the input is split into frequency bands with 4th-order Butterworth band-pass filters (zero phase):

    0.3-1.2 Hz   slow body motion          1.2-3 Hz    walking rhythm
    3-12 Hz      body and limb motion      15-45 Hz    motors and fans (kept as its envelope)

and the window's power spectrum (0.25-50 Hz, 0.25 Hz bins, mean and max over subcarriers) goes into a
second branch, so the network can tell a sharp line (device) from a broad spread (person).

Input normalisation (no reference): log amplitude minus each subcarrier's mean over the window, divided
by the window's own noise level (median absolute packet-to-packet change).

Outputs: P(person), the person's detour from the direct Tx -> Rx line (log(1 + metres)), and an 8-value
embedding. They go into the human presence and localization networks (models/tracking_common.py).

Training data, mixed in every batch: simulated (Sionna) robot stops from the training missions and
measured ESP32 CSI from 3DO day 1. On the fly: ESP32 hardware effects, and simulated devices added to
40% of the windows (with and without a person; a device alone is labelled "nobody").

    python -m models.csi_presence_free train
    python -m models.csi_presence_free evaluate            # with and without devices, v3 against v2
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from scipy import signal
from torch import nn

CHECKPOINT = Path("slam_out/csi_presence_free.pt")
KIND = "csi_presence_free_v3"
WINDOW, HOP, EMB, FS = 400, 25, 8, 100.0
FEATURES = EMB + 1                 # what the tracking networks get besides P(person): link distance + embedding
DATA_3DO = Path(r"D:\Capstone Project Datasets\wifi_human_detection_datasets\3DO\3DO\3DO")
NEAR_LINK = 1.5                    # metres of detour counted as "near the link" in the reports
BANDS = {"slow body": (0.3, 1.2), "gait": (1.2, 3.0), "body": (3.0, 12.0), "motor": (15.0, 45.0)}
SOS = {name: signal.butter(4, band, btype="bandpass", fs=FS, output="sos") for name, band in BANDS.items()}
SPEC_BINS = 200                    # 0.25 .. 50 Hz in 0.25 Hz steps
# Zero-phase Butterworth (the |H|^2 of forward-backward filtering) applied to the window's spectrum:
# the same band-pass response as scipy's sosfiltfilt, computed with one FFT per window.
_F = np.fft.rfftfreq(WINDOW, 1 / FS)
GAIN = {name: np.abs(signal.sosfreqz(sos, worN=_F, fs=FS)[1]) ** 2 for name, sos in SOS.items()}
DEVICE_SHARE = 0.4                 # training windows that get a simulated device


# --------------------------------------------------------------------------- frequency-domain input
def _normalised(windows):
    """[B, 400, 52] amplitudes -> log amplitude minus its mean, over the window's own noise level."""
    x = np.log(np.maximum(np.asarray(windows, np.float64), 1e-9))
    x = x - x.mean(axis=1, keepdims=True)
    noise = np.median(np.abs(np.diff(x, axis=1)), axis=(1, 2), keepdims=True) + 1e-9
    return x / noise


def preprocess_batch(windows):
    """[B, 400, 52] -> (bands [B, 208, 100] at 25 Hz, spectrum [B, 2, 200])."""
    x = _normalised(windows).astype(np.float32)
    b = x.shape[0]
    X = np.fft.rfft(x, axis=1)                                  # [B, 201, 52]
    parts = []
    for name, g in GAIN.items():
        y = np.fft.irfft(X * g[None, :, None].astype(np.float32), n=WINDOW, axis=1)
        if name == "motor":
            y = np.abs(y)                                       # envelope: how strong the 15-45 Hz line is
        parts.append(y.reshape(b, 100, 4, -1).mean(axis=2))     # 100 Hz -> 25 Hz
    bands = np.clip(np.concatenate(parts, axis=2), -30, 30).transpose(0, 2, 1)
    spec = np.abs(np.fft.rfft(x * np.hanning(WINDOW).astype(np.float32)[None, :, None], axis=1)) ** 2
    spec = np.log(spec[:, 1:SPEC_BINS + 1] + 1e-6)
    spec = np.stack([spec.mean(axis=2), spec.max(axis=2)], 1)
    spec = spec - np.median(spec, axis=2, keepdims=True)        # relative to the window's own noise floor
    return bands.astype(np.float32), np.clip(spec, -10, 20).astype(np.float32)


def preprocess(window):
    bands, spec = preprocess_batch(np.asarray(window)[None])
    return bands[0], spec[0]


def band_powers(window):
    """Mean power per band of one window (for the simulator panel): name -> value relative to noise."""
    X = np.fft.rfft(_normalised(np.asarray(window)[None]), axis=1)
    return {name: float(np.mean(np.fft.irfft(X * g[None, :, None], n=WINDOW, axis=1) ** 2)) for name, g in GAIN.items()}


# --------------------------------------------------------------------------- simulated devices
DEVICE_KINDS = ("motor", "slow fan", "oscillating fan", "moving machine")


def make_device(rng, kind=None):
    """Random device parameters. Devices are machines, never people: a device alone is 'nobody'."""
    kind = kind or DEVICE_KINDS[rng.integers(len(DEVICE_KINDS))]
    k = np.arange(52)
    pattern = 0.3 + 0.7 * np.abs(np.cos(2 * np.pi * k / rng.uniform(8, 40) + rng.uniform(0, np.pi)))
    p = dict(kind=kind, depth=float(np.exp(rng.uniform(np.log(0.01), np.log(0.25)))), pattern=pattern,
             harm=np.r_[1.0, rng.uniform(0.2, 0.6), rng.uniform(0.0, 0.3)], phase=rng.uniform(0, 2 * np.pi, (3, 52)),
             wobble=rng.uniform(0.002, 0.01), wobble_hz=rng.uniform(0.05, 0.5))
    if kind == "slow fan":
        p["f0"] = rng.uniform(1.5, 8.0)
    else:
        p["f0"] = rng.uniform(15.0, 45.0)
    if kind == "oscillating fan":
        p["osc_hz"], p["osc_depth"] = rng.uniform(0.05, 0.3), rng.uniform(0.3, 0.8)
    if kind == "moving machine":
        p["move_depth"] = p["depth"] * rng.uniform(1.0, 4.0)
        p["move_seed"] = int(rng.integers(1 << 30))
        p["move_pattern"] = rng.normal(0, 1, 52)
    return p


def device_modulation(p, n, t0=0.0):
    """[n, 52] multiplicative change a device makes to the CSI amplitude, starting at time t0 (s)."""
    t = t0 + np.arange(n) / FS
    f = p["f0"] * (1 + p["wobble"] * np.sin(2 * np.pi * p["wobble_hz"] * t))     # small speed drift
    phase = 2 * np.pi * np.cumsum(f) / FS
    m = np.zeros((n, 52))
    for h, a in enumerate(p["harm"]):
        m += a * np.sin((h + 1) * phase[:, None] + p["phase"][h][None])
    m *= p["depth"] * p["pattern"][None]
    if p["kind"] == "oscillating fan":                                          # the head sweeps left-right
        m *= 1 + p["osc_depth"] * np.sin(2 * np.pi * p["osc_hz"] * t)[:, None]
    if p["kind"] == "moving machine":                                           # slow drive + motor line
        r = np.random.default_rng(p["move_seed"])
        drift = signal.sosfiltfilt(signal.butter(2, [0.2, 1.5], btype="bandpass", fs=FS, output="sos"),
                                   r.normal(0, 1, n + 400))[200:200 + n]
        drift /= np.std(drift) + 1e-9
        m += p["move_depth"] * drift[:, None] * np.tanh(p["move_pattern"])[None]
    return np.exp(m)


def add_device(w, rng, kind=None):
    kind = None if kind == "any" else kind
    return np.asarray(w, np.float64) * device_modulation(make_device(rng, kind), len(w), rng.uniform(0, 100))


def esp32_effects(w, rng, strength=1.0):
    """Hardware effects of a real ESP32 receiver on one [400, 52] amplitude window (training only)."""
    w = np.array(w, np.float64)
    n, k = w.shape
    level = np.mean(w) + 1e-9
    if rng.random() < 0.35 * strength:                                     # automatic gain control step
        at = rng.integers(20, n - 20)
        w[at:] *= np.exp(rng.normal(0, 0.15))
    if rng.random() < 0.7:                                                 # per-packet common gain jitter
        w *= np.exp(rng.normal(0, rng.uniform(0.0, 0.04) * strength, (n, 1)))
    if rng.random() < 0.8:                                                 # thermal / quantisation noise
        w += rng.normal(0, rng.uniform(0.002, 0.03) * strength * level, w.shape)
    if rng.random() < 0.5:                                                 # lost packets: last value held
        keep = rng.random(n) >= rng.uniform(0.0, 0.15) * strength
        keep[0] = True
        w = w[np.maximum.accumulate(np.where(keep, np.arange(n), 0))]
    if rng.random() < 0.3 * strength:                                      # a few broken subcarriers
        bad = rng.choice(k, rng.integers(1, 4), replace=False)
        w[:, bad] *= np.exp(rng.normal(0, 0.3, (n, len(bad))))
    return np.maximum(w, 1e-6)


# --------------------------------------------------------------------------- the network
class CsiPresenceNet(nn.Module):
    """Band branch: 1D convolutions over time on 4 bands x 52 subcarriers. Spectrum branch: 1D
    convolutions over frequency on the window's power spectrum. Both feed the embedding."""

    def __init__(self, sub=52, width=96):
        super().__init__()
        ch = sub * len(BANDS)
        self.conv = nn.Sequential(nn.Conv1d(ch, width, 5, padding=2), nn.GroupNorm(8, width), nn.ReLU(),
                                  nn.Conv1d(width, width, 5, padding=2, stride=2), nn.GroupNorm(8, width), nn.ReLU(),
                                  nn.Conv1d(width, width, 5, padding=4, dilation=2), nn.GroupNorm(8, width), nn.ReLU(),
                                  nn.Conv1d(width, width, 5, padding=2, stride=2), nn.GroupNorm(8, width), nn.ReLU())
        self.spec = nn.Sequential(nn.Conv1d(2, 32, 7, padding=3), nn.GroupNorm(4, 32), nn.ReLU(),
                                  nn.Conv1d(32, 32, 5, padding=2, stride=2), nn.GroupNorm(4, 32), nn.ReLU(),
                                  nn.Conv1d(32, 32, 5, padding=2, stride=2), nn.GroupNorm(4, 32), nn.ReLU())
        self.emb = nn.Sequential(nn.Linear(3 * width + 2 * 32 + 32 * 4, 64), nn.ReLU(), nn.Dropout(0.2),
                                 nn.Linear(64, EMB), nn.Tanh())
        self.out = nn.Linear(EMB, 2)                                          # presence logit, log(1 + detour m)

    def forward(self, bands, spec):
        h = self.conv(bands)
        s = self.spec(spec)                                                   # [B, 32, 50]: 1 Hz per position
        coarse = nn.functional.adaptive_avg_pool1d(s, 4).flatten(1)           # where in frequency the energy is
        e = self.emb(torch.cat([h.mean(-1), h.amax(-1), h.std(-1), s.mean(-1), s.amax(-1), coarse], -1))
        o = self.out(e)
        return o[:, 0], e, nn.functional.softplus(o[:, 1])


def features_of(emb, detour):
    """What the tracking networks get besides P(person): link distance (scaled to about 0..1) + embedding."""
    return np.c_[np.clip(np.asarray(detour) / 2.5, 0, 1.5), np.asarray(emb)].astype(np.float32)


class ReferenceFreeCSI:
    """Runtime wrapper: one call per 0.25 s on the latest 4 s of CSI -> (P(person), 9 features)."""

    def __init__(self, checkpoint=CHECKPOINT):
        cfg = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if cfg.get("kind") != KIND:
            raise ValueError(f"{checkpoint} is not a {KIND} checkpoint: python -m models.csi_presence_free train")
        self.net = CsiPresenceNet(width=cfg.get("width", 96)).eval()
        self.net.load_state_dict(cfg["weights"])
        self.threshold = float(cfg["threshold"])
        self.layout = cfg.get("csi_layout", "legacy")      # ESP32 byte layout of its measured training data

    @torch.no_grad()
    def __call__(self, window):
        b, s = preprocess(window)
        logit, emb, detour = self.net(torch.from_numpy(b)[None], torch.from_numpy(s)[None])
        return float(torch.sigmoid(logit)[0]), features_of(emb.numpy(), detour.numpy())[0]

    @torch.no_grad()
    def batch(self, windows):
        out = [], [], []
        for i in range(0, len(windows), 512):
            b, s = preprocess_batch(np.stack(windows[i:i + 512]))
            logit, emb, detour = self.net(torch.from_numpy(b), torch.from_numpy(s))
            out[0].append(torch.sigmoid(logit).numpy()), out[1].append(emb.numpy()), out[2].append(detour.numpy())
        return np.concatenate(out[0]), features_of(np.concatenate(out[1]), np.concatenate(out[2]))


# --------------------------------------------------------------------------- v2 (for comparison only)
class CsiNetV2(nn.Module):
    """The v2 network (time domain only, averaged to 25 Hz), kept to measure what v3 changes."""

    def __init__(self, sub=52, width=96):
        super().__init__()
        self.conv = nn.Sequential(nn.Conv1d(sub, width, 5, padding=2), nn.GroupNorm(8, width), nn.ReLU(),
                                  nn.Conv1d(width, width, 5, padding=2, stride=2), nn.GroupNorm(8, width), nn.ReLU(),
                                  nn.Conv1d(width, width, 5, padding=4, dilation=2), nn.GroupNorm(8, width), nn.ReLU(),
                                  nn.Conv1d(width, width, 5, padding=2, stride=2), nn.GroupNorm(8, width), nn.ReLU())
        self.emb = nn.Sequential(nn.Linear(3 * width, 64), nn.ReLU(), nn.Dropout(0.2), nn.Linear(64, EMB), nn.Tanh())
        self.out = nn.Linear(EMB, 2)

    def forward(self, x, full=False):
        h = self.conv(x)
        e = self.emb(torch.cat([h.mean(-1), h.amax(-1), h.std(-1)], -1))
        o = self.out(e)
        return (o[:, 0], e, nn.functional.softplus(o[:, 1])) if full else o[:, 0]


class ReferenceFreeCSIv2:
    """The v2 Wi-Fi network behind the same interface as ReferenceFreeCSI (for before/after benchmarks)."""

    def __init__(self, checkpoint):
        cfg = torch.load(checkpoint, map_location="cpu", weights_only=True)
        self.net = CsiNetV2(width=cfg.get("width", 96)).eval()
        self.net.load_state_dict(cfg["weights"])
        self.threshold = float(cfg["threshold"])

    @torch.no_grad()
    def batch(self, windows):
        out = [], [], []
        for i in range(0, len(windows), 512):
            logit, emb, detour = self.net(torch.from_numpy(preprocess_v2(np.stack(windows[i:i + 512]))), True)
            out[0].append(torch.sigmoid(logit).numpy()), out[1].append(emb.numpy()), out[2].append(detour.numpy())
        return np.concatenate(out[0]), features_of(np.concatenate(out[1]), np.concatenate(out[2]))


def preprocess_v2(windows):
    x = np.clip(_normalised(windows), -30, 30)
    return x.reshape(len(x), 100, 4, -1).mean(axis=2).transpose(0, 2, 1).astype(np.float32)


# --------------------------------------------------------------------------- data
class Windows:
    """Windows as (stream, end) indices into packet streams, so nothing is copied."""

    def __init__(self):
        self.streams, self.idx, self.y, self.detour, self.tag = [], [], [], [], []

    def add_stream(self, packets):
        self.streams.append(np.asarray(packets, np.float32))
        return len(self.streams) - 1

    def add(self, stream, end, y, detour=np.nan, tag=""):
        self.idx.append((stream, end)), self.y.append(bool(y)), self.detour.append(detour), self.tag.append(tag)

    def finish(self):
        self.idx, self.y = np.array(self.idx, np.int64).reshape(-1, 2), np.array(self.y)
        self.detour, self.tag = np.array(self.detour, np.float32), np.array(self.tag)
        return self

    def window(self, i):
        s, e = self.idx[i]
        return self.streams[s][e - WINDOW:e]

    def __len__(self):
        return len(self.y)


def mission_windows(names, out=None, empty_refs=True):
    """Simulated robot stops: labels person present + detour from the link, plus the empty recordings."""
    from models.tracking_common import DATA

    out = out or Windows()
    for name in names:
        path = DATA / f"{name}.npz"
        if not path.is_file():
            continue
        with np.load(path) as z:
            sense, empty = z["sense_csi"], z["empty_csi"]
            present, xy, stops, tx = z["sense_human_present"], z["sense_human_xy"], z["stop_patrol_pose"], z["tx"][:2]
            cal_len = z["cal_len"] if "cal_len" in z.files else np.full(len(empty), empty.shape[1])
            sense_len = z["sense_len"] if "sense_len" in z.files else np.full(len(sense), sense.shape[1])
            multi = "people_present_100hz" in z.files and int(z["n_people"]) > 1
            if multi:                                     # several people: anyone there counts
                pp, pxy, t0 = z["people_present_100hz"], z["people_xy_100hz"], z["stops_patrol"][:, 0]
                n_s = sense.shape[1]
                idx = [np.clip(int(a * FS) + np.arange(n_s), 0, len(pp) - 1) for a in t0]
                present = np.stack([pp[i].any(1) for i in idx])
                ppl = [(pp[i], pxy[i]) for i in idx]
        for s in range(len(sense)):
            k = out.add_stream(sense[s, :int(sense_len[s])])
            rx = stops[s][:2]
            for end in range(WINDOW, int(sense_len[s]) + 1, HOP):
                lab = present[s, end - WINDOW:end]
                if (lab != lab[-1]).any():
                    continue
                if multi:
                    here, where = ppl[s][0][end - 1], ppl[s][1][end - 1][ppl[s][0][end - 1]]
                    det = (np.linalg.norm(where - tx, axis=1) + np.linalg.norm(where - rx, axis=1)
                           - np.linalg.norm(rx - tx)) if here.any() else np.array([np.nan])
                    d = float(det.min()) if lab[-1] else np.nan
                else:
                    p = xy[s, end - 1]
                    d = np.linalg.norm(p - tx) + np.linalg.norm(p - rx) - np.linalg.norm(rx - tx) if lab[-1] else np.nan
                out.add(k, end, lab[-1], d, name)
            if empty_refs:
                k = out.add_stream(empty[s, :int(cal_len[s])])
                for end in range(WINDOW, int(cal_len[s]) + 1, HOP):
                    out.add(k, end, False, np.nan, name)
    return out.finish()


def windows_3do(split, stride=50, out=None, root=DATA_3DO):
    """Measured ESP32 windows from 3DO (``split``: train / val / test_d1 / test_d2 / test_d3)."""
    from models.csi_datasets import find_sequences, official_split
    from models.train_physics_3do import read_sequence

    out = out or Windows()
    for seq in official_split(find_sequences(str(root)))[split]:
        packets, present, _ = read_sequence(seq)
        k = out.add_stream(packets)
        for end in range(WINDOW, len(packets) + 1, stride):
            lab = present[end - WINDOW:end]
            if (lab != lab[-1]).any():
                continue
            out.add(k, end, lab[-1], np.nan, f"3DO_{seq.kind}")
    return out.finish()


HALOC = Path(r"D:\Capstone Project Datasets\wifi_human_detection_datasets\HALOC\HALOC\HALOC")


def windows_haloc(files, stride=50, out=None):
    """Measured ESP32 windows from HALOC (one person always walking a corridor: every window is a person)."""
    import pandas as pd

    from models.csi_datasets import csi_layout, parse_csi_strings
    out = out or Windows()
    for f in files:
        suffix = "" if csi_layout() == "legacy" else f"_{csi_layout()}"     # one cache per ESP32 byte layout
        cache = Path("D:/kiroshi_cache") / f"haloc_{f}{suffix}.npy"
        if cache.is_file():
            packets = np.load(cache)
        else:
            packets = np.abs(parse_csi_strings(pd.read_csv(HALOC / f"{f}.csv", usecols=["data"])["data"])).astype(np.float32)
            cache.parent.mkdir(parents=True, exist_ok=True)
            np.save(cache, packets)
        k = out.add_stream(packets)
        for end in range(WINDOW, len(packets) + 1, stride):
            out.add(k, end, True, np.nan, f"HALOC_{f}")
    return out.finish()


def bad_wifi(w, rng):
    """A bad Wi-Fi day (training and stress tests): long packet-loss bursts, interference spikes, gain jumps."""
    w = np.array(w, np.float64)
    n = len(w)
    for _ in range(rng.integers(1, 4)):                                   # lost packets: last value held
        a = rng.integers(0, n - 10)
        w[a:a + rng.integers(10, 60)] = w[a]
    for _ in range(rng.integers(0, 6)):                                   # interference spikes
        w[rng.integers(0, n)] *= np.exp(rng.normal(0, 0.8, w.shape[1]))
    if rng.random() < 0.5:                                                # gain jump
        w[rng.integers(20, n - 20):] *= np.exp(rng.normal(0, 0.3))
    return np.maximum(w, 1e-6)


BAD_WIFI_SHARE = float(__import__("os").environ.get("KIROSHI_BAD_WIFI", "0"))   # training windows that get bad_wifi


def merge(a, b):
    """Two window sets as one (streams renumbered)."""
    out = Windows()
    for ws in (a, b):
        base = len(out.streams)
        out.streams += ws.streams
        for (st, end), y, d, t in zip(ws.idx, ws.y, ws.detour, ws.tag):
            out.add(base + int(st), int(end), y, d, t)
    return out.finish()


def raw(ws, picks, rng=None, strength=1.0, device_share=0.0, device_kind=None):
    """Windows as amplitudes [B, 400, 52], with hardware effects and simulated devices when asked."""
    out = []
    for i in picks:
        w = ws.window(i)
        if device_share and rng.random() < device_share:
            w = add_device(w, rng, device_kind)
        w = esp32_effects(w, rng, strength) if strength else np.asarray(w, np.float64)
        if strength and BAD_WIFI_SHARE and rng.random() < BAD_WIFI_SHARE:
            w = bad_wifi(w, rng)
        out.append(w)
    return np.stack(out)


def tensors(ws, picks, rng=None, strength=1.0, device_share=0.0):
    b, s = preprocess_batch(raw(ws, picks, rng, strength, device_share))
    return (torch.from_numpy(b), torch.from_numpy(s), torch.from_numpy(ws.y[picks].astype(np.float32)),
            torch.from_numpy(ws.detour[picks]))


def scores(prob, y, detour, threshold):
    pred = prob >= threshold
    near = y & (detour <= NEAR_LINK)
    tp, fp, fn = int((pred & y).sum()), int((pred & ~y).sum()), int((~pred & y).sum())
    return dict(windows=int(len(y)), f1=round(2 * tp / max(1, 2 * tp + fp + fn), 4),
                precision=round(tp / max(1, tp + fp), 4), recall=round(tp / max(1, tp + fn), 4),
                accuracy=round(float(np.mean(pred == y)), 4),
                recall_near_link=round(float(np.mean(pred[near])), 4) if near.any() else None,
                false_alarm_when_nobody=round(float(np.mean(pred[~y])), 4) if (~y).any() else None)


def predict(net, ws, device, device_kind=None, seed=0, v2=False):
    """P(person) and detour for every window; ``device_kind`` adds that simulated device to every window."""
    net.eval()
    rng = np.random.default_rng(seed)
    probs, detours = [], []
    with torch.no_grad():
        for i in range(0, len(ws), 512):
            picks = np.arange(i, min(len(ws), i + 512))
            w = raw(ws, picks, rng, 0.0, 1.0 if device_kind else 0.0, device_kind)
            if v2:
                probs.append(torch.sigmoid(net(torch.from_numpy(preprocess_v2(w)).to(device))).cpu().numpy())
                continue
            b, s = preprocess_batch(w)
            logit, _, d = net(torch.from_numpy(b).to(device), torch.from_numpy(s).to(device))
            probs.append(torch.sigmoid(logit).cpu().numpy()), detours.append(d.cpu().numpy())
    return np.concatenate(probs), (np.expm1(np.concatenate(detours)) if detours else None)


def detour_error(pred, ws):
    m = ws.y & np.isfinite(ws.detour)
    return round(float(np.median(np.abs(pred[m] - ws.detour[m]))), 3) if m.any() and pred is not None else None


def best_f1(prob, ws):
    return max(scores(prob, ws.y, ws.detour, th)["f1"] for th in np.arange(0.1, 0.96, 0.05))


def train(args):
    from models.tracking_common import TRAIN, VALIDATION

    torch.manual_seed(11)
    rng = np.random.default_rng(11)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t0 = time.time()
    import os
    extra_tr, extra_va = [], []
    if os.environ.get("KIROSHI_CSI_MULTI") == "1":                         # 6 Dec: multi-person missions too
        jobs = json.loads(Path("slam_out/multi_missions.json").read_text())
        extra_tr = [j["name"] for j in jobs if j["role"] == "train"]
        extra_va = [j["name"] for j in jobs if j["role"] == "validation"]
    if os.environ.get("KIROSHI_CSI_STEP2") == "1":                         # 12 Dec: step 2 missions (breathing people,
        s2 = json.loads(Path("slam_out/step2_missions.json").read_text())    # walk-out leaving, laptop behind walls)
        have = lambda r: [j["name"] for j in s2 if j["role"] == r and Path(f"datasets/robot_rx/{j['name']}.npz").is_file()]
        extra_tr, extra_va = extra_tr + have("train"), extra_va + have("validation")
    sim, sim_val = mission_windows(TRAIN + extra_tr), mission_windows(VALIDATION + extra_va)
    real, real_val = windows_3do("train", stride=25), windows_3do("val", stride=100)
    if os.environ.get("KIROSHI_CSI_HALOC") == "1":                         # 6 Dec: HALOC files 0-3 (val: 4)
        real = merge(real, windows_haloc(["0", "1", "2", "3"], stride=50))
        real_val = merge(real_val, windows_haloc(["4"], stride=200))
    print(f"simulated: {len(sim)} training windows ({sim.y.mean():.0%} person), {len(sim_val)} validation | "
          f"3DO measured: {len(real)} training ({real.y.mean():.0%} person), {len(real_val)} validation "
          f"({time.time() - t0:.0f} s)", flush=True)
    net = CsiPresenceNet(width=args.width).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=1e-3, total_steps=args.epochs * args.steps_per_epoch)
    pos_sim = (~sim.y).sum() / max(1, sim.y.sum())
    pos_real = (~real.y).sum() / max(1, real.y.sum())
    half = args.batch // 2
    best = None

    def make_batch(seed):                       # runs in worker threads (NumPy FFTs release the GIL)
        r = np.random.default_rng(seed)
        a, b = r.integers(0, len(sim), half), r.integers(0, len(real), args.batch - half)
        return tensors(sim, a, r, 1.0, DEVICE_SHARE), tensors(real, b, r, 0.4, DEVICE_SHARE)

    from concurrent.futures import ThreadPoolExecutor
    pool, seeds = ThreadPoolExecutor(4), iter(range(10 ** 9))
    queue = [pool.submit(make_batch, next(seeds)) for _ in range(6)]
    for epoch in range(args.epochs):
        net.train()
        for _ in range(args.steps_per_epoch):
            (ba, sa, ya, da), (bb, sb, yb, _) = queue.pop(0).result()
            queue.append(pool.submit(make_batch, next(seeds)))
            gain = torch.empty(args.batch, 1, 1, device=device).uniform_(0.8, 1.25)
            logit, _, d = net(torch.cat([ba, bb]).to(device) * gain, torch.cat([sa, sb]).to(device))
            y = torch.cat([ya, yb]).to(device)
            w = torch.cat([torch.where(ya > 0, float(pos_sim), 1.0), torch.where(yb > 0, float(pos_real), 1.0)]).to(device)
            loss = (nn.functional.binary_cross_entropy_with_logits(logit, y, reduction="none") * w).mean() / w.mean()
            m = torch.isfinite(da).to(device)
            if m.any():
                loss = loss + 0.5 * nn.functional.smooth_l1_loss(d[:half][m], torch.log1p(da.to(device)[m]), beta=0.2)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
        ps, ds = predict(net, sim_val, device)
        pr, _ = predict(net, real_val, device)
        pd, _ = predict(net, sim_val, device, device_kind="any", seed=epoch)
        f_sim, f_real = best_f1(ps, sim_val), best_f1(pr, real_val)
        f_dev = best_f1(pd, sim_val)
        score = min(f_sim, f_real, f_dev)
        print(f"  epoch {epoch + 1:2d}  loss {loss.item():.3f}  validation best F1: simulated {f_sim:.3f}, "
              f"with devices {f_dev:.3f}, 3DO {f_real:.3f}  ({time.time() - t0:.0f} s)", flush=True)
        if best is None or score > best[0]:
            best = (score, {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}, epoch + 1)
    net.load_state_dict(best[1])
    # Operating point on the robot's simulated validation stops, half of them with a device: the most
    # people found with at most 5% false alarms.
    ps, _ = predict(net, sim_val, device)
    pd, _ = predict(net, sim_val, device, device_kind="any", seed=99)
    prob, y, det = np.r_[ps, pd], np.r_[sim_val.y, sim_val.y], np.r_[sim_val.detour, sim_val.detour]
    grid = np.round(np.arange(0.05, 0.99, 0.01), 2)
    rows = [scores(prob, y, det, th) for th in grid]
    ok = [i for i, r in enumerate(rows) if r["false_alarm_when_nobody"] <= 0.05]
    threshold = float(grid[max(ok, key=lambda i: rows[i]["recall"])] if ok else grid[-1])
    args.checkpoint.parent.mkdir(parents=True, exist_ok=True)
    from models.csi_datasets import csi_layout
    torch.save(dict(kind=KIND, width=args.width, weights=best[1], threshold=threshold, best_epoch=best[2],
                    csi_layout=csi_layout(),
                    bands=BANDS, train=TRAIN + ["3DO day 1 train"], validation=VALIDATION + ["3DO day 1 val"]),
               args.checkpoint)
    print(f"saved {args.checkpoint} (epoch {best[2]}), threshold {threshold}; simulated validation (half with "
          f"devices):", scores(prob, y, det, threshold), flush=True)


def evaluate(args):
    from models.tracking_common import TEST, VALIDATION

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = ReferenceFreeCSI(args.checkpoint)
    net = model.net.to(device)
    old = None
    if args.compare_v2 and Path(args.compare_v2).is_file():
        cfg = torch.load(args.compare_v2, map_location="cpu", weights_only=True)
        old = CsiNetV2(width=cfg.get("width", 96))
        old.load_state_dict(cfg["weights"])
        old, old_th = old.to(device).eval(), float(cfg["threshold"])
    report = dict(checkpoint=str(args.checkpoint), threshold=model.threshold, bands=BANDS,
                  note="4 s windows. 'device alone: reported as a person' = empty windows with that simulated "
                       "device added; 'person found with device' = person windows with it. No empty reference.",
                  results={})
    sets = [(n, mission_windows([n])) for n in TEST]
    sets += [(f"3DO_{s}", windows_3do(s, stride=100)) for s in ("test_d2", "test_d3")]
    for name, ws in sets:
        if not len(ws):
            continue
        prob, det = predict(net, ws, device)
        r = dict(no_device=scores(prob, ws.y, ws.detour, model.threshold))
        r["no_device"]["link_distance_error_m"] = detour_error(det, ws)
        dev = {}
        for kind in DEVICE_KINDS:
            pk, _ = predict(net, ws, device, device_kind=kind, seed=7)
            row = dict(v3_device_alone_reported=round(float(np.mean(pk[~ws.y] >= model.threshold)), 4),
                       v3_person_found_with_device=round(float(np.mean(pk[ws.y] >= model.threshold)), 4))
            if old is not None:
                po, _ = predict(old, ws, device, device_kind=kind, seed=7, v2=True)
                row.update(v2_device_alone_reported=round(float(np.mean(po[~ws.y] >= old_th)), 4),
                           v2_person_found_with_device=round(float(np.mean(po[ws.y] >= old_th)), 4))
            dev[kind] = row
        if old is not None:
            po, _ = predict(old, ws, device, v2=True)
            r["v2_no_device"] = scores(po, ws.y, ws.detour, old_th)
        r["devices"] = dev
        report["results"][name] = r
        print(name, json.dumps(r), flush=True)
    out = args.checkpoint.with_suffix(".evaluation.json")
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"saved {out}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("mode", choices=("train", "evaluate"))
    parser.add_argument("--checkpoint", type=Path, default=CHECKPOINT)
    parser.add_argument("--compare-v2", type=Path, default=Path("slam_out/backup_v3_final/csi_presence_free.pt"))
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--steps-per-epoch", type=int, default=120)
    parser.add_argument("--batch", type=int, default=256)
    parser.add_argument("--width", type=int, default=96)
    args = parser.parse_args()
    torch.set_num_threads(8)
    train(args) if args.mode == "train" else evaluate(args)


if __name__ == "__main__":
    main()
