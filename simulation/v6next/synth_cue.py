"""V6-next synthetic PHYSICAL-CUE control (CPU). Diagnostic control data, never deployment training data.

Purpose: answer "can the architecture and training recipe learn continuous 2-D localization that transfers to unseen
rooms when the received CSI contains a physically consistent person response?" independently of the simulator's
body model. The person is a single point scatterer (bistatic radar equation, spherical wave, exact per-subcarrier
delay) added to the REAL static multipath channel of each E1 room (empty-room render at the same three stops), then
passed through the validated ESP32 impairment port (`e15_lab.impair_t`) and AM1 (`e20_lab.dyn`) exactly like the
rendered data. Robot stops, Tx and the causal LiDAR maps are the real E1 ones.

Control strength is set by physics, not tuned for accuracy:
  amplitude = lambda * sqrt(sigma) / ((4 pi)^1.5 d_tx d_rx) * wall_loss,  sigma = 0.5 m^2 (order of measured human
  RCS at 2.4 GHz), one-way wall loss drawn per mission (not per position) from U[4, 10] dB per pass,
  breathing chest displacement 4 mm at 0.20-0.33 Hz along a random facing direction + 1 cm low-pass sway.
`level` multiplies the amplitude (1.0 = physical; 0.0 = noise-only control: identical pipeline, no person).

The static channel of the simulated empty room is perfectly still (as in the renders), so the ONLY dynamic content is
the person + impairments: the control isolates learning, it does not model environmental clutter.
"""
import glob
import json
from pathlib import Path

import numpy as np

CFR = Path("D:/kiroshi_cache/v6_e1/stage1_E_v6-centreline-2_r1000000_s1_seg10")
FEAT = Path("D:/kiroshi_cache/v6_e1/stage1_features")
FOLDS = Path(__file__).resolve().parents[2] / "slam_out/v6/e1/folds.json"
C0, FC, DF = 299_792_458.0, 2.462e9, 312.5e3
FREQ = FC + (np.arange(52) - 26) * DF
LAM = C0 / FC
# Antenna heights corrected 16 Dec 2026 to the simulator's (s3dis_robot_mission TX_HEIGHT 1.3 m, RX_HEIGHT 0.8 m), which
# produced the E1 static channels used here. D3 and D4 (15 Dec) ran with TXH 1.0 / RXH 0.3: see
# slam_out/v6_next/01_root_cause/HEIGHT_CORRECTION_NOTE.md and reviewed_2026-12-15/synth_cue_D3D4_heights_TX1.0_RX0.3.py.txt
TXH, RXH, PH = 1.3, 0.8, 1.1


def load_links():
    """One link per (room, tx_key): real stops / Tx (route frame), static CFR at the 3 stops, map key, hidden side,
    cluster and fold (E1 cluster folds)."""
    folds = json.loads(FOLDS.read_text())
    room_fold, room_cluster = {}, {}
    for c in folds["clusters"]:
        for r in c["rooms"]:
            room_fold[r], room_cluster[r] = c["fold"], c["cluster"]
    links, side = {}, {}
    for fn in sorted(glob.glob(str(FEAT / "*.npz"))):
        if "maps" in Path(fn).name:
            continue
        z = np.load(fn)
        meta = json.loads(str(z["meta"]))
        room, tk = meta["room"], meta["tx_key"]
        if meta["kind"] == "empty":
            st = np.load(CFR / f"{meta['key']}.npz")["cfr"].mean(1)                # [3, 52] static (empty is still)
            links[(room, tk)] = dict(room=room, tx_key=tk, stops=z["stops"].astype(np.float32), tx=z["tx"].astype(np.float32),
                                     t_end=z["t_end"].astype(np.float32), static=st.astype(np.complex64),
                                     fold=room_fold.get(room, -1), cluster=room_cluster.get(room, room))
        else:
            side.setdefault(room, []).append(float(z["target"][1]))
    out = []
    for (room, tk), L in sorted(links.items()):
        L["hidden_sign"] = float(np.sign(np.mean(side[room]))) if room in side else 1.0
        out.append(L)
    return out


def sample_positions(link, n, rng):
    """n continuous person positions on the hidden side (route frame): x ~ U[-3, 3], |y| ~ U[1.2, 4.0]."""
    x = rng.uniform(-3.0, 3.0, n)
    y = link["hidden_sign"] * rng.uniform(1.2, 4.0, n)
    return np.stack([x, y], 1).astype(np.float32)


def motion(rng, T=1000, fs=100.0):
    """Per-mission person displacement [3 stops, T, 2] (m): breathing along a random facing + low-pass sway.
    One continuous timeline over the three listening windows (the robot travels between them)."""
    face = rng.uniform(0, 2 * np.pi)
    fb, ph = rng.uniform(0.20, 0.33), rng.uniform(0, 2 * np.pi)
    out = []
    for s in range(3):
        t = (np.arange(T) / fs) + s * 13.81
        br = 0.004 * np.sin(2 * np.pi * fb * t + ph)
        w = rng.standard_normal((T + 400, 2))
        k = np.exp(-np.arange(400) / 120.0); k /= k.sum()
        sway = np.stack([np.convolve(w[:, i], k, "valid")[:T] for i in range(2)], 1)
        sway *= 0.01 / (sway.std() + 1e-9)
        out.append(br[:, None] * np.array([np.cos(face), np.sin(face)])[None] + sway)
    return np.stack(out).astype(np.float32)


def person_cfr(link, pos, mot, wall_db, level):
    """[3, T, 52] complex person response (single bistatic scatterer)."""
    p = pos[None, None] + mot                                                  # [3, T, 2]
    tx = np.r_[link["tx"], TXH]
    out = []
    for s in range(3):
        rx = np.r_[link["stops"][s], RXH]
        p3 = np.concatenate([p[s], np.full((p.shape[1], 1), PH)], 1)
        d1 = np.linalg.norm(p3 - tx, axis=1)
        d2 = np.linalg.norm(p3 - rx, axis=1)
        a = level * LAM * np.sqrt(0.5) / ((4 * np.pi) ** 1.5 * d1 * d2) * 10 ** (-wall_db / 20)
        out.append(a[:, None] * np.exp(-2j * np.pi * FREQ[None] * (d1 + d2)[:, None] / C0))
    return np.stack(out)


class SynthSet:
    """P fixed positions per link with one fixed motion realization and wall loss each (like one render per
    position); fresh ESP32 impairment draws per batch. Positions are drawn once from `seed`."""

    def __init__(self, links, P, seed, level=1.0, extra_test_positions=0):
        rng = np.random.default_rng(seed)
        self.links, self.level, self.rows = links, level, []
        for li, L in enumerate(links):
            n = P + extra_test_positions
            pos = sample_positions(L, n, rng)
            for j in range(n):
                self.rows.append(dict(link=li, pos=pos[j], mseed=int(rng.integers(2**31)), wall_db=float(2 * rng.uniform(4, 10)),
                                      heldout_position=j >= P))
        self.target = np.stack([r["pos"] for r in self.rows])
        self.link_of = np.array([r["link"] for r in self.rows])
        self.fold = np.array([links[r["link"]]["fold"] for r in self.rows])
        self.cluster = np.array([links[r["link"]]["cluster"] for r in self.rows])
        self.room = np.array([links[r["link"]]["room"] for r in self.rows])
        self.heldout_position = np.array([r["heldout_position"] for r in self.rows])

    def clean(self, i):
        """[3, 1000, 52] clean CFR of row i (deterministic: recomputed, not cached, to bound memory)."""
        r = self.rows[i]
        L = self.links[r["link"]]
        mot = motion(np.random.default_rng(r["mseed"]))
        return (L["static"][:, None, :] + person_cfr(L, r["pos"], mot, r["wall_db"], self.level)).astype(np.complex64)

    def context(self, idx):
        S = np.stack([self.links[self.link_of[i]]["stops"] for i in idx])
        TX = np.stack([self.links[self.link_of[i]]["tx"] for i in idx])
        TE = np.stack([self.links[self.link_of[i]]["t_end"] for i in idx])
        rooms = [self.room[i] for i in idx]
        return S, TX, TE, rooms

    def level_db(self, i):
        """Diagnostic: person dynamic power relative to static power (dB) for row i."""
        h = self.clean(i).astype(np.complex128)
        return float(10 * np.log10(np.mean(np.abs(h - h.mean(1, keepdims=True)) ** 2) / np.mean(np.abs(h.mean(1)) ** 2)))
