"""
csi_datasets.py: loader for the 3DO dataset (ESP32 through-wall Wi-Fi CSI, TU Wien) for human detection.

Dataset : https://zenodo.org/records/10925351   (435 MB, CC-BY 4.0; cite Strohmayer & Kampel, ICPR 2024)
Content : 42 five-minute recordings (~1.25 M packets, ~100 packets/s) of ONE person walking / sitting / lying behind
          walls, recorded on three consecutive days, plus three ten-minute EMPTY-room ("background") recordings per day.
          Every packet has a class label: 0 background, 1 walking, 2 sitting, 3 lying (and a 3D position x, y, z).
Layout  : <root>/d1|d2|d3/<kind><n>/csiposreg.csv  (+ csiposreg_complex.npy cache, complex [N, 52])
          kinds: w = walking, s = sitting, l = lying, b = background. CSV columns: data, x, y, z, class.
Parsing : identical to the authors' PyTorch loader (github.com/StrohmayerJ/3DO): the 52 L-LTF subcarriers 6..31 and
          33..58, complex value = real s[2k] + j * imag s[2k-1]; this module uses amplitude only (the paper found it
          generalises best).

Two splitting ideas matter for honest numbers:
  * official split : train = day 1 (sequences 1-3), val = day 1 (4), test day 1 = sequence 5, test day 2, test day 3.
                     Background recordings: b1 -> train, b2 -> val, b3 -> test_d1; all day-2/3 backgrounds -> tests.
  * Days 2 and 3 are the real test: the same room on other days (different furniture/people/noise). Report them separately.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

try:
    import torch
    from torch.utils.data import Dataset as _Base
except ImportError:                                     # numpy-only environments can still load and window the data
    torch = None
    _Base = object

SUBCARRIERS = list(range(6, 32)) + list(range(33, 59))     # 52 L-LTF subcarriers, as in the authors' loader
N_SC = len(SUBCARRIERS)
CLASS_NAMES = ["background", "walking", "sitting", "lying"]
KIND_TO_CLASS = {"b": 0, "w": 1, "s": 2, "l": 3}


# ------------------------------------------------------------------ parsing
def csi_layout(layout=None):
    """Byte layout of a raw ESP32 CSI buffer (12 Dec 2026):
    'espressif'  each subcarrier k = (imaginary s[2k], real s[2k+1]): Espressif's documented layout. Verified on 3DO
                 and HALOC: the always-zero bytes are 0-11, 64-65 and 118-127, i.e. whole (2k, 2k+1) pairs of the
                 null subcarriers 0-5, 32 and 59-63.
    'legacy'     (real s[2k], imaginary s[2k-1]): one byte off, as in the 3DO authors' loader; what every model before
                 12 Dec was trained on. Subcarriers 6 and 33 then read an always-zero byte.
    Default: KIROSHI_CSI_LAYOUT, else 'legacy' (so installed models keep their input until retrained)."""
    return layout or os.environ.get("KIROSHI_CSI_LAYOUT", "legacy")


def complex_cache_name(layout=None):
    """3DO per-sequence cache file for this layout (the legacy cache keeps its old name)."""
    return "csiposreg_complex.npy" if csi_layout(layout) == "legacy" else "csiposreg_complex_espressif.npy"


def parse_csi_row(sample: Sequence[float], layout=None) -> np.ndarray:
    """One raw ESP32 packet (list of ints) -> complex64 [52] (see csi_layout)."""
    s = np.asarray(sample, dtype=np.float32)
    k = np.asarray(SUBCARRIERS)
    if csi_layout(layout) == "espressif":
        return (s[2 * k + 1] + 1j * s[2 * k]).astype(np.complex64)
    return (s[2 * k] + 1j * s[2 * k - 1]).astype(np.complex64)


def parse_csi_strings(column) -> np.ndarray:
    """CSV 'data' column ("[1,2,3,...]" strings) -> complex64 [N, 52]."""
    out = np.zeros((len(column), N_SC), dtype=np.complex64)
    for i, txt in enumerate(column):
        out[i] = parse_csi_row(np.array(str(txt).strip()[1:-1].split(","), dtype=np.float32))
    return out


def _read_csv_columns(path: Path, cols: Sequence[str]) -> Dict[str, np.ndarray]:
    try:
        import pandas as pd
        df = pd.read_csv(path, usecols=list(cols))
        return {c: df[c].to_numpy() for c in cols}
    except ImportError:
        import csv
        out: Dict[str, list] = {c: [] for c in cols}
        with open(path, newline="") as f:
            for row in csv.DictReader(f):
                for c in cols:
                    out[c].append(row[c])
        return {c: np.asarray(v) for c, v in out.items()}


# ------------------------------------------------------------------ sequences and splits
@dataclass
class Sequence3DO:
    day: int
    kind: str                       # 'w', 's', 'l' or 'b'
    idx: int
    path: str
    amp: Optional[np.ndarray] = None    # float32 [N, 52], filled by load_sequence()
    cls: Optional[np.ndarray] = None    # int64 [N] per-packet class (0..3)

    @property
    def name(self) -> str:
        return f"d{self.day}/{self.kind}{self.idx}"


def find_sequences(root: str) -> List[Sequence3DO]:
    """Scan <root>/d1,d2,d3 for sequence folders such as w1, s4, l2, b3."""
    seqs = []
    for day in (1, 2, 3):
        d = Path(root) / f"d{day}"
        if not d.is_dir():
            continue
        for p in sorted(d.iterdir()):
            m = re.fullmatch(r"([wslb])(\d+)", p.name)
            if m and p.is_dir():
                seqs.append(Sequence3DO(day, m.group(1), int(m.group(2)), str(p)))
    if not seqs:
        raise FileNotFoundError(f"no d1/d2/d3 sequence folders under '{root}' (expected <root>/d1/w1/csiposreg.csv ...)")
    return seqs


def load_sequence(seq: Sequence3DO) -> Sequence3DO:
    d = Path(seq.path)
    npy, csv = d / complex_cache_name(), d / "csiposreg.csv"
    cols = ["class"] if npy.exists() else ["class", "data"]
    table = _read_csv_columns(csv, cols) if csv.exists() else {}
    if npy.exists():
        amp = np.abs(np.load(npy)).astype(np.float32)
    elif "data" in table:
        amp = np.abs(parse_csi_strings(table["data"])).astype(np.float32)
    else:
        raise FileNotFoundError(f"{d}: need csiposreg_complex.npy or csiposreg.csv with a 'data' column")
    cls = table["class"].astype(np.int64) if "class" in table else np.full(len(amp), KIND_TO_CLASS[seq.kind], np.int64)
    n = min(len(amp), len(cls))
    seq.amp, seq.cls = amp[:n], cls[:n]
    return seq


def official_split(seqs: List[Sequence3DO]) -> Dict[str, List[Sequence3DO]]:
    out: Dict[str, List[Sequence3DO]] = {"train": [], "val": [], "test_d1": [], "test_d2": [], "test_d3": []}
    for s in seqs:
        if s.day == 1:
            if s.kind == "b":
                name = {1: "train", 2: "val"}.get(s.idx, "test_d1")
            else:
                name = "train" if s.idx <= 3 else "val" if s.idx == 4 else "test_d1"
        else:
            name = f"test_d{s.day}"
        out[name].append(s)
    return out


# ------------------------------------------------------------------ windows
def compute_global_stats(seqs: Sequence[Sequence3DO], every: int = 10) -> Dict[str, List[float]]:
    """Per-subcarrier mean/std of log(1 + amplitude) over (subsampled) training packets, for norm='global'."""
    x = np.log1p(np.concatenate([s.amp[::every] for s in seqs]))
    return {"mean": x.mean(0).astype(float).tolist(), "std": x.std(0).astype(float).tolist()}


def normalize_window(w: np.ndarray, norm: str = "rel", stats: Optional[Dict[str, List[float]]] = None) -> np.ndarray:
    """
    w: amplitude [T, 52]  ->  float32 [52, T].
      'rel'    : amplitude / its mean over the window - 1. Keeps HOW MUCH the channel fluctuates (the cue of a moving
                 person) and removes the static level (gain / AGC). Do NOT z-score over time: that erases the cue.
      'global' : (log1p(amplitude) - mean) / std with TRAIN statistics; also keeps static differences (sitting/lying).
    """
    if norm == "rel":
        x = w / (w.mean(axis=0, keepdims=True) + 1e-6) - 1.0
    elif norm == "global":
        x = (np.log1p(w) - np.asarray(stats["mean"], np.float32)[None]) / (np.asarray(stats["std"], np.float32)[None] + 1e-6)
    elif norm == "none":
        x = w
    else:
        raise ValueError(f"unknown norm '{norm}'")
    return np.ascontiguousarray(x.T.astype(np.float32))


class WindowDataset(_Base):
    """
    Sliding windows of `window` consecutive packets inside ONE recording (never across recordings).
    Item: (x [1, 52, T] float32, y int). The label is that of the window's LAST packet (what a real-time system knows).
      task='presence' -> y = 0 empty / 1 person        task='activity' -> y = 0 background / 1 walking / 2 sitting / 3 lying
    """

    def __init__(self, seqs: Sequence[Sequence3DO], window: int = 200, stride: int = 25, task: str = "presence",
                 norm: str = "rel", stats: Optional[Dict[str, List[float]]] = None, augment: bool = False):
        if task not in ("presence", "activity"):
            raise ValueError("task must be 'presence' or 'activity'")
        self.seqs, self.window, self.task, self.norm, self.stats, self.augment = list(seqs), window, task, norm, stats, augment
        rows = []
        for si, s in enumerate(self.seqs):
            if s.amp is None:
                load_sequence(s)
            starts = np.arange(0, len(s.amp) - window + 1, stride)
            rows.append(np.column_stack([np.full(len(starts), si), starts]))
        self.index = np.concatenate(rows).astype(np.int64) if rows else np.zeros((0, 2), np.int64)
        last = self.index[:, 1] + window - 1
        cls = np.array([self.seqs[si].cls[e] for (si, _), e in zip(self.index, last)], dtype=np.int64)
        self.labels = (cls > 0).astype(np.int64) if task == "presence" else cls
        self.seq_ids = self.index[:, 0]
        self.kinds = np.array(["wslb".index(self.seqs[si].kind) for si in self.seq_ids], dtype=np.int64)  # 0 w,1 s,2 l,3 b
        self.days = np.array([self.seqs[si].day for si in self.seq_ids], dtype=np.int64)

    @property
    def n_classes(self) -> int:
        return 2 if self.task == "presence" else 4

    def __len__(self) -> int:
        return len(self.index)

    def __getitem__(self, i: int):
        si, st = self.index[i]
        w = self.seqs[si].amp[st:st + self.window]
        if self.augment:
            rng = np.random.default_rng()
            w = w * rng.uniform(0.8, 1.25)                              # receiver gain differences
        x = normalize_window(w, self.norm, self.stats)
        if self.augment:
            x = x + rng.normal(0.0, 0.01, x.shape).astype(np.float32)   # measurement noise
        x = x[None]                                                      # [1, 52, T]
        y = int(self.labels[i])
        return (torch.from_numpy(x), y) if torch is not None else (x, y)


# ------------------------------------------------------------------ fake data (tests / dry runs)
def make_fake_3do(root: str, n: int = 400, seed: int = 0, csv_data_for: Sequence[str] = ("d1/w1",)) -> None:
    """Tiny 3DO-shaped dataset (same folders/files/columns) so loaders and training can be dry-run offline."""
    rng = np.random.default_rng(seed)
    t = np.arange(n) / 100.0
    for day in (1, 2, 3):
        base_day = rng.uniform(0.9, 1.1)                                  # slow drift between days = domain shift
        for kind, count in (("w", 5), ("s", 5), ("l", 5), ("b", 3)):
            for idx in range(1, count + 1):
                base = rng.uniform(20, 60, N_SC) * base_day
                amp = base[None] * (1 + rng.normal(0, 0.02, (n, N_SC)))
                if kind == "w":
                    amp = amp * (1 + 0.15 * np.sin(2 * np.pi * rng.uniform(1, 2) * t[:, None] + rng.uniform(0, 6.3, N_SC)))
                elif kind in ("s", "l"):
                    amp = amp * (1 + 0.04 * np.sin(2 * np.pi * 0.3 * t[:, None] + rng.uniform(0, 6.3, N_SC)))
                cplx = (amp * np.exp(1j * rng.uniform(0, 6.28, (n, N_SC)))).astype(np.complex64)
                d = Path(root) / f"d{day}" / f"{kind}{idx}"
                d.mkdir(parents=True, exist_ok=True)
                np.save(d / "csiposreg_complex.npy", cplx)
                cls = KIND_TO_CLASS[kind]
                import csv
                with open(d / "csiposreg.csv", "w", newline="") as f:
                    cols = ["data", "x", "y", "z", "class"] if f"d{day}/{kind}{idx}" in csv_data_for else ["x", "y", "z", "class"]
                    wr = csv.writer(f)
                    wr.writerow(cols)
                    for r in range(n):
                        row = []
                        if "data" in cols:
                            s = np.zeros(128, dtype=np.int32)             # inverse of parse_csi_row: real=s[2k], imag=s[2k-1]
                            for k_i, k in enumerate(SUBCARRIERS):
                                s[2 * k], s[2 * k - 1] = int(round(cplx[r, k_i].real)), int(round(cplx[r, k_i].imag))
                            row.append("[" + ",".join(str(int(v)) for v in s) + "]")
                        wr.writerow(row + [0.0, 0.0, 0.0, cls])