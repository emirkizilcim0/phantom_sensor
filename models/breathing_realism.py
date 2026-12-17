"""Task 3 check (13 Dec 2026): does the simulator's breathing / micro-motion produce Wi-Fi variation like real still
people do? Compares 10 s CSI amplitude spectra of STILL people vs EMPTY rooms, simulated vs measured.

measured   3DO (real ESP32, Espressif byte layout): sitting + lying sequences vs empty-room sequences, all 3 days
simulated  step-2 missions: patrol stops where the person stays within 0.3 m (breathing + micro-motion) vs stops
           where nobody is there

Per 10 s window: amplitude normalised per subcarrier (no reference), detrended, power spectrum averaged over
subcarriers; band powers in 0.15-0.5 Hz (breathing), 0.5-2 Hz (small body motion), 2-12 Hz, 15-45 Hz (noise floor).
Reported: median band power still / empty (how much a still person raises each band) and the breathing band
relative to the noise floor.

    KIROSHI_CSI_LAYOUT=espressif python -m models.breathing_realism   -> slam_out/breathing_realism.json
"""
from __future__ import annotations

import glob
import json
from pathlib import Path

import numpy as np

FS, N = 100, 1000
BANDS = {"breathing 0.15-0.5 Hz": (0.15, 0.5), "small motion 0.5-2 Hz": (0.5, 2.0), "body 2-12 Hz": (2.0, 12.0),
         "floor 15-45 Hz": (15.0, 45.0)}


def band_powers(amp):
    x = amp / (amp.mean(0) + 1e-9) - 1.0
    from scipy.signal import detrend
    x = detrend(x, axis=0)
    spec = (np.abs(np.fft.rfft(x * np.hanning(len(x))[:, None], axis=0)) ** 2).mean(1)
    f = np.fft.rfftfreq(len(x), 1 / FS)
    return {k: float(spec[(f >= lo) & (f < hi)].mean()) for k, (lo, hi) in BANDS.items()}


def measured():
    from models.csi_datasets import find_sequences
    from models.csi_presence_free import DATA_3DO
    from models.train_physics_3do import read_sequence
    out = {"still": [], "empty": []}
    for seq in find_sequences(str(DATA_3DO)):
        if seq.kind not in ("s", "l", "b"):
            continue
        packets, present, _ = read_sequence(seq)
        group = "empty" if seq.kind == "b" else "still"
        for end in range(N, len(packets) + 1, 1500):           # non-overlapping 10 s windows, 5 s apart
            lab = present[end - N:end]
            if (lab != lab[-1]).any() or bool(lab[-1]) != (group == "still"):
                continue
            out[group].append(band_powers(packets[end - N:end]))
    return out


def simulated():
    out = {"still": [], "empty": []}
    for f in sorted(glob.glob("datasets/robot_rx/step2_*.npz")):
        d = np.load(f)
        if int(d["n_people"]) != 1:
            continue
        for k in range(len(d["sense_csi"])):
            n = int(d["sense_len"][k])
            if n < N:
                continue
            pres = d["sense_human_present"][k][:N]
            amp = d["sense_csi"][k][:N]
            if not pres.any():
                out["empty"].append(band_powers(amp))
            elif pres.all() and np.linalg.norm(d["sense_human_xy"][k][:N].std(0)) < 0.3 \
                    and np.ptp(d["sense_human_xy"][k][:N], axis=0).max() < 0.3:
                out["still"].append(band_powers(amp))
    return out


def summary(groups):
    s = {"windows": {g: len(v) for g, v in groups.items()}}
    for b in BANDS:
        st = np.array([w[b] for w in groups["still"]])
        em = np.array([w[b] for w in groups["empty"]])
        s[b] = dict(still_over_empty=round(float(np.median(st) / np.median(em)), 3),
                    still_above_empty_share=round(float(np.mean(st > np.median(em))), 3))
    fl = "floor 15-45 Hz"
    for g in ("still", "empty"):
        ratio = np.array([w["breathing 0.15-0.5 Hz"] / w[fl] for w in groups[g]])
        s[f"breathing over floor ({g})"] = round(float(np.median(ratio)), 2)
    return s


def main():
    import os
    res = dict(layout=os.environ.get("KIROSHI_CSI_LAYOUT", "legacy"), measured_3DO=summary(measured()),
               simulated_step2=summary(simulated()))
    Path("slam_out/breathing_realism.json").write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
