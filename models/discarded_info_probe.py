"""What does the current Wi-Fi network throw away? (13 Dec 2026, DIAGNOSTIC ONLY; nothing here is a model input.)

Measured 3DO recordings (Espressif layout), 10 s windows, still people (sitting / lying) vs empty rooms:
1  frequency coverage: share of the still person's EXTRA low-frequency power (median person spectrum minus median
   empty spectrum) that falls below 0.3 Hz, i.e. below the current network's lowest band (0.3-1.2 Hz) and below what
   a 4 s window (0.25 Hz resolution) can separate.
2  second channel estimate: every packet carries an HT-LTF estimate (56 subcarriers, same -32..31 order) after the
   L-LTF one that is used today. Still-person / empty breathing-band power ratio from the L-LTF amplitude alone
   vs from the average of the two estimates on the 52 shared subcarriers (does averaging lower the noise?).

    python -m models.discarded_info_probe     -> slam_out/complex_csi/discarded_info.json
"""
from __future__ import annotations

import json
import os
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "2")
import numpy as np

from models.complex_csi_probe import DO3, SC, cplx, raw_bytes

FS, N = 100, 1000


def spectrum(amp):
    from scipy.signal import detrend
    x = detrend(amp / (amp.mean(0) + 1e-9) - 1, axis=0)
    return (np.abs(np.fft.rfft(x * np.hanning(len(x))[:, None], axis=0)) ** 2).mean(1)


def main():
    f = np.fft.rfftfreq(N, 1 / FS)
    spec = {"still": [], "empty": []}
    br = {"still": {"L": [], "L+HT": []}, "empty": {"L": [], "L+HT": []}}
    band = (f >= 0.15) & (f < 0.5)
    floor = (f >= 15) & (f < 45)
    for day in ("d1", "d2", "d3"):
        for kind in ("b1", "b2", "s1", "s2", "l1", "l2"):
            p = DO3 / day / kind / "csiposreg.csv"
            if not p.is_file():
                continue
            b, t, _ = raw_bytes(p, 24000)
            L, H = np.abs(cplx(b, 0)), np.abs(cplx(b, 128))
            group = "empty" if kind[0] == "b" else "still"
            for a in range(0, len(L) - N, 1500):
                s_l = spectrum(L[a:a + N])
                s_lh = spectrum(0.5 * (L[a:a + N] + H[a:a + N]))
                spec[group].append(s_l)
                for name, s in (("L", s_l), ("L+HT", s_lh)):
                    br[group][name].append(s[band].mean() / s[floor].mean())
    still, empty = np.median(spec["still"], 0), np.median(spec["empty"], 0)
    excess = np.clip(still - empty, 0, None)
    lo = (f >= 0.1) & (f < 0.3)
    mid = (f >= 0.3) & (f < 1.2)
    res = dict(windows={k: len(v) for k, v in spec.items()},
               extra_power_share_0p1_to_0p3_hz=round(float(excess[lo].sum() / (excess[lo | mid].sum() + 1e-12)), 3),
               extra_power_share_0p3_to_1p2_hz=round(float(excess[mid].sum() / (excess[lo | mid].sum() + 1e-12)), 3),
               note1="share of the still person's extra 0.1-1.2 Hz power below 0.3 Hz (outside the current lowest band)",
               breathing_over_floor_median={g: {k: round(float(np.median(v)), 2) for k, v in d.items()} for g, d in br.items()})
    for k in ("L", "L+HT"):
        st, em = np.array(br["still"][k]), np.array(br["empty"][k])
        res[f"separation_{k}"] = dict(ratio_of_medians=round(float(np.median(st) / np.median(em)), 2),
                                      still_above_empty_p95=round(float(np.mean(st > np.quantile(em, 0.95))), 3))
    out = Path("slam_out/complex_csi/discarded_info.json")
    out.write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
