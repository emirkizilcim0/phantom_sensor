"""E1 Stage 1 post-hoc DIAGNOSTIC (14 Dec 2026, written after the frozen verdict was computed).

Question: is the along-route side present in the Stage-1 signals at all, or did the learned model
fail to extract it?  CPU only, no training.  This is a physics diagnostic (allowed for diagnostics
and evaluation only); it is NOT a candidate method and does not change the frozen E1 verdict.

For every complete matched pair (same room, Tx, motion; person ahead (label 1, +x) vs behind (label 0)):
  E_k  = mean over subcarriers of temporal std(|H|) / mean(|H|) at stop k (k = s1, c, s3)
  A    = log(E_s3 / E_s1)           (s3 is the +x end of the route)
  pair correct if A(ahead) > A(behind)
Computed on (a) the noiseless renders (100 Hz) and (b) the ESP32-impaired test draws 16..23 (25 Hz)
that the model actually saw.  Output: slam_out/v6/e1/stage1_diagnostics/side_signal.json
"""
import glob
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
RENDER = Path("D:/kiroshi_cache/v6_e1/stage1_E_v6-centreline-2_r1000000_s1_seg10")
FEAT = Path("D:/kiroshi_cache/v6_e1/stage1_features")
OUT = ROOT / "slam_out/v6/e1/stage1_diagnostics"


def energy(a):                       # a: [stops, time, subcarriers] amplitude
    a = a.astype(np.float64)
    return (a.std(1) / np.maximum(a.mean(1), 1e-9)).mean(-1)


def asym(e):
    return float(np.log(max(e[2], 1e-12) / max(e[0], 1e-12)))


def main():
    folds = json.loads((ROOT / "slam_out/v6/e1/folds.json").read_text())
    rows = {}
    for f in sorted(FEAT.glob("*_matched_*.npz")):
        z = np.load(f)
        m = json.loads(str(z["meta"]))
        raw = np.abs(np.load(RENDER / f"{m['key']}.npz")["cfr"])
        imp = z["amp"][16:24].astype(np.float32)
        e_raw = energy(raw)
        e_imp = np.mean([energy(imp[d]) for d in range(imp.shape[0])], 0)
        rows.setdefault((m["room"], m["tx_key"], m["motion"]), {})[m["label"]] = dict(
            source=m["source"], approach=m["approach"], target_x=float(z["target"][0]),
            raw=asym(e_raw), imp=asym(e_imp), e_raw=e_raw.tolist(), e_imp=e_imp.tolist())
    pairs = [(k, d) for k, d in rows.items() if 0 in d and 1 in d]

    def summ(sel):
        out = {"pairs": len(sel)}
        for s in ("raw", "imp"):
            ok = np.array([d[1][s] > d[0][s] for _, d in sel], float)
            gap = np.array([abs(d[1][s] - d[0][s]) for _, d in sel])
            out[s] = dict(pair_accuracy=float(ok.mean()) if len(ok) else None,
                          median_abs_asymmetry_gap=float(np.median(gap)) if len(gap) else None)
        return out

    res = {"note": __doc__.strip().splitlines()[0] + " Not a method; does not change the verdict.",
           "pooled": summ(pairs),
           "s3dis": summ([p for p in pairs if p[1][1]["source"] == "s3dis"]),
           "procedural": summ([p for p in pairs if p[1][1]["source"] == "procedural"]),
           "motion_B": summ([p for p in pairs if p[0][2] == "B"]),
           "motion_L": summ([p for p in pairs if p[0][2] == "L"])}
    # signal at the far end vs near end: how much larger is the variation at the stop nearer the person?
    near = [np.log(d[1]["e_raw"][2] / d[1]["e_raw"][0]) for _, d in pairs]
    res["raw_log_ratio_near_over_far_for_ahead_member"] = dict(median=float(np.median(near)),
                                                             frac_positive=float(np.mean(np.array(near) > 0)))
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "side_signal.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({k: v for k, v in res.items() if k != "note"}, indent=1))


if __name__ == "__main__":
    main()
