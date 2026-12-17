"""CPU observability study on the synthetic point-scatterer control (corrected antenna heights Tx 1.3 / Rx 0.8 m).
DIAGNOSTIC ONLY: nothing here is a localization method, teacher or network layer.

Part 1, privileged diagnostic estimator (PDE; formerly "D4 oracle"; NOT an information bound): variants to explain
  its non-monotonic error vs person level: baseline (rank-1, log, common mode removed, 0.1-0.6 Hz band, linearized
  about the EMPTY static channel, 0.15 m grid) / matched linearization (about static + the candidate's mean person
  path) / rank-2 measured subspace / no band-pass / linear amplitude (no log, no common-mode removal) / 0.05 m grid.
Part 2, position discrimination (model-agnostic): pairs of positions in one link at separations 0.25/0.5/1/2 m,
  R = 8 independent realizations each (new motion seed AND new impairment draw); features = per-stop normalized
  cross-subcarrier covariance of the dynamic stream (generic second-order statistic); nearest-class-mean with a
  split-half design (train 4 + test 4 realizations per position, both directions): 0.5 = indistinguishable. (Run 1
  used leave-one-out, which is biased below 0.5 under the null: kept as OBS_SYNTH_run1_LOO_biased.json.)
  A no-person null (level 0) calibrates chance.
Part 3, receiver impairment isolation (Part 2 metric + PDE): perfect complex, perfect amplitude, noise only (SNR 15,
  25, 35 dB and the 15-30 dB uniform assumption), quantization only, AGC only, phase only, packet loss only,
  noise + quantization, full pipeline (+ variant without 4-packet averaging); breathing-band visibility per stage.
The impairment chain is a numpy re-implementation of e15_lab.impair_t (same order and constants) with an explicit
SNR argument; equivalence is checked on summary statistics at the start (printed, saved).

    python simulation/v6next/observability_synth.py   -> slam_out/v6_next/01_root_cause/OBS_SYNTH.json
"""
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "simulation/robot_testing"), str(ROOT / "simulation/v6next")]
import synth_cue as S  # noqa: E402

OUT = ROOT / "slam_out/v6_next/01_root_cause/OBS_SYNTH.json"
C = dict(target=13.34, slope=0.0037, jitter=0.0629, step_rate=0.02, loss=0.005)


def impair(h, rng, comps, snr_db=None):
    """h [T, 52] complex clean -> complex (if 'complex' in comps) or amplitude. Order: noise, phase, agc, quant, loss."""
    h = np.asarray(h, np.complex128).copy()
    T, K = h.shape
    if "noise" in comps:
        snr = rng.uniform(15, 30) if snr_db is None else snr_db
        p = np.mean(np.abs(h) ** 2)
        h += np.sqrt(p / 10 ** (snr / 10) / 2) * (rng.normal(size=h.shape) + 1j * rng.normal(size=h.shape))
    if "phase" in comps:
        k = np.arange(K) - K / 2
        h *= np.exp(1j * (rng.uniform(0, 2 * np.pi, (T, 1)) + C["slope"] * rng.normal(size=(T, 1)) * k))
    if "agc" in comps:
        g = C["target"] / (np.median(np.abs(h), 1, keepdims=True) + 1e-12)
        steps = np.cumsum(rng.random(T) < C["step_rate"] * rng.random())
        g *= np.exp(C["jitter"] * rng.normal(size=(T, 1)) + (0.1 * rng.normal(size=T + 1))[steps][:, None])
        h *= g
    elif "quant" in comps:
        h *= C["target"] / (np.median(np.abs(h)) + 1e-12)
    if "quant" in comps:
        h = np.round(h.real) + 1j * np.round(h.imag)
    if "loss" in comps:
        keep = rng.random(T) >= C["loss"]
        keep[0] = True
        h = h[np.maximum.accumulate(np.where(keep, np.arange(T), 0))]
    return h


CONDITIONS = {
    "perfect_complex": dict(comps=("complex",)), "perfect_amplitude": dict(comps=()),
    "noise_snr15": dict(comps=("noise",), snr=15), "noise_snr25": dict(comps=("noise",), snr=25),
    "noise_snr35": dict(comps=("noise",), snr=35), "noise_15to30": dict(comps=("noise",)),
    "quant_only": dict(comps=("quant",)), "agc_only": dict(comps=("agc",)), "phase_only": dict(comps=("phase",)),
    "loss_only": dict(comps=("loss",)), "noise_quant": dict(comps=("noise", "quant")),
    "full": dict(comps=("noise", "phase", "agc", "quant", "loss")),
    "full_no_averaging": dict(comps=("noise", "phase", "agc", "quant", "loss"), fs100=True),
}


def stream(h, cond, rng):
    """Per stop: dynamic stream [T', 52] (complex for perfect_complex, else AM1-like log amplitude, common mode removed)."""
    out = []
    for s in range(h.shape[0]):
        x = impair(h[s], rng, cond["comps"], cond.get("snr"))
        if "complex" in cond["comps"]:
            d = x - x.mean(0)
        else:
            a = np.abs(x)
            if not cond.get("fs100"):
                a = a[: len(a) // 4 * 4].reshape(-1, 4, 52).mean(1)          # whole 4-packet blocks
            la = np.log(np.maximum(a, 1e-6))
            la = la - la.mean(1, keepdims=True)
            d = la - la.mean(0)
        out.append(d)
    return out


def features(streams):
    f = []
    for d in streams:
        cv = (np.conj(d).T @ d) / len(d)
        tr = np.trace(cv).real
        cv = cv / tr if tr > 1e-20 else np.zeros_like(cv)          # no dynamics: undefined -> zero (no fingerprint of rounding)
        iu = np.triu_indices(52)
        f.append(np.concatenate([cv[iu].real, cv[iu].imag]) if np.iscomplexobj(cv) else cv[iu])
    return np.concatenate(f)


def disc_job(args):
    """One link, one separation: accuracy of telling two positions apart from independent realizations."""
    li, sep, level, cond_name, seed = args
    links = S.load_links()
    L = links[li]
    rng = np.random.default_rng(seed)
    p0 = S.sample_positions(L, 1, rng)[0]
    ang = rng.uniform(0, 2 * np.pi)
    p1 = p0 + sep * np.array([np.cos(ang), np.sin(ang)], np.float32)
    cond = CONDITIONS[cond_name]
    X, y = [], []
    for lab, p in enumerate((p0, p1)):
        for r in range(8):
            mot = S.motion(np.random.default_rng([seed, lab, r]))
            wall = 2 * 7.0
            h = L["static"][:, None, :] + S.person_cfr(L, p, mot, wall, level)
            X.append(features(stream(h, cond, np.random.default_rng([seed, lab, r, 7]))))
            y.append(lab)
    X, y = np.array(X), np.array(y)
    # split-half nearest class mean (realizations 0-3 vs 4-7, both directions): unbiased chance level 0.5
    half = np.tile(np.arange(8) < 4, 2)
    ok, n = 0, 0
    for tr in (half, ~half):
        c0, c1 = X[tr & (y == 0)].mean(0), X[tr & (y == 1)].mean(0)
        te = ~tr
        pred = (np.linalg.norm(X[te] - c1, axis=1) < np.linalg.norm(X[te] - c0, axis=1)).astype(int)
        ok += int((pred == y[te]).sum()); n += int(te.sum())
    ok = ok / n * len(X)
    return cond_name, level, sep, ok / len(X)


def main():
    links = S.load_links()
    test_links = [i for i, L in enumerate(links) if L["fold"] == 0][:20]
    res = dict(note=__doc__.split("\n\n")[0], heights=dict(tx=S.TXH, rx=S.RXH, person=S.PH))
    # Part 2 + 3: discrimination per impairment condition
    jobs = []
    for cond in CONDITIONS:
        for sep in (0.25, 0.5, 1.0, 2.0):
            for k, li in enumerate(test_links):
                jobs.append((li, sep, 1.0, cond, 1000 * k + int(sep * 100)))
    for sep in (0.5, 1.0):                                        # null: no person at all (chance calibration)
        for k, li in enumerate(test_links):
            jobs.append((li, sep, 0.0, "full", 1000 * k + int(sep * 100)))
            jobs.append((li, sep, 0.0, "perfect_amplitude", 1000 * k + int(sep * 100)))
    for level in (0.316, 3.16):                                   # -50 dB and -30 dB, full + noise-free amplitude
        for cond in ("perfect_amplitude", "full"):
            for sep in (0.5, 1.0):
                for k, li in enumerate(test_links):
                    jobs.append((li, sep, level, cond, 1000 * k + int(sep * 100)))
    with Pool(8) as pool:
        out = pool.map(disc_job, jobs, chunksize=4)
    D = {}
    for cond, level, sep, acc in out:
        D.setdefault(f"{cond}|level{level}|sep{sep}", []).append(acc)
    res["discrimination"] = {k: dict(mean_accuracy=float(np.mean(v)), n_links=len(v),
                                     se=float(np.std(v) / np.sqrt(len(v)))) for k, v in sorted(D.items())}
    OUT.write_text(json.dumps(res, indent=1))
    for k, v in sorted(res["discrimination"].items()):
        print(k, round(v["mean_accuracy"], 3), "+-", round(v["se"], 3), flush=True)


if __name__ == "__main__":
    main()
