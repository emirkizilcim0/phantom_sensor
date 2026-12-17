"""Privileged diagnostic estimator (PDE, formerly "D4 oracle") variants: why its error is non-monotonic in the person
level. DIAGNOSTIC ONLY. Synthetic control with corrected heights; privileged knowledge: complex static channel,
geometry, scatterer model (and, in 'matched', the person amplitude); unknown: position, motion.

Predicted dynamic basis per candidate and stop: span{Re g, Im g}, g = h_p conj(h0) / |h0|^2 (log-amplitude domain),
linearized about h0 = static ('empty', as the original D4) or static + the candidate's person path ('matched').
(First version used x/y displacement derivatives, which are collinear -> QR invented a random second direction; fixed.)
Score = energy of the measured top-r dynamic subspace inside span(basis), summed over stops; argmax over candidates.

    python simulation/v6next/pde_study.py -> slam_out/v6_next/01_root_cause/PDE_STUDY.json
"""
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "simulation/robot_testing"), str(ROOT / "simulation/v6next")]
import synth_cue as S  # noqa: E402
import observability_synth as O  # noqa: E402

VARIANTS = {
    "orig_D4_like": dict(lin="empty", rank=1, bp=True, grid=0.15),
    "orig_D4_like_nobp": dict(lin="empty", rank=1, bp=False, grid=0.15),
    "matched_lin": dict(lin="matched", rank=1, bp=True, grid=0.15),
    "matched_rank2": dict(lin="matched", rank=2, bp=True, grid=0.15),
    "matched_rank2_nobp": dict(lin="matched", rank=2, bp=False, grid=0.15),
    "matched_rank2_grid005": dict(lin="matched", rank=2, bp=True, grid=0.05),
}


def cands(L, g):
    xs = np.arange(-3.0, 3.0001, g)
    ys = L["hidden_sign"] * np.arange(1.2, 4.0001, g)
    X, Y = np.meshgrid(xs, ys)
    return np.stack([X.ravel(), Y.ravel()], 1)


def basis(L, cells, s, h0_static, amp, lin):
    """[C, F, 2] phase-invariant predicted basis of the dynamic log-amplitude: span{Re g, Im g},
    g_k = h_p,k conj(h0_k) / |h0_k|^2 (a displacement changes only the bistatic length, so the profile is
    Im(g * e^{j phi}) for an unknown phi; x/y derivatives are collinear and must not be used as two directions)."""
    tx = np.r_[L["tx"], S.TXH]
    rx = np.r_[L["stops"][s], S.RXH]
    p3 = np.concatenate([cells, np.full((len(cells), 1), S.PH)], 1)
    d1, d2 = np.linalg.norm(p3 - tx, axis=1), np.linalg.norm(p3 - rx, axis=1)
    hp = (amp / (d1 * d2))[:, None] * np.exp(-2j * np.pi * S.FREQ[None] * (d1 + d2)[:, None] / S.C0)
    h0 = h0_static[None] + (hp if lin == "matched" else 0)
    g = hp * np.conj(h0) / np.abs(h0) ** 2
    B = np.stack([g.real, g.imag], 2)
    return B - B.mean(1, keepdims=True)                                                              # common mode removed


def job(args):
    li, level, cond, vname, seed = args
    L = S.load_links()[li]
    v = VARIANTS[vname]
    rng = np.random.default_rng(seed)
    p = S.sample_positions(L, 1, rng)[0]
    wall = 14.0
    mot = S.motion(np.random.default_rng(seed + 1))
    h = L["static"][:, None, :] + S.person_cfr(L, p, mot, wall, level)
    st = O.stream(h, O.CONDITIONS[cond], np.random.default_rng(seed + 2))
    cells = cands(L, v["grid"])
    amp = level * S.LAM * np.sqrt(0.5) / (4 * np.pi) ** 1.5 * 10 ** (-wall / 20)
    sc = np.zeros(len(cells))
    for s in range(3):
        d = st[s]
        if v["bp"]:
            d = bandpass(d)
        U = np.linalg.svd(d - d.mean(0), full_matrices=False)[2][:v["rank"]].T                       # [F, r]
        B = basis(L, cells, s, L["static"][s].astype(np.complex128), amp, v["lin"])
        Q, _ = np.linalg.qr(B)                                                                        # [C, F, 2]
        sc += (np.einsum("cfk,fr->ckr", Q, U) ** 2).sum((1, 2)) / v["rank"]
    est = cells[sc.argmax()]
    centre = cands(L, 0.15).mean(0)
    return vname, level, cond, float(np.linalg.norm(est - p)), float(np.linalg.norm(centre - p))


def bandpass(x, fs=25.0, lo=0.1, hi=0.6):
    X = np.fft.rfft(x - x.mean(0), axis=0)
    f = np.fft.rfftfreq(len(x), 1 / fs)
    X[(f < lo) | (f > hi)] = 0
    return np.fft.irfft(X, n=len(x), axis=0)


def main():
    links = S.load_links()
    test_links = [i for i, L in enumerate(links) if L["fold"] == 0][:20]
    jobs = []
    for vname in VARIANTS:
        for level in (1.0, 3.16, 10.0, 31.6):
            for cond in ("perfect_amplitude", "full"):
                if vname == "matched_rank2_grid005" and cond == "perfect_amplitude":
                    continue
                for k, li in enumerate(test_links):
                    for r in range(3):
                        jobs.append((li, level, cond, vname, 10000 * k + 100 * r + 7))
    with Pool(8) as pool:
        out = pool.map(job, jobs, chunksize=2)
    R = {}
    for vname, level, cond, e, c in out:
        R.setdefault(f"{vname}|{cond}|level{level}", ([], []))
        R[f"{vname}|{cond}|level{level}"][0].append(e)
        R[f"{vname}|{cond}|level{level}"][1].append(c)
    res = {k: dict(median=float(np.median(e)), within_1=float(np.mean(np.array(e) < 1)), n=len(e),
                   centre_median=float(np.median(c))) for k, (e, c) in sorted(R.items())}
    (ROOT / "slam_out/v6_next/01_root_cause/PDE_STUDY.json").write_text(json.dumps(res, indent=1))
    for k, v in res.items():
        print(k, round(v["median"], 2), round(v["within_1"], 2), "centre", round(v["centre_median"], 2))


if __name__ == "__main__":
    main()
