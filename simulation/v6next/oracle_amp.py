"""D4b (CPU, DIAGNOSTIC ONLY): amplitude-only physics-oracle bound on the synthetic control, with the same
per-packet common-mode removal applied to the measurement AND to the predicted subspace, optional breathing-band
filtering (0.1-0.6 Hz), at 25 Hz after 4-packet means (as the networks see it). Static complex channel KNOWN
(oracle; unavailable to the robot). Writes slam_out/v6_next/01_root_cause/D4_oracle_amplitude.json."""
import json, sys
from pathlib import Path
import numpy as np, torch
ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "simulation/robot_testing"), str(ROOT / "simulation/v6next")]
import oracle_bound as O, synth_cue as S, e15_lab as L  # noqa: E402


def bandpass(x, fs=25.0, lo=0.1, hi=0.6):
    X = np.fft.rfft(x - x.mean(0), axis=0)
    f = np.fft.rfftfreq(len(x), 1 / fs)
    X[(f < lo) | (f > hi)] = 0
    return np.fft.irfft(X, n=len(x), axis=0)


def score(v, basis):
    Q, _ = np.linalg.qr(np.transpose(basis, (0, 2, 1)))
    return ((np.einsum("ckj,k->cj", Q, v)) ** 2).sum(1) / (v @ v)


def run(ds, links, te, mode, comps, bp, seed=1):
    E, gen = [], torch.Generator().manual_seed(seed)
    for i in te:
        Lk = links[ds.link_of[i]]
        h = ds.clean(i)
        a = (L.impair_t(torch.as_tensor(h).reshape(3, 1000, 52), gen, comps=comps).numpy() if comps else np.abs(h)).astype(np.float64)
        a = a.reshape(3, 250, 4, 52).mean(2)
        cells = O.grid_for(Lk)
        sc = np.zeros(len(cells))
        for s in range(3):
            hs = Lk["static"][s].astype(np.complex128)
            m = np.abs(hs)
            la = np.log(np.maximum(a[s], 1e-9))
            if mode == "cm":
                la = la - la.mean(1, keepdims=True)
            d = la - la.mean(0)
            if bp:
                d = bandpass(d)
            v = np.linalg.svd(d * m[None], full_matrices=False)[2][0]
            g = O.g_profiles(Lk, cells, s) * np.conj(hs)[None] / m[None]
            B = np.stack([g.real, g.imag], 1) / m[None, None]          # predicted delta log a
            if mode == "cm":
                B = B - B.mean(2, keepdims=True)
            sc += score(v, B * m[None, None])
        E.append(np.linalg.norm(cells[sc.argmax()] - ds.target[i]))
    E = np.array(E)
    return dict(median=float(np.median(E)), within_1=float(np.mean(E < 1)), within_0_5=float(np.mean(E < .5)))


def main():
    links = S.load_links()
    res = {}
    for level in (1.0, 10.0):
        ds = S.SynthSet(links, 32, seed=2026, level=level, extra_test_positions=4)
        te = np.flatnonzero((ds.fold == 0) & ~ds.heldout_position)
        te = te[np.random.default_rng(0).permutation(len(te))[:120]]
        for name, mode, comps, bp in (("clean_nocm", "nocm", None, False), ("clean_cm", "cm", None, False),
                                      ("noise_quant_only_cm_bp", "cm", ("noise", "phase", "quant"), True),
                                      ("full_esp32_cm_bp", "cm", ("noise", "phase", "agc", "quant", "loss"), True),
                                      ("full_esp32_nocm_bp", "nocm", ("noise", "phase", "agc", "quant", "loss"), True)):
            r = run(ds, links, te, mode, comps, bp)
            res[f"level_{level}/{name}"] = r
            print(level, name, r, flush=True)
    (ROOT / "slam_out/v6_next/01_root_cause/D4_oracle_amplitude.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
