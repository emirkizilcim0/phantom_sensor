"""D4 (CPU, DIAGNOSTIC ONLY - never an inference method): physics-oracle upper bound on the synthetic control.

Question: does the received ESP32 amplitude stream (after impairment) contain enough information to localize the
synthetic point scatterer, *if* the decoder knew everything except the position?

For a point scatterer moved by a small displacement r(t) the amplitude change is rank-1 across subcarriers:
  delta|h_k| ~ r(t) * Im(g_k),  g_k = h_p,k(cell) conj(h_s,k) / |h_s,k|
(h_s = static channel at the stop, h_p = person path for a candidate cell). The ORACLE knows h_s (complex, from the
empty render: unavailable to a reference-free robot), Tx, stops and the scattering model. It scores each cell of a
0.15 m grid by the energy of the measured dynamic profile (log domain, per-packet common mode removed, x |h_s|)
in span{Re g(cell), Im g(cell)} (phase-invariant: the carrier phase of the person path turns every ~6 cm), summed over the 3 stops; argmax = estimate.
A second oracle uses only |h_s| (what a reference-free robot can estimate from the mean amplitude) and a uniformly
unknown static phase, scoring with the energy in span{Re g, Im g} -> "magnitude-only oracle".

    python simulation/v6next/oracle_bound.py   -> slam_out/v6_next/01_root_cause/D4_oracle_bound.json
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "simulation/robot_testing"), str(ROOT / "simulation/v6next")]
import torch  # noqa: E402

import synth_cue as S  # noqa: E402

OUT = ROOT / "slam_out/v6_next/01_root_cause"


def grid_for(link):
    xs = np.arange(-3.0, 3.0001, 0.15)
    ys = link["hidden_sign"] * np.arange(1.2, 4.0001, 0.15)
    X, Y = np.meshgrid(xs, ys)
    return np.stack([X.ravel(), Y.ravel()], 1)


def g_profiles(link, cells, s):
    """Complex person-path profile per cell [C, 52] at stop s (unit RCS, no wall loss: only the shape matters)."""
    tx = np.r_[link["tx"], S.TXH]
    rx = np.r_[link["stops"][s], S.RXH]
    p3 = np.concatenate([cells, np.full((len(cells), 1), S.PH)], 1)
    d1 = np.linalg.norm(p3 - tx, axis=1)
    d2 = np.linalg.norm(p3 - rx, axis=1)
    return (1 / (d1 * d2))[:, None] * np.exp(-2j * np.pi * S.FREQ[None] * (d1 + d2)[:, None] / S.C0)


def measured_profile(amp_s, hs_mag):
    """Leading dynamic direction across subcarriers of the measured stream [T, 52] (rank-1 estimate) and its energy."""
    la = np.log(np.maximum(amp_s, 1e-6))
    la = la - la.mean(1, keepdims=True)                       # per-packet common mode (AGC) removed
    d = (la - la.mean(0)) * hs_mag[None]                      # back to amplitude units relative to |h_s|
    u, sv, vt = np.linalg.svd(d - d.mean(0), full_matrices=False)
    return vt[0] * sv[0], sv


def main():
    import e15_lab as L
    links = S.load_links()
    res = {}
    for level in (1.0, 10.0, 100.0):
        ds = S.SynthSet(links, 32, seed=2026, level=level, extra_test_positions=4)
        te = np.flatnonzero((ds.fold == 0) & ~ds.heldout_position)
        te = te[np.random.default_rng(0).permutation(len(te))[:200]]
        e_full, e_mag = [], []
        gen = torch.Generator().manual_seed(9_000_000)
        for i in te:
            L_ = links[ds.link_of[i]]
            h = torch.as_tensor(ds.clean(i)[None])
            amp = L.impair_t(h.reshape(3, 1000, 52), gen).reshape(3, 1000, 52).numpy()
            amp = amp.reshape(3, 250, 4, 52).mean(2)
            cells = grid_for(L_)
            sc_full = np.zeros(len(cells))
            sc_mag = np.zeros(len(cells))
            for s in range(3):
                hs = L_["static"][s].astype(np.complex128)
                v, _ = measured_profile(amp[s], np.abs(hs))
                g = g_profiles(L_, cells, s)
                gc = g * np.conj(hs)[None] / np.abs(hs)[None]
                # carrier phase of the person path is unknown (it turns every ~6 cm): project onto span{Re g, Im g}
                B = np.stack([gc.real, gc.imag], 1)                                    # [C, 2, 52]
                Q, _ = np.linalg.qr(np.transpose(B, (0, 2, 1)))                        # [C, 52, 2] orthonormal basis
                sc_full += ((np.einsum("ckj,k->cj", Q, v)) ** 2).sum(1) / (v @ v + 1e-30)
                # magnitude-only oracle: only |h_s| known (static phase unknown, as for a reference-free robot):
                # compare |v_k| with the predicted envelope |g_k| / |h_s,k| shape
                gm = np.abs(g) / np.abs(hs)[None] * np.abs(hs)[None]
                vm = np.abs(v)
                sc_mag += (gm @ vm) ** 2 / ((gm ** 2).sum(1) + 1e-30) / (vm @ vm + 1e-30)
            t = ds.target[i]
            e_full.append(np.linalg.norm(cells[sc_full.argmax()] - t))
            e_mag.append(np.linalg.norm(cells[sc_mag.argmax()] - t))
        prior = np.array([np.linalg.norm(grid_for(links[ds.link_of[i]]).mean(0) - ds.target[i]) for i in te])
        res[f"level_{level}"] = dict(n=len(te), person_dynamic_dB_median=float(np.median([ds.level_db(i) for i in te[:60]])),
                                     oracle_known_static_channel=dict(median=float(np.median(e_full)), within_1=float(np.mean(np.array(e_full) < 1)),
                                                                      within_0_5=float(np.mean(np.array(e_full) < .5))),
                                     oracle_magnitude_only=dict(median=float(np.median(e_mag)), within_1=float(np.mean(np.array(e_mag) < 1))),
                                     region_centre_reference=dict(median=float(np.median(prior))))
        print(level, json.dumps(res[f"level_{level}"]), flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "D4_oracle_bound.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
