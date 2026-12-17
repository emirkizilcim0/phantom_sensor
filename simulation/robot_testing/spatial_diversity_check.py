"""Do left / right CSI differences exist, and do they survive an ESP32? (13 Dec 2026; OFFLINE DIAGNOSTIC only - not a model,
not a teacher; development renders only.)

1. clean CFR (complex renders, 12 development rooms; multi-frequency renders as available): for every matched left / right
   pair, max |H_left - H_right| / mean |H_right| at (a) the centre observation, (b) three observations at the same
   position, (c) three different positions; a pair is "nearly indistinguishable" if every compared observation is
   below 1e-5. Multi-frequency: at the centre position, does any of channels 1 / 6 / 11 rescue a pair?
2. ESP32 impairments: the same comparison after the measured receiver model (complex_csi_study.esp32_impair: AGC,
   gain jitter, integer quantisation, random common phase, phase slope, noise, packet loss), with 8 independent
   impairment draws per observation. Statistic per pair: separation d' = |mean_L - mean_R| / pooled within-side SD of a
   reference-free amplitude-shape summary (per-subcarrier mean |H| normalised by its own mean, averaged over the 10 s),
   taken over the subcarriers. Same-position variability = the spread across impairment draws AND across the two
   repeated centre observations. A pair "survives" if d' > 1.
   (A learned test of the same question is the frequency x position comparison in multifrequency_study.py.)

    python simulation/robot_testing/spatial_diversity_check.py   -> slam_out/observability_sweep/spatial_diversity.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "simulation/robot_testing")]
TOL = 1e-5
OUT = ROOT / "slam_out/observability_sweep"


def rel(a, b):
    return float(np.abs(a - b).max() / (np.abs(b).mean() + 1e-12))


def shape(h):
    a = np.abs(h).mean(0)
    return a / (a.mean() + 1e-12)


def dprime(L, R):
    """L, R: [draws, 52] summaries -> mean over subcarriers of |mu_L - mu_R| / pooled SD."""
    sd = np.sqrt(0.5 * (L.var(0) + R.var(0))) + 1e-9
    return float(np.median(np.abs(L.mean(0) - R.mean(0)) / sd))


def pairs_complex():
    from complex_csi_study import esp32_impair
    clean = dict(one=0, same3=0, diff3=0)
    surv = {k: [] for k in ("one", "same3", "diff3", "same3_best_of_3_optimistic", "diff3_best_of_3_optimistic",
                            "same3_pooled_draws", "diff3_pooled_draws")}
    n = 0
    for f in sorted(Path("D:/kiroshi_cache/complex_csi/sim_v1").glob("dev_*_2.462.npz")):
        d = np.load(f, allow_pickle=True)
        sc = json.loads(str(d["meta"]))["scenarios"]
        cfr = d["cfr"][:, :, 0]
        idx = {(s["tx_key"], s["rep"], s["label"]): i for i, s in enumerate(sc) if s["kind"] == "matched"}
        for (tk, rep, lab), i in idx.items():
            if lab != 0 or (tk, rep, 1) not in idx:
                continue
            j = idx[(tk, rep, 1)]
            n += 1
            for key, obs in (("one", (1,)), ("same3", (1, 3, 4)), ("diff3", (0, 1, 2))):
                if all(rel(cfr[i, o], cfr[j, o]) < TOL for o in obs):
                    clean[key] += 1
            rng = np.random.default_rng(n)
            draw = lambda k, o: np.stack([shape(esp32_impair(cfr[k, o], rng)) for _ in range(8)])
            dl = {o: draw(i, o) for o in (0, 1, 2, 3, 4)}
            dr = {o: draw(j, o) for o in (0, 1, 2, 3, 4)}
            # 13 Dec fix: IDENTICAL aggregation for the stationary and the moving case - mean of the per-observation
            # d' (primary), best of three (explicitly optimistic) and pooled draws, for both.
            surv["one"].append(dprime(dl[1], dr[1]))
            for key, obs in (("same3", (1, 3, 4)), ("diff3", (0, 1, 2))):
                per = [dprime(dl[o], dr[o]) for o in obs]
                surv[key].append(float(np.mean(per)))
                surv[key + "_best_of_3_optimistic"].append(max(per))
                surv[key + "_pooled_draws"].append(dprime(np.concatenate([dl[o] for o in obs]), np.concatenate([dr[o] for o in obs])))
    return n, clean, surv


def multifreq_rescue():
    files = sorted(Path("D:/kiroshi_cache/multifrequency/mf_v1").glob("dev_*.npz"))
    tot = rescued = indist = 0
    for f in files:
        try:
            d = np.load(f, allow_pickle=True)
            sc = json.loads(str(d["meta"]))["scenarios"]
            ch = d["ch"]
        except Exception:                                    # noqa: BLE001 - a file still being written
            continue
        idx = {(s["tx_key"], s["rep"], s["label"]): i for i, s in enumerate(sc) if s["kind"] == "matched"}
        for (tk, rep, lab), i in idx.items():
            if lab != 0 or (tk, rep, 1) not in idx:
                continue
            j = idx[(tk, rep, 1)]
            tot += 1
            c11 = rel(ch[i, 1, 2], ch[j, 1, 2]) < TOL
            if c11:
                indist += 1
                if any(rel(ch[i, 1, c], ch[j, 1, c]) >= TOL for c in (0, 1)):
                    rescued += 1
    return dict(rooms=len(files), pairs=tot, indistinguishable_at_c_channel_11=indist, rescued_by_channel_1_or_6=rescued)


def main():
    n, clean, surv = pairs_complex()
    res = dict(pairs=n, clean_nearly_indistinguishable={k: f"{v}/{n}" for k, v in clean.items()},
               reviewer_reported=dict(one="24/72", same3="22/72", diff3="14/72"),
               after_esp32_impairments={k: dict(share_dprime_gt_1=round(float(np.mean(np.array(v) > 1)), 3),
                                                median_dprime=round(float(np.median(v)), 3)) for k, v in surv.items()},
               multifrequency=multifreq_rescue(),
               note="d' compares left vs right against the spread of repeated impaired renders of the SAME position; "
                    "diagnostic only.")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "spatial_diversity.json").write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
