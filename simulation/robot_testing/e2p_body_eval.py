"""E2 pilots Phase 1 analysis (CPU): convergence rule (frozen) and E-vs-G sensitivity -> BODY_MODEL_RESULTS.json.
Physics diagnostics only (no learning)."""
import json, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "simulation/robot_testing")]
OUT = ROOT / "slam_out/v6/e2_pilots"
OLD = ROOT / "slam_out/v6/phase3_observability/cfr"          # G at 200k/500k/1M (README: all files are configuration G)
NEW = Path("D:/kiroshi_cache/v6_e2p/conv")


def load_g(rays, seed, li):
    f = OLD / f"conv_{li}_{rays}_{seed}.npz" if rays <= 1000000 else NEW / f"conv_G_r{rays}_s{seed}_link{li:02d}.npz"
    return dict(np.load(f)) if f.is_file() else None


def nrm(x):
    return float(np.linalg.norm(x))


def convergence():
    rows = []
    for li in range(12):
        for w in (0, 2):
            r = {}
            for rays in (1000000, 2000000, 4000000):
                for seed in (1, 101):
                    z = load_g(rays, seed, li)
                    if z is not None:
                        r[(rays, seed)] = z
            if (4000000, 1) not in r and (2000000, 101) not in r:
                continue
            P = lambda z: z[f"occ{w}"].mean(0) - z["emp"]
            rec = dict(link=li, window=w)
            ref = r.get((4000000, 1))
            for rays in (1000000, 2000000):
                a, b = r.get((rays, 1)), r.get((rays, 101))
                if ref is not None and a is not None:
                    rec[f"drift_{rays // 1000000}M_vs_4M"] = nrm(P(a) - P(ref)) / nrm(P(ref))
                if a is not None and b is not None:
                    rec[f"seed_noise_{rays // 1000000}M"] = nrm(P(a) - P(b)) / nrm(P(a))
                    da, db = a[f"occ{w}"] - a[f"occ{w}"].mean(0), b[f"occ{w}"] - b[f"occ{w}"].mean(0)
                    rec[f"dyn_corr_{rays // 1000000}M"] = float(np.real(np.vdot(da, db)) / (nrm(da) * nrm(db) + 1e-30))
                    sp = nrm(a[f"occ{w}"].mean(0) - a[f"par{w}"].mean(0))
                    rec[f"spatial_over_seed_{rays // 1000000}M"] = sp / (nrm(a[f"occ{w}"].mean(0) - b[f"occ{w}"].mean(0)) + 1e-30)
            rows.append(rec)
    summ = {}
    for rays in (1, 2):
        d = [x[f"drift_{rays}M_vs_4M"] for x in rows if f"drift_{rays}M_vs_4M" in x]
        s = [x[f"seed_noise_{rays}M"] for x in rows if f"seed_noise_{rays}M" in x]
        c = [x[f"dyn_corr_{rays}M"] for x in rows if f"dyn_corr_{rays}M" in x]
        sp = [x[f"spatial_over_seed_{rays}M"] for x in rows if f"spatial_over_seed_{rays}M" in x]
        rule = dict(drift=bool(d and np.median(d) <= 0.15), seed=bool(s and np.median(s) <= 0.15), dyn=bool(c and np.median(c) >= 0.8),
                    spatial=bool(sp and np.mean(np.array(sp) >= 3) >= 2 / 3))
        summ[f"{rays}M"] = dict(n_drift=len(d), median_drift_vs_4M=float(np.median(d)) if d else None,
                                n_seed=len(s), median_seed_noise=float(np.median(s)) if s else None,
                                median_dynamic_seed_correlation=float(np.median(c)) if c else None,
                                frac_spatial_over_seed_ge3=float(np.mean(np.array(sp) >= 3)) if sp else None,
                                rule=rule, converged=bool(all(rule.values())))
    return dict(per_link_window=rows, summary=summ)


def sensitivity():
    from complex_csi_study import esp32_impair
    S = Path("D:/kiroshi_cache/v6_e2p/sens")
    out = {}
    for f in sorted(S.glob("sens_*.npz")):
        _, cname, rays, room = f.stem.split("_", 3)
        z = dict(np.load(f))
        rec = dict(room=room, rays=rays)
        pw, var, dom = [], [], []
        for pi in (0, 1):
            ev = []
            for wi in range(3):
                occ, emp = z[f"p{pi}_w{wi}_s1"], z[f"emp_w{wi}_s1"]
                pw.append(10 * np.log10(np.mean(np.abs(occ - emp[None]) ** 2) / (np.mean(np.abs(emp) ** 2) + 1e-30) + 1e-30))
                a = np.abs(occ)
                ev.append(float(np.median(a.std(0) / (a.mean(0) + 1e-12))))
            var.append(ev)
            ahead = bool(z["side"][pi])
            dom.append((ev[2] > ev[0]) == ahead)                      # nearer end stop has more temporal variation
        sp, spe = [], []
        for pi in (0, 1):
            a, b = z[f"p{pi}_w1_s1"], z[f"p{pi}_w1_s101"]
            num = nrm(z["p0_w1_s1"].mean(0) - z["p1_w1_s1"].mean(0))
            sp.append(num / (nrm(a.mean(0) - b.mean(0)) + 1e-30))                    # vs whole-channel seed noise
            pe = nrm((a.mean(0) - z["emp_w1_s1"]) - (b.mean(0) - z["emp_w1_s101"]))   # vs PERSON-EFFECT seed noise
            spe.append(num / (pe + 1e-30))
        rec["spatial_over_person_effect_seed_noise"] = spe
        rng = np.random.default_rng(0)
        feats = lambda h: np.stack([np.log(np.abs(esp32_impair(h, rng)).reshape(-1, 4, 52).mean(1) + 1e-3).mean(0) for _ in range(8)])
        dps = []
        for wi in range(3):
            L, R = feats(z[f"p0_w{wi}_s1"]), feats(z[f"p1_w{wi}_s1"])
            sd = np.sqrt(0.5 * (L.var(0) + R.var(0))) + 1e-9
            dps.append(float(np.linalg.norm((L.mean(0) - R.mean(0)) / sd) / np.sqrt(52)))
        rec.update(person_power_rel_empty_db_median=float(np.median(pw)), temporal_variation_by_stop=var,
                   near_stop_dominance=dom, spatial_over_seed_centre=sp, esp32_dprime_mirrored_by_stop=dps)
        out.setdefault(cname, []).append(rec)
    summ = {}
    for cname, recs in out.items():
        summ[cname] = dict(rooms=len(recs),
                           person_power_rel_empty_db_median=float(np.median([r["person_power_rel_empty_db_median"] for r in recs])),
                           temporal_variation_median=float(np.median([v for r in recs for e in r["temporal_variation_by_stop"] for v in e])),
                           near_stop_dominance=float(np.mean([d for r in recs for d in r["near_stop_dominance"]])),
                           near_stop_dominance_n=int(sum(len(r["near_stop_dominance"]) for r in recs)),
                           spatial_over_seed_median=float(np.median([s for r in recs for s in r["spatial_over_seed_centre"]])),
                           spatial_over_person_effect_seed_noise_median=float(np.median([s for r in recs for s in r["spatial_over_person_effect_seed_noise"]])),
                           esp32_dprime_median=float(np.median([d for r in recs for d in r["esp32_dprime_mirrored_by_stop"]])))
    return dict(per_room=out, summary=summ)


def main():
    res = dict(note="Phase 1 physics diagnostics (no learning). Frozen rules: PILOT_DESIGN_FROZEN.md.",
               isolated_shadow_db=dict(source="slam_out/v6/phase1_geometry_audit/body.json (Phase 2.2, 200k rays, Tx-Rx 6 m, body mid-link)",
                                       E_wood_box=[-2.61, 0.78], F_muscle_box_with_or_without_diffraction="no paths (total null)",
                                       G_muscle_cross_plates_with_diffraction=[8.59, 8.78],
                                       literature_body_shadow_2p4GHz="about 9-20 dB typical when a body blocks the LoS"))
    res["convergence"] = convergence()
    res["sensitivity"] = sensitivity()
    (OUT / "BODY_MODEL_RESULTS.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res["convergence"]["summary"], indent=1))
    print(json.dumps(res["sensitivity"]["summary"], indent=1))


if __name__ == "__main__":
    main()
