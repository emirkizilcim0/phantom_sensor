"""v6 Phase 1.3 / 3 summary of room.jsonl (12 frozen links x configurations), applying rule_v2.txt unchanged on window 0
(= the v2 sweep's window, packets 1200-1400) and reporting the same quantities over all five 2 s windows.

    python simulation/robot_testing/v6_summarize.py [room.jsonl path] -> <dir>/summary_<name>.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]


def unobs(w):
    return bool(w["nearly_identical"] or w["zero"] or w["static_amplitude"])


def summarize(rows):
    out = {}
    for cfgname in dict.fromkeys(r["config"] for r in rows):
        R = sorted([r for r in rows if r["config"] == cfgname], key=lambda r: r["link"])
        W = [r for r in R if r["group"].startswith("weak")]
        S = [r for r in R if r["group"].startswith("strong")]
        n_un = lambda r: sum(unobs(w) for w in r["windows"])
        seeds = [r for r in R if r["windows"][0]["person_effect_other_seed_matched_empty"] is not None]
        stable = lambda w: abs(w["person_effect"] - w["person_effect_other_seed_matched_empty"]) < w["person_effect"]
        lr_seed = [r for r in R if r["windows"][0]["same_position_other_seed"] is not None]
        out[cfgname] = dict(
            links=len(R), version=R[0].get("radio_geometry_version"),
            seconds_total_median=float(np.median([r["seconds_total"] for r in R])),
            seconds_occupied_10s_median=float(np.median([r["seconds_occupied_10s"] for r in R])),
            # rule_v2 on window 0 (identical definition and window as the v2 sweep)
            w0_presence_unobservable_weak=f"{sum(unobs(r['windows'][0]) for r in W)}/{len(W)}",
            w0_presence_unobservable_strong=f"{sum(unobs(r['windows'][0]) for r in S)}/{len(S)}",
            w0_seed_stable=(f"{sum(stable(r['windows'][0]) for r in seeds)}/{len(seeds)}" if seeds else "not rendered"),
            w0_lr_exceeds_seed_variability=(f"{sum(r['windows'][0]['same_position_other_seed'] < r['windows'][0]['left_right_clean'] for r in lr_seed)}/{len(lr_seed)}"
                                            if lr_seed else "not rendered"),
            w0_lr_dprime_esp32_gt_1=f"{sum(r['windows'][0]['left_right_dprime_esp32'] > 1 for r in R)}/{len(R)}",
            # all five windows (10 s)
            weak_unobservable_majority_of_windows=f"{sum(n_un(r) >= 3 for r in W)}/{len(W)}",
            weak_unobservable_all_5_windows=f"{sum(n_un(r) == 5 for r in W)}/{len(W)}",
            strong_unobservable_majority=f"{sum(n_un(r) >= 3 for r in S)}/{len(S)}",
            unobservable_windows_total=f"{sum(n_un(r) for r in R)}/{5 * len(R)}",
            exactly_identical_windows=sum(w["exactly_identical"] for r in R for w in r["windows"]),
            seed_stable_windows=(f"{sum(stable(w) for r in seeds for w in r['windows'])}/{5 * len(seeds)}" if seeds else "not rendered"),
            seed_stable_links_majority=(f"{sum(sum(stable(w) for w in r['windows']) >= 3 for r in seeds)}/{len(seeds)}" if seeds else "not rendered"),
            lr_exceeds_seed_variability_windows=(f"{sum(w['same_position_other_seed'] < w['left_right_clean'] for r in lr_seed for w in r['windows'])}/{5 * len(lr_seed)}"
                                                 if lr_seed else "not rendered"),
            lr_dprime_gt_1_windows=f"{sum(w['left_right_dprime_esp32'] > 1 for r in R for w in r['windows'])}/{5 * len(R)}",
            lr_dprime_gt_1_links_majority=f"{sum(sum(w['left_right_dprime_esp32'] > 1 for w in r['windows']) >= 3 for r in R)}/{len(R)}",
            median_dprime=float(np.median([w["left_right_dprime_esp32"] for r in R for w in r["windows"]])),
            median_person_effect=float(np.median([w["person_effect"] for r in R for w in r["windows"]])),
            median_person_power_over_noise_db=float(np.median([w["person_power_over_2pct_noise_db"] for r in R for w in r["windows"]
                                                               if w["person_power_over_2pct_noise_db"] is not None])),
            segments_with_touching_path_median=float(np.median([r["segments_with_touching_path"] for r in R])),
            links_with_any_touching_path=f"{sum(r['segments_with_touching_path'] > 0 for r in R)}/{len(R)}",
            empty_power_db_median=float(np.median([r["empty_power_db"] for r in R if r["empty_power_db"] is not None])),
            per_link_unobservable_windows=[n_un(r) for r in R],
        )
    return out


def main():
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "slam_out/v6/phase1_geometry_audit/room.jsonl"
    rows = [json.loads(x) for x in path.read_text().splitlines()]
    out = summarize(rows)
    # reproduction check against the v2 sweep (same window, same settings): boxes d5 window 0 vs v2 baseline
    v2 = [json.loads(x) for x in (ROOT / "slam_out/observability_sweep/results_v2.jsonl").read_text().splitlines()]
    base = {r["link"]: r for r in v2 if r["sweep"] == "material" and r["cfg"]["material"] == "wood"}
    A = {r["link"]: r for r in rows if r["config"] == "A boxes d5"}
    if base and A:
        rel = [abs(A[k]["windows"][0]["person_effect"] - base[k]["person_effect"]) / (base[k]["person_effect"] + 1e-12) for k in A if k in base]
        out["_reproduction_A_vs_v2_baseline_window0"] = dict(links=len(rel), max_rel_diff_person_effect=float(max(rel)),
                                                             median_rel_diff=float(np.median(rel)))
    dest = path.parent / f"summary_{path.stem}.json"
    dest.write_text(json.dumps(out, indent=1) + "\n")
    for k, v in out.items():
        print(k, json.dumps({a: b for a, b in v.items() if a != "per_link_unobservable_windows"}) if isinstance(v, dict) else v)


if __name__ == "__main__" and len(sys.argv) <= 2:
    main()


def convergence_summary(path):
    rows = [json.loads(x) for x in Path(path).read_text().splitlines()]
    out = {}
    for cfg in dict.fromkeys(r["config"] for r in rows):
        R = [r for r in rows if r["config"] == cfg]
        key = {(r["link"], r["rays"], r["seed"]): r for r in R}
        rays_list = sorted({r["rays"] for r in R})
        res = {}
        for rays in rays_list:
            for seed in (1, 101):
                X = [key[(l, rays, seed)] for l in range(12) if (l, rays, seed) in key]
                if not X:
                    continue
                res[f"{rays}/seed{seed}"] = dict(
                    links=len(X),
                    weak_unobservable_w0=f"{sum(unobs(x['windows'][0]) for x in X if x['group'].startswith('weak'))}/{sum(x['group'].startswith('weak') for x in X)}",
                    strong_unobservable_w0=f"{sum(unobs(x['windows'][0]) for x in X if x['group'].startswith('strong'))}/{sum(x['group'].startswith('strong') for x in X)}",
                    unobservable_windows=f"{sum(unobs(w) for x in X for w in x['windows'])}/{2 * len(X)}",
                    dprime_gt_1_windows=f"{sum(w['left_right_dprime_esp32'] > 1 for x in X for w in x['windows'])}/{2 * len(X)}",
                    median_person_effect=float(np.median([w["person_effect"] for x in X for w in x["windows"]])),
                    median_seconds=float(np.median([x["seconds"] for x in X])))
            # seed stability at this ray count: |effect(seed 1) - effect(seed 101)| < effect(seed 1), per link and window
            pairs = [(key[(l, rays, 1)], key[(l, rays, 101)]) for l in range(12) if (l, rays, 1) in key and (l, rays, 101) in key]
            if pairs:
                st = [abs(a["windows"][w]["person_effect"] - b["windows"][w]["person_effect"]) < a["windows"][w]["person_effect"] for a, b in pairs for w in (0, 1)]
                lr = [abs(a["windows"][w]["lr_mean_abs_diff"] - b["windows"][w]["lr_mean_abs_diff"]) / (a["windows"][w]["lr_mean_abs_diff"] + 1e-12) for a, b in pairs for w in (0, 1)]
                same = [(unobs(a["windows"][w]) == unobs(b["windows"][w])) for a, b in pairs for w in (0, 1)]
                res[f"{rays}/seed_stability"] = dict(links=len(pairs), effect_change_lt_effect_windows=f"{sum(st)}/{len(st)}",
                                                    links_stable_both_windows=f"{sum(st[2 * i] and st[2 * i + 1] for i in range(len(pairs)))}/{len(pairs)}",
                                                    same_presence_class_windows=f"{sum(same)}/{len(same)}",
                                                    lr_difference_median_rel_change=float(np.median(lr)))
        # ray convergence vs the largest ray count (seed 1)
        top = rays_list[-1]
        for rays in rays_list[:-1]:
            pairs = [(key[(l, rays, 1)], key[(l, top, 1)]) for l in range(12) if (l, rays, 1) in key and (l, top, 1) in key]
            if not pairs:
                continue
            ch_un = abs(sum(unobs(a["windows"][0]) for a, _ in pairs) - sum(unobs(b["windows"][0]) for _, b in pairs))
            rel = [abs(a["windows"][w]["person_effect"] - b["windows"][w]["person_effect"]) / (b["windows"][w]["person_effect"] + 1e-12) for a, b in pairs for w in (0, 1)]
            pw = [abs((a["empty_power_db"] or 0) - (b["empty_power_db"] or 0)) for a, b in pairs]
            lr = [abs(a["windows"][w]["lr_mean_abs_diff"] - b["windows"][w]["lr_mean_abs_diff"]) / (b["windows"][w]["lr_mean_abs_diff"] + 1e-12) for a, b in pairs for w in (0, 1)]
            res[f"{rays}_vs_{top}"] = dict(links=len(pairs), change_in_unobservable_links_w0=ch_un,
                                           person_effect_median_rel_change=float(np.median(rel)), person_effect_p90_rel_change=float(np.percentile(rel, 90)),
                                           empty_power_median_abs_change_db=float(np.median(pw)), lr_difference_median_rel_change=float(np.median(lr)))
        out[cfg] = res
    return out


def motion_summary(path):
    rows = [json.loads(x) for x in Path(path).read_text().splitlines()]
    out = {}
    for cfg in dict.fromkeys(r["config"] for r in rows):
        R = [r for r in rows if r["config"] == cfg]
        v = {}
        for name in R[0]["variants"]:
            E = [r["variants"][name]["person_effect"] for r in R]
            T = [r["variants"][name]["temporal_variation"] for r in R]
            v[name] = dict(links=len(R), unobservable=f"{sum(e < 1e-5 for e in E)}/{len(R)}", median_person_effect=float(np.median(E)),
                           median_temporal_variation=float(np.median(T)), static_amplitude=f"{sum(t < 1e-5 for t in T)}/{len(R)}")
        seg = {k: float(np.median([r["segmentation"][k] for r in R])) for k in R[0]["segmentation"]}
        seg["coarse_boundary_over_within"] = float(np.median([r["segmentation"]["coarse_boundary_jump"] / (r["segmentation"]["coarse_within_step"] + 1e-12) for r in R]))
        out[cfg] = dict(variants=v, segmentation_median=seg)
    return out


if __name__ == "__main__" and len(sys.argv) > 2 and sys.argv[2] in ("convergence", "motion"):
    fn = {"convergence": convergence_summary, "motion": motion_summary}[sys.argv[2]]
    res = fn(sys.argv[1])
    Path(sys.argv[1]).with_name(f"summary_{Path(sys.argv[1]).stem}.json").write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps(res, indent=1))


def multistop_summary(directory, tag):
    """Identical aggregation to spatial_diversity_check.pairs_complex (8 ESP32 draws per observation, d' on the
    reference-free amplitude-shape summary): one / same3 / diff3 (mean of per-observation d'), best-of-3 and pooled."""
    sys.path[:0] = [str(ROOT / "simulation/robot_testing")]
    from complex_csi_study import esp32_impair
    from spatial_diversity_check import dprime, rel, shape
    surv = {k: [] for k in ("one", "same3", "diff3", "same3_best_of_3_optimistic", "diff3_best_of_3_optimistic",
                            "same3_pooled_draws", "diff3_pooled_draws")}
    clean = dict(one=0, same3=0, diff3=0)
    files = sorted(Path(directory).glob(f"link*_{tag}.npz"))
    for n, f in enumerate(files, 1):
        d = np.load(f)
        rng = np.random.default_rng(n)
        for key, obs in (("one", (1,)), ("same3", (1, 3, 4)), ("diff3", (0, 1, 2))):
            if all(rel(d[f"L{o}"], d[f"R{o}"]) < 1e-5 for o in obs):
                clean[key] += 1
        draw = lambda k: np.stack([shape(esp32_impair(d[k], rng)) for _ in range(8)])
        dl = {o: draw(f"L{o}") for o in range(5)}
        dr = {o: draw(f"R{o}") for o in range(5)}
        surv["one"].append(dprime(dl[1], dr[1]))
        for key, obs in (("same3", (1, 3, 4)), ("diff3", (0, 1, 2))):
            per = [dprime(dl[o], dr[o]) for o in obs]
            surv[key].append(float(np.mean(per)))
            surv[key + "_best_of_3_optimistic"].append(max(per))
            surv[key + "_pooled_draws"].append(dprime(np.concatenate([dl[o] for o in obs]), np.concatenate([dr[o] for o in obs])))
    return dict(pairs=len(files), clean_indistinguishable=clean,
                after_esp32_impairments={k: dict(share_dprime_gt_1=round(float(np.mean(np.array(v) > 1)), 3),
                                                 median_dprime=round(float(np.median(v)), 3)) for k, v in surv.items()})


if __name__ == "__main__" and len(sys.argv) > 2 and sys.argv[2] == "multistop":
    r = multistop_summary(sys.argv[1], sys.argv[3])
    (Path(sys.argv[1]) / f"summary_{sys.argv[3]}.json").write_text(json.dumps(r, indent=1) + "\n")
    print(json.dumps(r, indent=1))


# =========================================================================== Phase 3.5: per-seed convergence (13 Dec)
def _shape_sig(h):
    a = np.abs(h).mean(0)
    return a / (a.mean() + 1e-12)


def per_seed_convergence(jsonl, config_prefix, load):
    """Per seed: presence class changes, person-effect drift (median / P90) for 200k->1M and 500k->1M from the JSON;
    spatial stability from raw CFRs via load(link, rays, seed) -> dict(occ0, occ2, par0, par2, emp):
    (a) L-R CFR difference drift ||D_r - D_1M|| / ||D_1M||; (b) correlation of the reference-free amplitude-shape
    L-R signature between r and 1M; (c) at 1M, seed noise floor ||D_s1 - D_s101|| / ||D_1M,s1|| (< 1 = the spatial
    difference is larger than ray-sampling noise) and the same for the amplitude-shape signature."""
    rows = [json.loads(x) for x in Path(jsonl).read_text().splitlines()]
    R = {(r["link"], r["rays"], r["seed"]): r for r in rows if r["config"].startswith(config_prefix)}
    out = {}
    for seed in (1, 101):
        for lo in (200000, 500000):
            eff, cls, ddrift, corr = [], 0, [], []
            for l in range(12):
                a, b = R.get((l, lo, seed)), R.get((l, 1000000, seed))
                if a is None or b is None:
                    continue
                cls += int(unobs(a["windows"][0]) != unobs(b["windows"][0]))
                for k in (0, 1):
                    eff.append(abs(a["windows"][k]["person_effect"] - b["windows"][k]["person_effect"]) / (b["windows"][k]["person_effect"] + 1e-12))
                if load is not None:
                    A, B = load(l, lo, seed), load(l, 1000000, seed)
                    for w in (0, 2):
                        Da, Db = A[f"occ{w}"] - A[f"par{w}"], B[f"occ{w}"] - B[f"par{w}"]
                        ddrift.append(float(np.linalg.norm(Da - Db) / (np.linalg.norm(Db) + 1e-12)))
                        sa = _shape_sig(A[f"occ{w}"]) - _shape_sig(A[f"par{w}"])
                        sb = _shape_sig(B[f"occ{w}"]) - _shape_sig(B[f"par{w}"])
                        corr.append(float(np.corrcoef(sa, sb)[0, 1]))
            key = f"seed{seed} {lo // 1000}k->1M"
            out[key] = dict(links=len(eff) // 2, presence_class_changes_w0=cls,
                            person_effect_drift_median=float(np.median(eff)), person_effect_drift_p90=float(np.percentile(eff, 90)))
            if ddrift:
                out[key].update(lr_cfr_difference_drift_median=float(np.median(ddrift)), lr_cfr_difference_drift_p90=float(np.percentile(ddrift, 90)),
                                lr_shape_signature_corr_median=float(np.median(corr)), lr_shape_signature_corr_p10=float(np.percentile(corr, 10)))
    if load is not None:
        floor, floor_shape = [], []
        for l in range(12):
            try:
                A, B = load(l, 1000000, 1), load(l, 1000000, 101)
            except FileNotFoundError:
                continue
            for w in (0, 2):
                Da, Db = A[f"occ{w}"] - A[f"par{w}"], B[f"occ{w}"] - B[f"par{w}"]
                floor.append(float(np.linalg.norm(Da - Db) / (np.linalg.norm(Da) + 1e-12)))
                sa = _shape_sig(A[f"occ{w}"]) - _shape_sig(A[f"par{w}"])
                sb = _shape_sig(B[f"occ{w}"]) - _shape_sig(B[f"par{w}"])
                floor_shape.append(float(np.linalg.norm(sa - sb) / (np.linalg.norm(sa) + 1e-12)))
        out["1M seed noise floor (seed1 vs seed101)"] = dict(
            windows=len(floor), lr_cfr_noise_over_signal_median=float(np.median(floor)), lr_cfr_noise_over_signal_p90=float(np.percentile(floor, 90)),
            windows_signal_exceeds_noise=f"{sum(f < 1 for f in floor)}/{len(floor)}",
            lr_shape_noise_over_signal_median=float(np.median(floor_shape)), lr_shape_noise_over_signal_p90=float(np.percentile(floor_shape, 90)),
            shape_windows_signal_exceeds_noise=f"{sum(f < 1 for f in floor_shape)}/{len(floor_shape)}")
    return out


def segment_summary(directory, label="E centreline d10", rays=500000):
    """Render-segment duration: boundary jumps, periodic spectral artefact at the segment frequency and harmonics
    (excess over the finest available reference render in the same bins), and deviation from the reference."""
    sys.path[:0] = [str(ROOT / "simulation/robot_testing")]
    import v6_geometry_audit as g
    freqs = np.fft.rfftfreq(400, 0.01)
    res = {50: [], 25: [], 10: []}
    for li in range(12):
        load = lambda seg: np.load(g.cache_path(directory, "seg", label, rays, 1, seg, li))["occ"]
        try:
            occ = {seg: load(seg) for seg in (50, 25, 10)}
        except FileNotFoundError:
            continue
        ref_seg = 5 if g.cache_path(directory, "seg", label, rays, 1, 5, li).is_file() else 10
        ref = load(ref_seg)
        spec = lambda h: (np.abs(np.fft.rfft(np.abs(h) - np.abs(h).mean(0), axis=0)) ** 2).mean(1)
        P_ref = spec(ref)
        breath = P_ref[(freqs >= 0.2) & (freqs <= 1.5)].sum()
        for seg, h in occ.items():
            if seg == ref_seg:
                continue
            d = np.abs(np.diff(h, axis=0)).mean(1) / (np.abs(h).mean() + 1e-12)
            b = np.array([(k + 1) % seg == 0 for k in range(len(d))])
            f0 = 100.0 / seg
            harm = np.zeros_like(freqs, bool)
            for k in range(1, 4):
                if k * f0 < 50:
                    harm |= np.abs(freqs - k * f0) <= 0.25
            P = spec(h)
            res[seg].append(dict(link=li, ref_seg=ref_seg, boundary_over_within=float(d[b].mean() / (d[~b].mean() + 1e-12)),
                                 harmonic_power_over_reference=float(P[harm].sum() / (P_ref[harm].sum() + 1e-30)),
                                 harmonic_excess_over_breathing_band=float((P[harm].sum() - P_ref[harm].sum()) / (breath + 1e-30)),
                                 deviation_from_reference_max=float(np.abs(h - ref).max() / (np.abs(ref).mean() + 1e-12)),
                                 deviation_from_reference_mean=float(np.abs(h - ref).mean() / (np.abs(ref).mean() + 1e-12))))
    out = {}
    for seg, R in res.items():
        if not R:
            continue
        out[f"{seg / 100:.2f} s segments"] = {k: dict(median=float(np.median([r[k] for r in R])), p90=float(np.percentile([r[k] for r in R], 90)))
                                              for k in R[0] if k not in ("link", "ref_seg")}
        out[f"{seg / 100:.2f} s segments"]["links"] = len(R)
        out[f"{seg / 100:.2f} s segments"]["reference"] = sorted({r["ref_seg"] for r in R})
    return out
