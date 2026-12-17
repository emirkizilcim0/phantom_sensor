"""E1 Stage 1 evaluation (v6, 14 Dec 2026), written BEFORE any E1 result. Frozen criteria: E1_design_frozen.md §7 + A1/A2.

Predictions: stage1_results/pred_{variant}_fold{k}_seed{s}.npz, averaged over seeds (and over the 8 test draws, already
averaged in training). Clustered 95% CIs: bootstrap over the 56 clusters with complete pairs (pairs metrics) or all
clusters (mission metrics), 10,000 resamples, seed fixed.

Primary (along-route side): balanced accuracy over COMPLETE pairs (both members accepted), matched B/L moving.
  PASS: acc >= 0.60 AND acc - strongest(map_only, shuffled_csi) >= 0.05 AND CI lower > 0 AND CI half-width <= 0.10;
  INCONCLUSIVE: point estimates meet the first two but the CI includes 0, or the half-width > 0.10; FAIL otherwise.
  Required before claiming "spatial information" if PASS: improvement over shuffled_pose > 0 (CI) and the pair
  ordering test (score of the ahead member > score of the behind member) > 0.5.
Localization (all occupied Stage-1 missions; heatmap argmax and expectation): median / P90 error, within 1 / 2 m,
  along-route |dx| and perpendicular |dy| (route frame), improvements over map_only and shuffled_csi (cluster CIs).
Presence: threshold = 95th percentile of the empty missions' presence scores (matched 5% false alarms), recall on
  occupied missions; AUC.
Everything pooled and per source (S3DIS / procedural), by motion (B / L) and by approach (with / without).
    python simulation/robot_testing/e1_eval.py -> slam_out/v6/e1/stage1_results/evaluation.json + report.md
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "simulation/robot_testing")]
RES = ROOT / "slam_out/v6/e1/stage1_results"
from e1_data import GRID, CELL, cell_centres  # noqa: E402  (single source of the heatmap geometry)
VARIANTS = ("main", "map_only", "geometry_only", "csi_only", "shuffled_csi", "shuffled_pose")
B = 10000


def load_meta():
    from e1_data import FEAT
    from e1_render import stage1_missions, key
    folds = json.loads((ROOT / "slam_out/v6/e1/folds.json").read_text())
    cl_of = {room: c["cluster"] for c in folds["clusters"] for room in c["rooms"]}
    M = {}
    for src, i, s in stage1_missions():
        d = np.load(FEAT / f"{key(src, i, s)}.npz")
        meta = json.loads(str(d["meta"]))
        meta.update(cluster=cl_of[s["room"]], target=d["target"].tolist())
        M[meta["key"]] = meta
    return M


def load_swaps(variant):
    S = {}
    for f in complete_seed_files(variant):
        d = np.load(f)
        if "swap_side" not in d.files:
            continue
        for c, x, v in zip(d["swap_csi_keys"], d["swap_ctx_keys"], d["swap_side"]):
            S.setdefault((str(c), str(x)), []).append(float(v))
    return {k: float(np.mean(v)) for k, v in S.items()}


def load_fold_presence(variant):
    """Per test fold: seed-averaged validation and test presence scores of that fold's models."""
    F = {}
    for f in complete_seed_files(variant):
        k = int(f.stem.split("fold")[1].split("_")[0])
        d = np.load(f)
        if "val_pres" not in d.files:
            continue
        e = F.setdefault(k, dict(val={}, test={}))
        for kk, p in zip(d["val_keys"], d["val_pres"]):
            e["val"].setdefault(str(kk), []).append(float(p))
        for kk, p in zip(d["keys"], d["pres"]):
            e["test"].setdefault(str(kk), []).append(float(p))
    return {k: {part: {kk: float(np.mean(v)) for kk, v in e[part].items()} for part in e} for k, e in F.items()}


def complete_seed_files(variant):
    """Only seeds with all 5 folds (a budget stop must not mix seeds unevenly across missions)."""
    import os
    files = sorted(RES.glob(f"pred_{variant}_fold*_seed*.npz"))
    if os.environ.get("E1_EVAL_PARTIAL"):
        return files
    by = {}
    for f in files:
        by.setdefault(f.stem.split("_seed")[1], []).append(f)
    return [f for s_, fs in by.items() if len(fs) == 5 for f in fs]


def load_preds(variant):
    P = {}
    for f in complete_seed_files(variant):
        d = np.load(f)
        for k, h, s, p in zip(d["keys"], d["heat"], d["side"], d["pres"]):
            P.setdefault(str(k), []).append((h.astype(np.float32), float(s), float(p)))
    return {k: (np.mean([x[0] for x in v], 0), np.mean([x[1] for x in v]), np.mean([x[2] for x in v]), len(v)) for k, v in P.items()}


def cell_xy():
    return cell_centres()


def verdict(acc, improvement, ci_lower, halfwidth):
    """Frozen §7 (E1_design_frozen.md): a CI half-width > 0.10 is INCONCLUSIVE whatever the point estimate; otherwise
    PASS if acc >= 0.60, improvement >= 0.05 and CI lower > 0; INCONCLUSIVE if the point estimates meet both thresholds
    but the CI includes 0; FAIL otherwise."""
    if halfwidth > 0.10:
        return "INCONCLUSIVE"
    if acc >= 0.60 and improvement >= 0.05:
        return "PASS" if ci_lower > 0 else "INCONCLUSIVE"
    return "FAIL"


def cluster_boot(units, values_fn, rng):
    """values_fn(list_of_unit_indices) -> statistic; units: array of cluster labels per item."""
    uc = np.unique(units)
    idx = {c: np.flatnonzero(units == c) for c in uc}
    est = values_fn(np.arange(len(units)))
    bs = np.array([values_fn(np.concatenate([idx[c] for c in rng.choice(uc, len(uc))])) for _ in range(B)])
    lo, hi = np.nanpercentile(bs, [2.5, 97.5])
    return dict(estimate=float(est), ci95=[float(lo), float(hi)], halfwidth=float((hi - lo) / 2), clusters=int(len(uc)))


def main():
    M = load_meta()
    M_all = M                                              # full metadata (validation lookups)
    preds = {v: load_preds(v) for v in VARIANTS}
    preds = {v: p for v, p in preds.items() if p}
    swaps = {v: load_swaps(v) for v in ("main", "map_only") if v in preds}
    import os
    cover = {v: len(set(M) & set(p)) for v, p in preds.items()}
    if os.environ.get("E1_EVAL_PARTIAL"):                 # smoke tests only: evaluate the missions every variant predicted
        common = set.intersection(*[set(p) for p in preds.values()])
        M = {k: m for k, m in M.items() if k in common}
    else:
        missing = {v: len(M) - c for v, c in cover.items() if c < len(M)}
        decisive = [v for v in ("main", "map_only", "shuffled_csi") if v in missing or v not in preds]
        if decisive:
            raise SystemExit(f"decisive variants incomplete or missing: {decisive} ({missing})")
        for v in missing:                                  # non-decisive control without full coverage: reported, not used
            print(f"NOTE: variant {v} incomplete ({missing[v]} missions) - excluded", flush=True)
            preds.pop(v)
            swaps.pop(v, None)
    assert "main" in preds, "no main predictions"
    rng = np.random.default_rng(20261214)
    XY = cell_xy()
    out = dict(variants=sorted(preds), n_predictions={v: len(p) for v, p in preds.items()},
               coverage=dict(stage1_missions_in_metadata=len(M_all),
                             evaluated_missions=len(M), predicted=cover))

    # ---------------- primary: complete pairs, along-route side
    occ_moving = [m for m in M.values() if m["kind"] == "matched" and m["motion"] in ("B", "L")]
    byp = {}
    for m in occ_moving:
        byp.setdefault((m["room"], m["tx_key"], m["motion"]), {})[m["label"]] = m
    pairs = [(d[1], d[0]) for d in byp.values() if 0 in d and 1 in d]          # (ahead member, behind member)

    def pair_table(subset):
        P = [p for p in pairs if subset(p[0])]
        cl = np.array([p[0]["cluster"] for p in P])
        acc = {v: np.array([(float(pr[p[0]["key"]][1] > 0.5) + float(pr[p[1]["key"]][1] <= 0.5)) / 2 for p in P]) for v, pr in preds.items()}   # float: numpy bool + bool is OR
        order = {v: np.array([float(pr[p[0]["key"]][1] > pr[p[1]["key"]][1]) for p in P]) for v, pr in preds.items()}
        return P, cl, acc, order

    def primary(subset, name):
        P, cl, acc, order = pair_table(subset)
        if not P:
            return None
        res = dict(pairs=len(P), clusters=int(len(np.unique(cl))),
                   balanced_accuracy={v: float(a.mean()) for v, a in acc.items()},
                   pair_ordering_accuracy={v: float(o.mean()) for v, o in order.items()})
        ctrls = [c for c in ("map_only", "shuffled_csi") if c in acc]
        strongest = max(ctrls, key=lambda c: acc[c].mean())
        res["strongest_control"] = strongest
        for c in [c for c in VARIANTS if c != "main" and c in acc]:
            d = acc["main"] - acc[c]
            res[f"main_minus_{c}"] = cluster_boot(cl, lambda ix, d=d: d[ix].mean(), rng)
        res["main_ordering_ci"] = cluster_boot(cl, lambda ix: order["main"][ix].mean(), rng)
        a, imp = acc["main"].mean(), res[f"main_minus_{strongest}"]
        crit = dict(acc_ge_060=bool(a >= 0.60), improvement_ge_005=bool(imp["estimate"] >= 0.05),
                    ci_lower_gt_0=bool(imp["ci95"][0] > 0), ci_halfwidth_le_010=bool(imp["halfwidth"] <= 0.10))
        v = verdict(a, imp["estimate"], imp["ci95"][0], imp["halfwidth"])
        res.update(criteria=crit, verdict=v)
        sw = swap_diagnostic(P)
        res["pair_swap"] = sw
        res["spatial_claim_checks"] = dict(
            applies=v == "PASS",
            over_shuffled_pose_ci_lower_gt_0=bool(res.get("main_minus_shuffled_pose", {}).get("ci95", [0])[0] > 0),
            pair_swap_flip_rate_gt_05=bool(sw.get("main", {}).get("flip_rate", 0) > 0.5))
        return res

    def swap_diagnostic(P):
        """Counterfactual: member A's CSI in partner B's context vs B's own prediction. Seed-averaged."""
        keys = {m["key"] for pr in P for m in pr}
        out = {}
        for v in ("main", "map_only"):
            if v not in swaps:
                continue
            S = {k: val for k, val in swaps[v].items() if k[0] in keys and k[1] in keys}
            if not S:
                continue
            ch, flip, follow = [], [], []
            for (csi_k, ctx_k), p_swap in S.items():
                p_ctx, p_csi = preds[v][ctx_k][1], preds[v][csi_k][1]
                ch.append(abs(p_swap - p_ctx))
                flip.append(float((p_swap > 0.5) != (p_ctx > 0.5)))
                follow.append(float((p_swap > 0.5) == (p_csi > 0.5)))
            out[v] = dict(swaps=len(S), mean_abs_prediction_change=float(np.mean(ch)), median_abs_prediction_change=float(np.median(ch)),
                          flip_rate=float(np.mean(flip)), follows_swapped_csi_rate=float(np.mean(follow)))
        return out
    out["primary_along_route"] = dict(
        pooled=primary(lambda m: True, "pooled"),
        s3dis=primary(lambda m: m["source"] == "s3dis", "s3dis"),
        procedural=primary(lambda m: m["source"] == "procedural", "procedural"),
        motion_B=primary(lambda m: m["motion"] == "B", "B"), motion_L=primary(lambda m: m["motion"] == "L", "L"),
        with_approach=primary(lambda m: m["approach"], "approach"), without_approach=primary(lambda m: not m["approach"], "no approach"))

    # ---------------- localization: all occupied Stage-1 missions
    occ = [m for m in M.values() if m["kind"] != "empty"]

    def loc_metrics(subset):
        O = [m for m in occ if subset(m)]
        if not O:
            return None
        cl = np.array([m["cluster"] for m in O])
        T = np.array([m["target"] for m in O])
        per = {}
        for v, pr in preds.items():
            H = np.stack([pr[m["key"]][0] for m in O])
            am = XY[H.argmax(1)]
            ex = H @ XY
            for kind, est in (("argmax", am), ("expectation", ex)):
                err = np.linalg.norm(est - T, axis=1)
                per[(v, kind)] = dict(err=err, dx=np.abs(est[:, 0] - T[:, 0]), dy=np.abs(est[:, 1] - T[:, 1]))
        res = dict(missions=len(O), clusters=int(len(np.unique(cl))))
        for (v, kind), e in per.items():
            res[f"{v}/{kind}"] = dict(median_error_m=float(np.median(e["err"])), p90_error_m=float(np.percentile(e["err"], 90)),
                                      within_1m=float((e["err"] <= 1).mean()), within_2m=float((e["err"] <= 2).mean()),
                                      median_along_route_abs_error_m=float(np.median(e["dx"])),
                                      median_perpendicular_abs_error_m=float(np.median(e["dy"])))
        for kind in ("argmax", "expectation"):
            for c in ("map_only", "shuffled_csi"):
                if (c, kind) not in per:
                    continue
                a, b = per[("main", kind)], per[(c, kind)]
                res[f"improvement_over_{c}/{kind}"] = {
                    "median_error_reduction_m": cluster_boot(cl, lambda ix: np.median(b["err"][ix]) - np.median(a["err"][ix]), rng),
                    "p90_error_reduction_m": cluster_boot(cl, lambda ix: np.percentile(b["err"][ix], 90) - np.percentile(a["err"][ix], 90), rng),
                    "within_1m_gain": cluster_boot(cl, lambda ix: (a["err"][ix] <= 1).mean() - (b["err"][ix] <= 1).mean(), rng),
                    "within_2m_gain": cluster_boot(cl, lambda ix: (a["err"][ix] <= 2).mean() - (b["err"][ix] <= 2).mean(), rng),
                    "along_route_error_reduction_m": cluster_boot(cl, lambda ix: np.median(b["dx"][ix]) - np.median(a["dx"][ix]), rng),
                    "perpendicular_error_reduction_m": cluster_boot(cl, lambda ix: np.median(b["dy"][ix]) - np.median(a["dy"][ix]), rng)}
        return res
    out["localization"] = dict(pooled=loc_metrics(lambda m: True), s3dis=loc_metrics(lambda m: m["source"] == "s3dis"),
                               procedural=loc_metrics(lambda m: m["source"] == "procedural"))

    # ---------------- presence at matched 5% false alarms
    def presence(subset):
        A = [m for m in M.values() if subset(m)]
        y = np.array([m["kind"] != "empty" for m in A])
        cl = np.array([m["cluster"] for m in A])
        if y.all() or not y.any():
            return None
        res = dict(occupied=int(y.sum()), empty=int((~y).sum()))
        recall = {}
        for v, pr in preds.items():
            s = np.array([pr[m["key"]][2] for m in A])
            th = np.percentile(s[~y], 95)
            recall[v] = (s > th)[y].astype(float)
            from sklearn.metrics import roc_auc_score
            res[v] = dict(threshold=float(th), recall_at_5pct_fa=float((s[y] > th).mean()), false_alarm=float((s[~y] > th).mean()),
                          auc=float(roc_auc_score(y, s)))
        for c in ("map_only", "shuffled_csi"):
            if c in recall:
                d = recall["main"] - recall[c]
                res[f"recall_gain_over_{c}"] = cluster_boot(cl[y], lambda ix, d=d: d[ix].mean(), rng)
        return res
    out["presence_descriptive_test_operating_point"] = dict(
        note="threshold = 95th percentile of the TEST empties (descriptive ROC operating point, not a deployable threshold)",
        pooled=presence(lambda m: True), s3dis=presence(lambda m: m["source"] == "s3dis"),
        procedural=presence(lambda m: m["source"] == "procedural"))

    def calibrated(subset):
        """Threshold frozen per fold on that fold's VALIDATION empties (95th percentile), applied to its test missions."""
        res, hits = {}, {}
        for v in preds:
            F = load_fold_presence(v)
            if not F:
                continue
            ys, ss, ths, ks = [], [], {}, []
            for k, e in F.items():
                ve = [p for kk, p in e["val"].items() if M_all[kk]["kind"] == "empty"]
                th = float(np.percentile(ve, 95))
                ths[k] = dict(threshold=th, validation_empties=len(ve))
                for kk, p in e["test"].items():
                    if kk in M and subset(M[kk]):
                        ys.append(M[kk]["kind"] != "empty")
                        ss.append(p > th)
                        ks.append(kk)
            ys, ss = np.array(ys), np.array(ss)
            res[v] = dict(test_recall=float(ss[ys].mean()), test_false_alarm_actual=float(ss[~ys].mean()),
                          test_occupied=int(ys.sum()), test_empty=int((~ys).sum()), fold_thresholds=ths)
            hits[v] = dict(zip(ks, ss.astype(float)))
        occ_keys = [k for k in hits.get("main", {}) if M[k]["kind"] != "empty"]
        cl = np.array([M[k]["cluster"] for k in occ_keys])
        for c in ("map_only", "shuffled_csi"):
            if c in hits and occ_keys:
                d = np.array([hits["main"][k] - hits[c][k] for k in occ_keys])
                res[f"recall_gain_over_{c}"] = cluster_boot(cl, lambda ix, d=d: d[ix].mean(), rng)
        return res
    out["presence_validation_calibrated"] = dict(
        note="per-fold threshold frozen on validation empties (95th percentile); test recall and ACTUAL test false-alarm rate",
        pooled=calibrated(lambda m: True), s3dis=calibrated(lambda m: m["source"] == "s3dis"),
        procedural=calibrated(lambda m: m["source"] == "procedural"))
    (RES / "evaluation.json").write_text(json.dumps(out, indent=1, default=float) + "\n")
    p = out["primary_along_route"]["pooled"]
    print("PRIMARY (along-route, pooled):", p["verdict"], "acc", {k: round(v, 3) for k, v in p["balanced_accuracy"].items()},
          "improvement over", p["strongest_control"], p[f"main_minus_{p['strongest_control']}"])


if __name__ == "__main__":
    main()
