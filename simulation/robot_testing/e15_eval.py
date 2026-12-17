"""E1.5 evaluation (CPU). Reads slam_out/v6/e1_5/runs/*.npz -> slam_out/v6/e1_5/evaluation.json.
Exploratory (frozen design E1_5_design_frozen.md section 1, section 4). Same pair / bootstrap conventions as e1_eval."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "simulation/robot_testing")]
import e15_lab as L  # noqa: E402

OUT = L.OUT
B = 10_000
RNG = np.random.default_rng(20261214)


def boot(cl, fn):
    uc = np.unique(cl)
    ix = {c: np.flatnonzero(cl == c) for c in uc}
    est = fn(np.arange(len(cl)))
    bs = np.array([fn(np.concatenate([ix[c] for c in RNG.choice(uc, len(uc))])) for _ in range(B)])
    lo, hi = np.nanpercentile(bs, [2.5, 97.5])
    return dict(estimate=float(est), ci95=[float(lo), float(hi)], halfwidth=float((hi - lo) / 2), clusters=int(len(uc)))


def load_run(name, seed=0, ckpt=None):
    f = OUT / "runs" / f"{name}_seed{seed}.npz"
    if not f.is_file():
        return None
    z = np.load(f)
    cfg = json.loads(str(z["cfg"]))
    ckpt = ckpt or cfg["ckpt"][0]
    g = lambda part, k: z[f"{ckpt}/{part}/{k}"]
    out = {}
    for part in ("test", "val"):
        out[part] = {k: g(part, k) for k in ("idx", "side", "pres", "xy_exp", "xy_arg", "xy_exp_mean", "xy_arg_mean")}
    out["cfg"], out["ckpt"] = cfg, ckpt
    if f"{ckpt}/states" in z.files:
        out["states"] = z[f"{ckpt}/states"].reshape(5, -1, 96)
    out["val_fold_of_test"] = None
    return out


def per_mission(run, part="test", key="side", single=False):
    """mission index -> prediction (8-draw mean, or draw 16 only)."""
    r = run[part]
    v = r[key][:, 0] if single else r[key].mean(1)
    return dict(zip(r["idx"].tolist(), v.tolist()))


# --------------------------------------------------------------------------- side
def side_table(D, preds, pairs):
    acc = np.array([(float(preds[a] > 0.5) + float(preds[b] <= 0.5)) / 2 for a, b in pairs])
    order = np.array([float(preds[a] > preds[b]) for a, b in pairs])
    same = np.array([float((preds[a] > 0.5) == (preds[b] > 0.5)) for a, b in pairs])
    return acc, order, same


def side_eval(D, runs, control="B1s_side_shuffled_dyn", subsets=None):
    pairs = L.pairs_of(D, np.arange(len(D["meta"])))
    cl = np.array([D["cluster"][a] for a, _ in pairs])
    res = {}
    ctrl = runs.get(control)
    for name, run in runs.items():
        if run is None:
            continue
        r = {}
        for single in (False, True):
            p = per_mission(run, single=single)
            acc, order, same = side_table(D, p, pairs)
            row = dict(balanced_accuracy=float(acc.mean()), acc_ci=boot(cl, lambda ix: acc[ix].mean()),
                       pair_ordering=float(order.mean()), same_decision_fraction=float(same.mean()))
            if ctrl is not None and name != control:
                pc = per_mission(ctrl, single=single)
                acc_c = side_table(D, pc, pairs)[0]
                d = acc - acc_c
                row["control"] = control
                row["control_accuracy"] = float(acc_c.mean())
                row["gain_over_control"] = boot(cl, lambda ix: d[ix].mean())
                row["learnable_signal_yardstick"] = bool(acc.mean() >= 0.60 and d.mean() >= 0.05 and row["gain_over_control"]["ci95"][0] > 0)
            r["single_draw16" if single else "mean_8_draws"] = row
        res[name] = r
    return res, pairs


def side_strata(D, run, pairs):
    """Exploratory strata for one side run (8-draw mean); geometry used only for stratification."""
    p = per_mission(run)
    acc = side_table(D, p, pairs)[0]
    cl = np.array([D["cluster"][a] for a, _ in pairs])
    M = D["meta"]
    tx_d = np.array([np.linalg.norm(D["tx"][a]) for a, _ in pairs])                    # Tx distance from route centre
    perp = np.array([abs(D["target"][a][1]) for a, _ in pairs])                         # person perpendicular distance
    along = np.array([abs(D["target"][a][0]) for a, _ in pairs])
    spacing = np.array([D["stops"][a][2][0] - D["stops"][a][0][0] for a, _ in pairs])
    groups = {
        "tx": np.array([M[a]["tx_key"] for a, _ in pairs]),
        "motion": np.array([M[a]["motion"] for a, _ in pairs]),
        "source": np.array([M[a]["source"] for a, _ in pairs]),
        "approach": np.array([str(M[a]["approach"]) for a, _ in pairs]),
        "wall_material": np.array([str(M[a].get("wall_material")) for a, _ in pairs]),
        "tx_distance_tertile": tert(tx_d), "person_perpendicular_tertile": tert(perp),
        "person_along_tertile": tert(along), "stop_spacing_tertile": tert(spacing),
    }
    out = {}
    for g, lab in groups.items():
        out[g] = {}
        for v in sorted(set(lab)):
            m = lab == v
            out[g][str(v)] = dict(pairs=int(m.sum()), clusters=int(len(np.unique(cl[m]))),
                                  accuracy=boot(cl[m], lambda ix, a=acc[m]: a[ix].mean()) if m.sum() > 1 else None)
    return out


def tert(x):
    q = np.quantile(x, [1 / 3, 2 / 3])
    lab = np.where(x <= q[0], "low", np.where(x <= q[1], "mid", "high"))
    return np.array([f"{l} ({lo:.2f}-{hi:.2f})" for l, lo, hi in zip(lab, np.where(lab == "low", x.min(), np.where(lab == "mid", q[0], q[1])),
                                                                     np.where(lab == "low", q[0], np.where(lab == "mid", q[1], x.max())))])


# --------------------------------------------------------------------------- localization
def loc_eval(D, runs, control="B2m_heat_maponly_dyn"):
    occ = np.flatnonzero(D["occ"])
    cl = D["cluster"][occ]
    res = {}
    errs = {}
    for name, run in runs.items():
        if run is None:
            continue
        r = run["test"]
        pos = {i: j for j, i in enumerate(r["idx"].tolist())}
        j = np.array([pos[i] for i in occ])
        t = D["target"][occ]
        row = {}
        for kind, xy in (("argmax", r["xy_arg_mean"][j]), ("expectation", r["xy_exp_mean"][j]), ("argmax_single_draw16", r["xy_arg"][j, 0])):
            e = np.linalg.norm(xy - t, axis=1)
            errs[(name, kind)] = (e, np.abs(xy[:, 0] - t[:, 0]), np.abs(xy[:, 1] - t[:, 1]))
            row[kind] = dict(median_error_m=float(np.median(e)), p90_error_m=float(np.percentile(e, 90)),
                             within_1m=float((e <= 1).mean()), within_2m=float((e <= 2).mean()),
                             median_along_abs_m=float(np.median(np.abs(xy[:, 0] - t[:, 0]))),
                             median_perp_abs_m=float(np.median(np.abs(xy[:, 1] - t[:, 1]))))
        res[name] = row
    for name in runs:
        if name == control or runs[name] is None or runs.get(control) is None:
            continue
        for kind in ("argmax", "expectation"):
            e, ex, ey = errs[(name, kind)]
            c, cx, cy = errs[(control, kind)]
            res[name][f"gain_over_{control}/{kind}"] = dict(
                median_error_reduction_m=boot(cl, lambda ix: np.median(c[ix]) - np.median(e[ix])),
                within_2m_gain=boot(cl, lambda ix: (e[ix] <= 2).mean() - (c[ix] <= 2).mean()),
                along_reduction_m=boot(cl, lambda ix: np.median(cx[ix]) - np.median(ex[ix])))
    return res


# --------------------------------------------------------------------------- presence
def pres_metrics(D, test_p, val_p, folds_of, cl, idx_all, extra=None):
    """test_p / val_p: mission -> score; per-fold threshold = 95th pct of that fold-model's validation empties."""
    occ = D["occ"]
    y = occ[idx_all]
    s = np.array([test_p[i] for i in idx_all])
    fired = np.zeros(len(idx_all), bool)
    thr = {}
    for k in range(5):
        vm = [i for i in val_p[k] if not occ[i]]
        thr[k] = float(np.percentile([val_p[k][i] for i in vm], 95))
        m = folds_of[idx_all] == k
        fired[m] = s[m] > thr[k]
    tp, fp = (fired & y).sum(), (fired & ~y).sum()
    prec = tp / max(tp + fp, 1)
    rec = fired[y].mean()
    from sklearn.metrics import roc_auc_score
    t5 = np.percentile(s[~y], 95)
    out = dict(calibrated=dict(recall=float(rec), false_alarm_actual=float(fired[~y].mean()), precision=float(prec),
                               f1=float(2 * prec * rec / max(prec + rec, 1e-9)), thresholds=thr),
               descriptive_matched5=dict(recall=float((s[y] > t5).mean()), false_alarm=float((s[~y] > t5).mean())),
               auc=float(roc_auc_score(y, s)),
               recall_ci=boot(cl[y], lambda ix, f=fired[y]: f[ix].mean()),
               fa_ci=boot(cl[~y], lambda ix, f=fired[~y]: f[ix].mean()))
    M = D["meta"]
    for gname, fn in (("tx", lambda m: m["tx_key"]), ("motion", lambda m: m["motion"]), ("source", lambda m: m["source"])):
        lab = np.array([str(fn(M[i])) for i in idx_all])
        out[f"by_{gname}"] = {v: dict(recall=float(fired[(lab == v) & y].mean()) if ((lab == v) & y).any() else None,
                                      false_alarm=float(fired[(lab == v) & ~y].mean()) if ((lab == v) & ~y).any() else None,
                                      occupied=int(((lab == v) & y).sum()), empty=int(((lab == v) & ~y).sum()))
                              for v in sorted(set(lab))}
    return out, fired


def presence_eval(D, runs):
    idx_all = np.arange(len(D["meta"]))
    cl = D["cluster"]
    res, fired_all = {}, {}
    for name, run in runs.items():
        if run is None:
            continue
        for single in (False, True):
            tp = per_mission(run, "test", "pres", single)
            vr = run["val"]
            # validation predictions are stored fold after fold, in the order the folds were trained (0..4)
            sizes = np.cumsum([0] + [int((D["fold"] == (k + 1) % 5).sum()) for k in range(5)])
            vpk = {}
            for k in range(5):
                sl = slice(sizes[k], sizes[k + 1])
                v = vr["pres"][sl, 0] if single else vr["pres"][sl].mean(1)
                vpk[k] = dict(zip(vr["idx"][sl].tolist(), v.tolist()))
            tag = f"{name}/{'single_draw16' if single else 'mean_8_draws'}"
            res[tag], fired_all[tag] = pres_metrics(D, tp, vpk, D["fold"], cl, idx_all)
    return res, fired_all


def e1_presence(D, variant):
    """E1 saved predictions (2 seeds averaged, 8-draw mean) with the same calibrated rule."""
    import e1_eval as E
    P = E.load_preds(variant)
    key_to_i = {m["key"]: i for i, m in enumerate(D["meta"])}
    tp = {key_to_i[k]: v[2] for k, v in P.items()}
    vpk = {}
    for f in E.complete_seed_files(variant):
        z = np.load(f)
        k = int(str(f).split("fold")[1][0])
        for kk, p in zip(z["val_keys"], z["val_pres"]):
            vpk.setdefault(k, {}).setdefault(key_to_i[str(kk)], []).append(float(p))
    vpk = {k: {i: np.mean(v) for i, v in d.items()} for k, d in vpk.items()}
    return pres_metrics(D, tp, vpk, D["fold"], D["cluster"], np.arange(len(D["meta"])))


# --------------------------------------------------------------------------- probes
def probes(D, runs):
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.preprocessing import StandardScaler
    out = {}
    pairs = L.pairs_of(D, np.arange(len(D["meta"])))
    cl = np.array([D["cluster"][a] for a, _ in pairs])
    for name, run in runs.items():
        if run is None or "states" not in run:
            continue
        S = run["states"]                                                     # [5 folds, 684, 96]
        side_p, pres_p = {}, {}
        for k in range(5):
            tr = np.flatnonzero(~np.isin(D["fold"], [k, (k + 1) % 5]))
            te = np.flatnonzero(D["fold"] == k)
            sc = StandardScaler().fit(S[k][tr])
            o = tr[D["occ"][tr]]
            m = LogisticRegression(max_iter=2000, C=1.0).fit(sc.transform(S[k][o]), D["side"][o] > 0.5)
            for i, p in zip(te, m.predict_proba(sc.transform(S[k][te]))[:, 1]):
                side_p[i] = p
            m = LogisticRegression(max_iter=2000, C=1.0).fit(sc.transform(S[k][tr]), D["occ"][tr])
            for i, p in zip(te, m.predict_proba(sc.transform(S[k][te]))[:, 1]):
                pres_p[i] = p
        acc = side_table(D, side_p, pairs)[0]
        y = D["occ"]
        out[name] = dict(side_probe_balanced_accuracy=boot(cl, lambda ix: acc[ix].mean()),
                         presence_probe_auc=float(roc_auc_score(y, [pres_p[i] for i in range(len(y))])))
    return out


def main():
    D = L.load(need_cfr=False)
    names = sorted({f.name.rsplit("_seed", 1)[0] for f in (OUT / "runs").glob("*_seed0.npz")})
    names = [n for n in names if not n.startswith("DEBUG") and not n.endswith("_folds234")]
    runs = {n: load_run(n) for n in names}
    a, b = load_run("DEBUG_P_cue010_dyn_folds01"), load_run("P_cue010_dyn_folds234")
    if a is not None and b is not None:                                     # AM1: folds 0-1 (debug, selected on validation) + 2-4
        m = dict(cfg=dict(b["cfg"], folds=[0, 1, 2, 3, 4], name="P_cue010_dyn"), ckpt=b["ckpt"])
        for part in ("test", "val"):
            m[part] = {k: np.concatenate([a[part][k], b[part][k]]) for k in a[part]}
        runs["P_cue010_dyn"] = m
        names.append("P_cue010_dyn")
    res = dict(note="E1.5 exploratory results (frozen design E1_5_design_frozen.md). Not a verdict; E1 FAIL stands.", runs=names)
    side_names = [n for n in names if runs[n]["cfg"]["w"]["side"] > 0]
    sr = {n: runs[n] for n in side_names}
    for b0 in ("B0_multitask", "B0_multitask_dyn"):
        if b0 in runs:
            sr[f"{b0}@side_ckpt"] = load_run(b0, ckpt="side")
    res["side"], pairs = side_eval(D, sr)
    for n in ("P_cue010_dyn", "B1_side_dyn", "C2_clean25_dyn", "C1_clean100_dyn"):
        if n in sr:
            res.setdefault("side_strata", {})[n] = side_strata(D, sr[n], pairs)
    heat_names = [n for n in names if runs[n]["cfg"]["w"]["heat"] > 0]
    if heat_names:
        res["localization"] = loc_eval(D, {n: runs[n] for n in heat_names})
    pres_names = [n for n in names if runs[n]["cfg"]["w"]["pres"] > 0]
    if pres_names:
        res["presence"], _ = presence_eval(D, {n: runs[n] for n in pres_names})
        for v in ("csi_only", "main"):
            res["presence"][f"E1_{v}/mean_8_draws_2seeds"] = e1_presence(D, v)[0]
        f4 = OUT / "presence_v4_v5e_scores.npz"
        if f4.is_file():                                                    # reference only (limitation, design section 3D)
            z = np.load(f4)
            for k in ("v4_max", "v4_mean", "v5e_max", "v5e_mean"):
                for single in (False, True):
                    sc = z[k][:, 0] if single else z[k].mean(1)
                    sc_d = dict(enumerate(sc.tolist()))
                    vpk = {f: {i: sc_d[i] for i in np.flatnonzero(D["fold"] == (f + 1) % 5)} for f in range(5)}
                    res["presence"][f"REF_{k}/{'single_draw16' if single else 'mean_8_draws'}"] = pres_metrics(
                        D, sc_d, vpk, D["fold"], D["cluster"], np.arange(len(D["meta"])))[0]
    # seed 1 replicates (design section 6), evaluated with the seed-1 shuffled control
    s1 = {n: load_run(n, seed=1) for n in ("B1_side_dyn", "B1s_side_shuffled_dyn", "C2_clean25_dyn")}
    s1 = {n: r for n, r in s1.items() if r is not None}
    if s1:
        res["side_seed1"], _ = side_eval(D, s1)
        both = {}
        for n in s1:                                                           # seed-averaged side probability
            a, b = per_mission(runs[n]), per_mission(s1[n])
            both[n] = {i: (a[i] + b[i]) / 2 for i in a}
        pairs = L.pairs_of(D, np.arange(len(D["meta"])))
        cl = np.array([D["cluster"][a] for a, _ in pairs])
        res["side_seed_mean"] = {}
        for n, p in both.items():
            acc = side_table(D, p, pairs)[0]
            row = dict(balanced_accuracy=float(acc.mean()), acc_ci=boot(cl, lambda ix: acc[ix].mean()))
            if "B1s_side_shuffled_dyn" in both and n != "B1s_side_shuffled_dyn":
                d = acc - side_table(D, both["B1s_side_shuffled_dyn"], pairs)[0]
                row["gain_over_shuffled"] = boot(cl, lambda ix: d[ix].mean())
            res["side_seed_mean"][n] = row
    # presence: paired recall/FA differences (same calibrated rule)
    if pres_names:
        _, fired = presence_eval(D, {n: runs[n] for n in pres_names})
        _, fired_e1 = e1_presence(D, "csi_only")
        y = D["occ"]
        cmp = {}
        for tag in ("B3c_pres_csionly_dyn/single_draw16", "B3c_pres_csionly_dyn/mean_8_draws", "B3_pres_dyn/single_draw16", "B3_pres_dyn/mean_8_draws"):
            if tag in fired:
                f = fired[tag].astype(float) - fired_e1.astype(float)
                cmp[tag + " minus E1_csi_only(mean8)"] = dict(recall=boot(D["cluster"][y], lambda ix, d=f[y]: d[ix].mean()),
                                                              false_alarm=boot(D["cluster"][~y], lambda ix, d=f[~y]: d[ix].mean()))
        res["presence_differences"] = cmp
    res["probes"] = probes(D, runs)
    (OUT / "evaluation.json").write_text(json.dumps(res, indent=1))
    for n, r in res["side"].items():
        m = r["mean_8_draws"]
        print(f"SIDE {n:28s} acc {m['balanced_accuracy']:.3f} CI {np.round(m['acc_ci']['ci95'], 3)} same {m['same_decision_fraction']:.2f}"
              + (f" gain {m['gain_over_control']['estimate']:+.3f} {np.round(m['gain_over_control']['ci95'], 3)}" if "gain_over_control" in m else "")
              + f" | single {r['single_draw16']['balanced_accuracy']:.3f}")
    for n, r in res.get("localization", {}).items():
        print(f"LOC {n:20s} median {r['argmax']['median_error_m']:.2f} w2 {r['argmax']['within_2m']:.2f}")
    for n, r in res.get("presence", {}).items():
        print(f"PRES {n:40s} rec {r['calibrated']['recall']:.3f} fa {r['calibrated']['false_alarm_actual']:.3f} auc {r['auc']:.3f} d5 {r['descriptive_matched5']['recall']:.3f}")
    for n, r in res["probes"].items():
        print("PROBE", n, round(r["side_probe_balanced_accuracy"]["estimate"], 3), round(r["presence_probe_auc"], 3))


if __name__ == "__main__":
    main()
