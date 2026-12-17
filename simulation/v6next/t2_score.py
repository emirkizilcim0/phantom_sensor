"""transfer_02 scoring (CPU, from saved predictions only). Side-balanced metrics weight each transverse side equally
and each trial equally within its side. Paired 95% intervals resample whole test buildings (4,000 draws).
    python simulation/v6next/t2_score.py -> slam_out/v6_next/transfer_02/scores.json"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "slam_out/v6_next/transfer_02"
PRED = OUT / "predictions"
MODES = ("B", "BS", "L", "S")


def wq(v, w, q=0.5):
    o = np.argsort(v); c = np.cumsum(w[o]) / w.sum()
    return float(v[o][np.searchsorted(c, q)])


def sidew(y):
    left = y[:, 1] > 0
    w = np.where(left, 0.5 / max(left.sum(), 1), 0.5 / max((~left).sum(), 1))
    return w


def top1(d, k):
    i = d[f"{k}/hyp_logit"].argmax(1)
    return d[f"{k}/hyp_xy"][np.arange(len(i)), i]


def stats(p, y, w):
    e = np.linalg.norm(p - y, axis=1)
    zone = lambda a: (np.clip(np.floor((a[:, 1] + 7.2) / 2.4), 0, 5) * 6 + np.clip(np.floor((a[:, 0] + 7.2) / 2.4), 0, 5)).astype(int)
    W = lambda m: float((w * m).sum() / w.sum())
    return dict(median=wq(e, w), mean=W(e), p90=wq(e, w, .9), within_0_5=W(e < .5), within_1=W(e < 1), within_2=W(e < 2),
                within_3=W(e < 3), over_5=W(e > 5), along_abs_median=wq(np.abs(p[:, 0] - y[:, 0]), w),
                transverse_abs_median=wq(np.abs(p[:, 1] - y[:, 1]), w), correct_side=W(np.sign(p[:, 1]) == np.sign(y[:, 1])),
                correct_zone=W(zone(p) == zone(y)), unweighted_median=float(np.median(e)))


def multi(d, k, y, w):
    H = d[f"{k}/hyp_xy"]; lg = d[f"{k}/hyp_logit"]
    order = np.argsort(-lg, 1)
    e = np.linalg.norm(H - y[:, None], axis=2)
    eo = np.take_along_axis(e, order, 1)
    pw = np.linalg.norm(H[:, :, None] - H[:, None], axis=3)
    W = lambda m: float((w * m).sum() / w.sum())
    heat = d[f"{k}/heat"].astype(np.float64); heat /= heat.sum(1, keepdims=True)
    g = 48; v = (np.arange(g) + .5 - g / 2) * 0.3; Yc, Xc = np.meshgrid(v, v, indexing="ij"); C = np.stack([Xc.ravel(), Yc.ravel()], 1)
    near = (np.linalg.norm(C[None] - y[:, None], axis=2) < 2).astype(float)
    srt = -np.sort(-heat, 1); cum = np.cumsum(srt, 1); n50 = (cum < 0.5).sum(1) + 1
    thr = srt[np.arange(len(srt)), n50 - 1]
    in50 = (heat >= thr[:, None]) * (np.linalg.norm(C[None] - y[:, None], axis=2) < 0.3)
    return dict(top2_min_ORACLE=wq(eo[:, :2].min(1), w), top3_min_ORACLE=wq(eo.min(1), w),
                top3_within_1_ORACLE=W(eo.min(1) < 1), top3_within_2_ORACLE=W(eo.min(1) < 2),
                diversity_mean_pairwise_m=float(pw[:, [0, 0, 1], [1, 2, 2]].mean()), collapse_rate=W(pw.max((1, 2)) < 0.5),
                ranking_top1_is_closest=W(order[:, 0] == e.argmin(1)), heat_mass_within_2m=W((heat * near).sum(1)),
                heat_mean_error=wq(np.linalg.norm(heat @ C - y, axis=1), w), heat_argmax_error=wq(np.linalg.norm(C[heat.argmax(1)] - y, axis=1), w),
                search50_area_m2=float(np.median(n50) * 0.09), search50_hit=W(in50.any(1)))


def boot_gain(eb, ef, y, groups, n=4000):
    rng = np.random.default_rng(1)
    ug = np.unique(groups); idx = {g: np.flatnonzero(groups == g) for g in ug}
    out = []
    for _ in range(n):
        s = np.concatenate([idx[g] for g in rng.choice(ug, len(ug))])
        w = sidew(y[s]); out.append(wq(eb[s], w) - wq(ef[s], w))
    return [float(np.quantile(out, .025)), float(np.quantile(out, .975))]


def main():
    log = json.loads((OUT / "run_log.json").read_text()) if (OUT / "run_log.json").is_file() else {}
    res = {}
    for f in sorted(PRED.glob("*_csi.npz")):
        route = f.stem[:-4]
        c, n = dict(np.load(f)), dict(np.load(PRED / f"{route}_nocsi.npz"))
        y = c["target"]; w = sidew(y); rows = c["rows"]; rooms = c["rooms"][rows[:, 0].astype(int)]
        pc, pn = top1(c, "csi"), top1(n, "nocsi")
        ec, en = np.linalg.norm(pc - y, axis=1), np.linalg.norm(pn - y, axis=1)
        r = dict(n_trials=int(len(y)), n_buildings=int(len(np.unique(rooms))), left=int((y[:, 1] > 0).sum()),
                 csi=stats(pc, y, w), nocsi=stats(pn, y, w), csi_multi=multi(c, "csi", y, w), nocsi_multi=multi(n, "nocsi", y, w))
        G = r["nocsi"]["median"] - r["csi"]["median"]
        r["gain_median_m"] = G; r["gain_CI"] = boot_gain(en, ec, y, rooms)
        r["gain_within2"] = r["csi"]["within_2"] - r["nocsi"]["within_2"]; r["gain_side"] = r["csi"]["correct_side"] - r["nocsi"]["correct_side"]
        r["gain_top3_within2_ORACLE"] = r["csi_multi"]["top3_within_2_ORACLE"] - r["nocsi_multi"]["top3_within_2_ORACLE"]
        ctl = {}
        for v in ("swap", "off", "clean", "shuffled"):
            pv = top1(c, f"csi_{v}"); ctl[v] = stats(pv, y, w)
        ps = top1(c, "csi_swap"); dn = c["donor"]
        ctl["swap_toward_donor"] = float((np.linalg.norm(ps - dn, axis=1) < np.linalg.norm(pc - dn, axis=1)).mean())
        ctl["swap_median_displacement"] = float(np.median(np.linalg.norm(ps - pc, axis=1)))
        ctl["swap_top1_index_changed"] = float((c["csi_swap/hyp_logit"].argmax(1) != c["csi/hyp_logit"].argmax(1)).mean())
        r["controls"] = ctl
        r["by_motion"] = {m: dict(csi=wq(ec[rows[:, 3] == i], w[rows[:, 3] == i]), nocsi=wq(en[rows[:, 3] == i], w[rows[:, 3] == i]))
                          for i, m in enumerate(MODES)}
        r["by_room"] = {g: dict(csi=float(np.median(ec[rooms == g])), nocsi=float(np.median(en[rooms == g]))) for g in np.unique(rooms)}
        r["by_prefix_csi_median"] = {k.split("_prefix")[1].split("/")[0]: wq(np.linalg.norm(c[k] - y, axis=1), w) for k in c if "_prefix" in k}
        r["by_prefix_nocsi_median"] = {k.split("_prefix")[1].split("/")[0]: wq(np.linalg.norm(n[k] - y, axis=1), w) for k in n if "_prefix" in k}
        pl = log.get(route, {}).get("planted") if isinstance(log.get(route), dict) else None
        if route == "DIV5cf":                                   # D2: CSI-first planted control (csi_first_control.json)
            cf = json.loads((OUT / "csi_first_control.json").read_text()); pl = dict(val_best=cf["stage2"]["val_top1_median"])
        r["planted_val_median"] = pl["val_best"] if pl else None
        r["acceptance"] = dict(gain_ge_0_30=G >= 0.30, ci_lower_gt_0=r["gain_CI"][0] > 0, swaps_ge_60=ctl["swap_toward_donor"] >= 0.60,
                               beats_shuffled=r["csi"]["median"] < ctl["shuffled"]["median"], beats_body_off=r["csi"]["median"] < ctl["off"]["median"],
                               positive_control=(pl is not None and pl["val_best"] < 1.0))
        r["accepted"] = bool(all(r["acceptance"].values()))
        res[route] = r
    if "DIV5" in res and "COL5" in res:
        a, b = res["DIV5"], res["COL5"]
        res["route_DIV5_vs_COL5"] = dict(csi_median_diff_m=b["csi"]["median"] - a["csi"]["median"], nocsi_median_diff_m=b["nocsi"]["median"] - a["nocsi"]["median"],
                                         wifi_gain_diff_m=a["gain_median_m"] - b["gain_median_m"])
    (OUT / "scores.json").write_text(json.dumps(res, indent=1))
    for k, r in res.items():
        if k.startswith("route_"):
            print(k, r); continue
        print(k, "CSI", {x: round(r["csi"][x], 3) for x in ("median", "p90", "within_2", "correct_side", "over_5")},
              "| noCSI", {x: round(r["nocsi"][x], 3) for x in ("median", "p90", "within_2", "correct_side", "over_5")},
              "| G", round(r["gain_median_m"], 3), [round(v, 3) for v in r["gain_CI"]], "| swap", round(r["controls"]["swap_toward_donor"], 3),
              "| top3w2 ORACLE", round(r["csi_multi"]["top3_within_2_ORACLE"], 3), "vs", round(r["nocsi_multi"]["top3_within_2_ORACLE"], 3),
              "| accepted", r["accepted"])


if __name__ == "__main__":
    main()
