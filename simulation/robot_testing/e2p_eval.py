"""E2 pilots Phase 2 evaluation (CPU) -> POSITION_GENERALIZATION_RESULTS.json. Frozen rules: PILOT_DESIGN_FROZEN.md.
Rooms are the only independent units (paired room-cluster bootstrap, 12 rooms)."""
import json, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "simulation/robot_testing")]
OUT = ROOT / "slam_out/v6/e2_pilots"
B_ = 10_000
RNG = np.random.default_rng(20261216)


def boot(units, fn):
    uc = np.unique(units)
    ix = {c: np.flatnonzero(units == c) for c in uc}
    est = fn(np.arange(len(units)))
    bs = np.array([fn(np.concatenate([ix[c] for c in RNG.choice(uc, len(uc))])) for _ in range(B_)])
    lo, hi = np.nanpercentile(bs, [2.5, 97.5])
    return dict(estimate=float(est), ci95=[float(lo), float(hi)], halfwidth=float((hi - lo) / 2), units=int(len(uc)))


def load(name, seed=0):
    f = OUT / "runs" / f"{name}_seed{seed}.npz"
    return dict(np.load(f, allow_pickle=False)) if f.is_file() else None


def metrics(D, run, part="test", decode="xy_arg"):
    idx = run[f"{part}_idx"]
    xy = run[f"{part}/{decode}"]
    t = D["target"][idx]
    e = np.linalg.norm(xy - t, axis=1)
    rooms = np.array([D["meta"][i]["room"] for i in idx])
    out = dict(n=int(len(e)), median_error_m=float(np.median(e)), mean_error_m=float(e.mean()), p90_error_m=float(np.percentile(e, 90)),
               within_0p5=float((e <= 0.5).mean()), within_1=float((e <= 1).mean()), within_2=float((e <= 2).mean()),
               along_abs_median=float(np.median(np.abs(xy[:, 0] - t[:, 0]))), perp_abs_median=float(np.median(np.abs(xy[:, 1] - t[:, 1]))))
    if f"{part}/heat" in run:
        H = run[f"{part}/heat"].astype(np.float32)
        cells = D["cell"][idx]
        inside = {}
        for q in (0.5, 0.9):
            s = -np.sort(-H, 1)
            cs = np.cumsum(s, 1)
            thr = s[np.arange(len(H)), np.minimum((cs < q).sum(1), H.shape[1] - 1)]
            inside[q] = float(np.mean(H[np.arange(len(H)), cells] >= thr))
        ent = -(H * np.log(H + 1e-12)).sum(1)
        out.update(calibration_inside_50pct=inside[0.5], calibration_inside_90pct=inside[0.9],
                   entropy_median=float(np.median(ent)), peak_mass_median=float(np.median(H.max(1))))
    spread_pred, spread_true = [], []
    for r in np.unique(rooms):
        m = rooms == r
        if m.sum() > 1:
            spread_pred.append(np.mean(np.linalg.norm(xy[m][:, None] - xy[m][None], axis=2)))
            spread_true.append(np.mean(np.linalg.norm(t[m][:, None] - t[m][None], axis=2)))
    out["collapse_ratio_pred_over_true_spread"] = float(np.mean(spread_pred) / np.mean(spread_true)) if spread_true else None
    return out, e, rooms


def pair_ordering(D, run):
    idx, xy = run["test_idx"], run["test/xy_exp"]
    rooms = np.array([D["meta"][i]["room"] for i in idx])
    folds = np.repeat(np.arange(4), len(idx) // 4)
    ok_x, ok_y = [], []
    for f in range(4):
        for r in np.unique(rooms):
            m = np.flatnonzero((rooms == r) & (folds == f))
            if len(m) == 2:
                a, b = m
                ta, tb = D["target"][idx[a]], D["target"][idx[b]]
                ok_x.append(float(np.sign(xy[a, 0] - xy[b, 0]) == np.sign(ta[0] - tb[0])))
                ok_y.append(float(np.sign(xy[a, 1] - xy[b, 1]) == np.sign(ta[1] - tb[1])))
    return dict(along_ordering=float(np.mean(ok_x)), perp_ordering=float(np.mean(ok_y)), pairs=len(ok_x))


def swap(D, run):
    idx, own, sw, don = run["test_idx"], run["test/xy_exp"], run["swap/xy_exp"], run["swap_donor"]
    tdon = D["target"][don]
    toward = np.linalg.norm(sw - tdon, axis=1) < np.linalg.norm(own - tdon, axis=1)
    rooms = np.array([D["meta"][i]["room"] for i in idx])
    return dict(fraction_moving_toward_donor=boot(rooms, lambda ix: toward[ix].mean()),
                mean_shift_m=float(np.linalg.norm(sw - own, axis=1).mean()),
                mean_true_separation_m=float(np.linalg.norm(D["target"][idx] - tdon, axis=1).mean()))


def main():
    import e2p_lab as LB
    D = LB.load_data()
    names = ["B_heat_imp", "MAPGEO_heat_imp", "SHUF_other_room_heat_imp", "SHUF_within_room_heat_imp", "CSIONLY_heat_imp",
             "B_heat_clean", "B_coord_imp"]
    runs = {n: load(n) for n in names}
    runs = {n: r for n, r in runs.items() if r is not None}
    res = dict(note="Question A: unseen positions in familiar rooms (diagnostic, NOT zero-shot). Impaired = one ESP32 draw.", runs={})
    E, R = {}, None
    for n, r in runs.items():
        row = {}
        for part in ("train", "val", "test"):
            row[part], e, rooms = metrics(D, r, part)
            if part == "test":
                E[n], R = e, rooms
        row["test_expectation_decode"] = metrics(D, r, "test", "xy_exp")[0]
        row["pair_ordering"] = pair_ordering(D, r)
        row["counterfactual_swap"] = swap(D, r)
        res["runs"][n] = row
    # diagnostic baselines on the same test missions
    S = json.loads((OUT / "POSITION_SPLITS.json").read_text())
    pid = np.array([m["pid"] for m in D["meta"]]); room = np.array([m["room"] for m in D["meta"]])
    if "B_heat_imp" in runs:
        idx = runs["B_heat_imp"]["test_idx"]
        prior = np.zeros((len(idx), 2)); k = 0
        for fs in S["folds"]:
            te = np.flatnonzero(np.isin(pid, fs["test"]))
            for i in te:
                tr = np.flatnonzero(np.isin(pid, fs["train"]) & (room == room[i]))
                prior[k] = D["target"][tr].mean(0); k += 1
        assert np.array_equal(np.concatenate([np.flatnonzero(np.isin(pid, fs["test"])) for fs in S["folds"]]), idx)
        E["training_position_prior"] = np.linalg.norm(prior - D["target"][idx], axis=1)
        E["route_centre"] = np.linalg.norm(D["target"][idx], axis=1)
        res["baselines"] = {k: dict(median_error_m=float(np.median(E[k])), within_1=float((E[k] <= 1).mean()),
                                    within_2=float((E[k] <= 2).mean())) for k in ("training_position_prior", "route_centre")}
    # paired room-cluster comparisons on median error (positive = B better)
    comp = {}
    if "B_heat_imp" in E:
        for c in [k for k in E if k != "B_heat_imp"]:
            eb, ec = E["B_heat_imp"], E[c]
            comp[c] = dict(median_error_reduction_m=boot(R, lambda ix: np.median(ec[ix]) - np.median(eb[ix])),
                           within_1m_gain=boot(R, lambda ix: (eb[ix] <= 1).mean() - (ec[ix] <= 1).mean()),
                           within_2m_gain=boot(R, lambda ix: (eb[ix] <= 2).mean() - (ec[ix] <= 2).mean()))
    res["B_vs"] = comp
    # EXPLORATORY (added 15 Dec after the clearance audit; NOT the frozen primary): same comparisons on the 90 test
    # missions whose E box never intersects rendered walls / furniture. Out-of-fold predictions unchanged; flagged missions
    # may still have been in training / validation sets of other folds.
    flagged = set(json.loads((OUT / "clearance_independent.json").read_text())["flagged"])
    if "B_heat_imp" in runs:
        tidx = runs["B_heat_imp"]["test_idx"]
        keep = np.array([D["meta"][i]["pid"] not in flagged for i in tidx])
        sub = dict(note="EXPLORATORY: 90 unflagged test missions (6 E-box/geometry intersections excluded from evaluation only)",
                   n_test=int(keep.sum()), excluded=sorted(flagged))
        sub["median_error_m"] = {k: float(np.median(v[keep])) for k, v in E.items()}
        sub["within_2m"] = {k: float((v[keep] <= 2).mean()) for k, v in E.items()}
        Rk = R[keep]
        sub["B_vs"] = {c: dict(median_error_reduction_m=boot(Rk, lambda ix, ec=E[c][keep], eb=E["B_heat_imp"][keep]: np.median(ec[ix]) - np.median(eb[ix])))
                       for c in E if c != "B_heat_imp"}
        res["exploratory_90_unflagged"] = sub
    # frozen verdict
    v = dict(controls_complete=all(n in runs for n in ("B_heat_imp", "MAPGEO_heat_imp", "SHUF_other_room_heat_imp", "SHUF_within_room_heat_imp")))
    if v["controls_complete"]:
        med = {c: np.median(E[c]) for c in ("MAPGEO_heat_imp", "SHUF_other_room_heat_imp")}
        strongest = min(med, key=med.get)
        red = comp[strongest]["median_error_reduction_m"]
        w = comp["SHUF_within_room_heat_imp"]["median_error_reduction_m"]
        sw = res["runs"]["B_heat_imp"]["counterfactual_swap"]["fraction_moving_toward_donor"]
        curves = [json.loads(l) for l in open(OUT / "runs" / "curves.jsonl") if json.loads(l)["name"] == "B_heat_imp"]
        learned = all(c["curve"][-1]["train_loss"] < c["curve"][0]["train_loss"] for c in curves)
        v.update(strongest_control=strongest, reduction_vs_strongest=red, reduction_vs_within_room=w, swap_toward_donor=sw, B_learns=learned)
        promising = (red["estimate"] >= 0.30 and red["ci95"][0] > 0 and w["estimate"] >= 0.30 and w["ci95"][0] > 0
                     and sw["estimate"] > 0.5 and sw["ci95"][0] > 0.5 and learned)
        no_gain = learned and red["ci95"][1] < 0.30
        v["verdict"] = "PROMISING" if promising else ("NO MEASURABLE GAIN" if no_gain else "INCONCLUSIVE")
    else:
        v["verdict"] = "INCONCLUSIVE (controls incomplete)"
    res["verdict"] = v
    # per-room table (B vs map-only)
    if "B_heat_imp" in E and "MAPGEO_heat_imp" in E:
        res["per_room"] = {r: dict(B_median=float(np.median(E["B_heat_imp"][R == r])), map_median=float(np.median(E["MAPGEO_heat_imp"][R == r])),
                                   prior_median=float(np.median(E["training_position_prior"][R == r])), n=int((R == r).sum()))
                           for r in np.unique(R)}
    # Question B (building-held-out), descriptive
    qb = {}
    for n in ("B_heat_imp_BUILDING", "MAPGEO_heat_imp_BUILDING"):
        r = load(n)
        if r is not None:
            qb[n], e, rr = metrics(D, r, "test")
            qb[n]["_e"] = e.tolist(); qb[n]["_rooms"] = rr.tolist()
    if len(qb) == 2:
        eb, em = np.array(qb["B_heat_imp_BUILDING"].pop("_e")), np.array(qb["MAPGEO_heat_imp_BUILDING"].pop("_e"))
        rr = np.array(qb["B_heat_imp_BUILDING"].pop("_rooms")); qb["MAPGEO_heat_imp_BUILDING"].pop("_rooms")
        qb["B_minus_map_median_error_reduction_m"] = boot(rr, lambda ix: np.median(em[ix]) - np.median(eb[ix]))
    else:
        for q in qb.values():
            q.pop("_e", None); q.pop("_rooms", None)
    res["question_B_building_held_out_exploratory"] = qb
    (OUT / "POSITION_GENERALIZATION_RESULTS.json").write_text(json.dumps(res, indent=1))
    for n, r in res["runs"].items():
        t = r["test"]
        print(f"{n:28s} med {t['median_error_m']:.2f} p90 {t['p90_error_m']:.2f} w1 {t['within_1']:.2f} w2 {t['within_2']:.2f} "
              f"collapse {t['collapse_ratio_pred_over_true_spread']:.2f} train_med {r['train']['median_error_m']:.2f} "
              f"swap {r['counterfactual_swap']['fraction_moving_toward_donor']['estimate']:.2f}")
    print(json.dumps({k: (round(v_['median_error_reduction_m']['estimate'], 2), [round(x, 2) for x in v_['median_error_reduction_m']['ci95']]) for k, v_ in comp.items()}))
    print("VERDICT", res["verdict"]["verdict"])


if __name__ == "__main__":
    main()
