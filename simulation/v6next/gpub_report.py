"""GPU-B-lite report (CPU): frozen gain statistic, controls, breakdowns, outcome classification.
    python simulation/v6next/gpub_report.py -> slam_out/v6_next/gpub/report.json (+ printed tables)"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "slam_out/v6_next/gpub"
C = Path("D:/kiroshi_cache/v6_next/gpub")
FZ = json.loads((ROOT / "slam_out/v6_next/04_dataset_design/gpub_frozen.json").read_text())
RNG = np.random.default_rng(99)


def pred(kind):
    f = OUT / f"pred_{kind}_reselected.npz"            # addendum R3: re-selected checkpoints only
    return dict(np.load(f)) if f.is_file() else None


def stats(err, xy=None, tgt=None, zone=None, conf=None):
    e = np.asarray(err)
    d = dict(n=int(len(e)), median=float(np.median(e)), mean=float(e.mean()), p90=float(np.quantile(e, .9)),
             within_0_5=float((e < .5).mean()), within_1=float((e < 1).mean()), within_2=float((e < 2).mean()),
             within_3=float((e < 3).mean()), over_5=float((e > 5).mean()))
    if xy is not None:
        d["along_route_abs_median"] = float(np.median(np.abs(xy[:, 0] - tgt[:, 0])))
        d["perpendicular_abs_median"] = float(np.median(np.abs(xy[:, 1] - tgt[:, 1])))
    if zone is not None:
        d["zone_accuracy"] = float((zone == zone_of(tgt)).mean())
    if conf is not None:
        o = np.argsort(-conf)
        d["coverage_median"] = {f"{int(c * 100)}%": float(np.median(e[o[:max(1, int(len(e) * c))]])) for c in (0.25, 0.5, 0.75, 1.0)}
    return d


def zone_of(xy):
    i = np.clip(np.floor((xy[:, 1] + 7.2) / 2.4), 0, 5).astype(int); j = np.clip(np.floor((xy[:, 0] + 7.2) / 2.4), 0, 5).astype(int)
    return i * 6 + j


def boot_gain(eb, ef, groups, n=5000):
    ug = np.unique(groups)
    idx = {g: np.flatnonzero(groups == g) for g in ug}
    b = []
    for _ in range(n):
        pick = np.concatenate([idx[g] for g in RNG.choice(ug, len(ug))])
        b.append(np.median(eb[pick]) - np.median(ef[pick]))
    return [float(np.quantile(b, .025)), float(np.quantile(b, .975))]


def main():
    T = json.loads((OUT / "test_rows.json").read_text())
    rows, donors, rooms, meta = T["rows"], np.array(T["donors"]), T["rooms"], T["meta"]
    groups = np.array([FZ["rooms"][rooms[r["ri"]]]["building"] for r in rows])
    rep = dict(note="PRELIMINARY: single building-separated split, reduced training (addendum R1); H4-PO exploratory")
    P = {k: pred(k) for k in ("planted", "full", "maponly", "noperson", "shuffled", "randlabel", "csionly")}
    tgt = P["full"]["test/target"]
    err = {k: np.linalg.norm(v["test/xy"] - v["test/target"], axis=1) for k, v in P.items() if v is not None}
    # deployable baselines: map-only V6 and the training-mean prior (constant prediction in the route frame)
    tr_pos = np.concatenate([np.load(C / f"room_{r}.npz")["positions"] for r in FZ["split"]["train"][:10]])   # R2: actual training rooms
    prior_xy = tr_pos.mean(0)
    va_pos = np.concatenate([np.load(C / f"room_{r}.npz")["positions"][::2] for r in FZ["split"]["val"]])   # R3 selection positions (q even)
    prior_val = float(np.median(np.linalg.norm(va_pos - prior_xy, axis=1)))
    err["prior"] = np.linalg.norm(tgt - prior_xy, axis=1)
    val = {k: float(v["val_best"]) for k, v in P.items() if v is not None}
    val["prior"] = prior_val
    base = "maponly" if val.get("maponly", 1e9) <= prior_val else "prior"
    rep["validation_median"] = val
    rep["baseline_star"] = base
    G = float(np.median(err[base]) - np.median(err["full"]))
    ci = boot_gain(err[base], err["full"], groups)
    lobo = {g: float(np.median(err[base][groups != g]) - np.median(err["full"][groups != g])) for g in np.unique(groups)}
    rep["gain"] = dict(G=G, CI=ci, leave_one_building_out=lobo)
    rep["models"] = {k: stats(e, P[k]["test/xy"] if k in P and P[k] is not None else None, tgt,
                              P[k]["test/zone"] if k in P and P[k] is not None else None,
                              P[k]["test/conf"] if k in P and P[k] is not None else None) for k, e in err.items()}
    # swaps toward the donor (full model)
    f = P["full"]
    pos_by = {}
    for i, r in enumerate(rows):
        pos_by[(r["ri"], r["q"])] = f["test/target"][i]
    dpos = np.array([pos_by.get((r["ri"], int(d)), f["test/target"][i]) for i, (r, d) in enumerate(zip(rows, donors))])
    own, sw = f["test/xy"], f["swap/xy"]
    moved = np.linalg.norm(sw - own, axis=1)
    toward = np.linalg.norm(sw - dpos, axis=1) < np.linalg.norm(own - dpos, axis=1)
    sep = np.linalg.norm(dpos - tgt, axis=1)
    rep["swap"] = dict(toward_donor=float(toward.mean()), mean_shift_m=float(moved.mean()), median_shift_m=float(np.median(moved)),
                       mean_separation_m=float(sep.mean()), shift_over_separation=float(moved.mean() / sep.mean()))
    rep["noperson"] = dict(noperson_model_median=float(np.median(err["noperson"])) if "noperson" in err else None,
                           full_model_on_noperson_input_median=float(np.median(np.linalg.norm(f["test_noperson_input/xy"] - tgt, axis=1))))
    rep["planted"] = dict(val_median=val.get("planted"), test_median=float(np.median(err["planted"])) if "planted" in err else None)
    rep["familiar_rooms_full"] = stats(np.linalg.norm(f["train_familiar/xy"] - f["train_familiar/target"], axis=1))
    rep["snr_full"] = {s: stats(np.linalg.norm(f[f"test_snr{s}/xy"] - tgt, axis=1)) for s in (15, 25, 35)}
    # breakdowns for full, maponly and prior
    bd = {}
    keys = dict(motion=[r["mk"] for r in rows], yaw=["unseen" if r["unseen_yaw"] else "seen" for r in rows],
                env=["S3DIS" if rooms[r["ri"]].startswith("dev") else "procedural" for r in rows],
                design=[FZ["rooms"][rooms[r["ri"]]]["design"] for r in rows], room=[rooms[r["ri"]] for r in rows])
    for name, lab in keys.items():
        lab = np.array(lab)
        bd[name] = {v: {m: float(np.median(err[m][lab == v])) for m in ("full", "maponly", "prior", "noperson") if m in err} for v in np.unique(lab)}
    rep["breakdown_median_error"] = bd
    # acceptance (frozen)
    acc = dict(gain_ge_0_30=G >= 0.30, ci_excludes_0=ci[0] > 0, swap_toward_ge_0_60=rep["swap"]["toward_donor"] >= 0.60,
               noperson_not_explaining=(rep["noperson"]["noperson_model_median"] is None or
                                        rep["noperson"]["noperson_model_median"] > np.median(err[base]) - 0.10),
               planted_learned=(val.get("planted", 99) < 1.0))
    rep["acceptance"] = {k: bool(v) for k, v in acc.items()}
    rep["accepted"] = bool(all(acc.values()))
    (OUT / "report.json").write_text(json.dumps(rep, indent=1))
    print(json.dumps({k: rep[k] for k in ("baseline_star", "validation_median", "gain", "swap", "noperson", "planted", "acceptance", "accepted")}, indent=1))
    for k, v in rep["models"].items():
        print(f"{k:10s} med {v['median']:.2f} mean {v['mean']:.2f} p90 {v['p90']:.2f} <0.5 {v['within_0_5']:.2f} <1 {v['within_1']:.2f} <2 {v['within_2']:.2f} "
              f"<3 {v['within_3']:.2f} >5 {v['over_5']:.2f}" + (f" zone {v['zone_accuracy']:.2f}" if "zone_accuracy" in v else ""))


if __name__ == "__main__":
    main()
