"""E2-0 evaluation (CPU). runs/*.npz -> slam_out/v6/e2_0/E2_0_RESULTS.json. Rules: E2_0_DESIGN_FROZEN.md section 5."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "simulation/robot_testing")]
import e15_lab as L  # noqa: E402
import e20_lab as E  # noqa: E402

B = 10_000
RNG = np.random.default_rng(20261215)


def boot(cl, fn):
    uc = np.unique(cl)
    ix = {c: np.flatnonzero(cl == c) for c in uc}
    est = fn(np.arange(len(cl)))
    bs = np.array([fn(np.concatenate([ix[c] for c in RNG.choice(uc, len(uc))])) for _ in range(B)])
    lo, hi = np.nanpercentile(bs, [2.5, 97.5])
    return dict(estimate=float(est), ci95=[float(lo), float(hi)], halfwidth=float((hi - lo) / 2),
                p_one_sided=float((bs <= 0).mean()), clusters=int(len(uc)), _bs=bs)


def strip(d):
    return {k: (strip(v) if isinstance(v, dict) else v) for k, v in d.items() if k != "_bs"}


def holm(pvals, alpha=0.05, m_family=4):
    """Holm over the DECLARED family of m_family hypotheses (16 Dec correction): omitted tests count as untested
    members of the family, so thresholds are alpha / (m_family - rank)."""
    order = np.argsort(pvals)
    m = max(len(pvals), m_family)
    ok, out = True, {}
    for r, i in enumerate(order):
        thr = alpha / (m - r)
        ok = ok and pvals[i] <= thr
        out[i] = dict(p=float(pvals[i]), holm_threshold=float(thr), significant=bool(ok))
    return [out[i] for i in range(len(pvals))]


def load(name, seed=0):
    f = E.OUT / "runs" / f"{name}_seed{seed}.npz"
    if not f.is_file():
        return None
    z = np.load(f, allow_pickle=False)
    p = z["test_p"]
    return dict(cfg=json.loads(str(z["cfg"])), n_params=int(z["n_params"]), idx=z["test_idx"],
                p_mean=p.mean(1), p_single=p[:, 0], train=[json.loads(s) for s in z["train_metrics"]],
                swap=[json.loads(s) for s in z["swap"]], train_seconds=z["train_seconds"].tolist(), best_val=z["best_val_loss"].tolist(),
                donors=z["donors_test"])


def per_pair(D, run, pairs, single=False):
    p = dict(zip(run["idx"].tolist(), (run["p_single"] if single else run["p_mean"]).tolist()))
    a = np.array([p[x] for x, _ in pairs]); b = np.array([p[y] for _, y in pairs])
    return dict(acc=((a > 0.5).astype(float) + (b <= 0.5).astype(float)) / 2, order=(a > b).astype(float),
                same=((a > 0.5) == (b > 0.5)).astype(float), diff=np.abs(a - b))


def main():
    D = L.load(need_cfr=False)
    pairs = L.pairs_of(D, np.arange(len(D["meta"])))
    cl = np.array([D["cluster"][a] for a, _ in pairs])
    g = E.tx_closer_to_s3(D)
    gp = np.array([g[a] for a, _ in pairs])
    names = sorted({f.name.rsplit("_seed", 1)[0] for f in (E.OUT / "runs").glob("*_seed0.npz")})
    runs = {n: load(n) for n in names}
    res = dict(note="E2-0 exploratory results on E1 development data (frozen design E2_0_DESIGN_FROZEN.md).", runs={})
    for n, r in runs.items():
        t = per_pair(D, r, pairs)
        row = dict(n_params=r["n_params"], balanced_accuracy=float(t["acc"].mean()),
                   acc_ci=strip(boot(cl, lambda ix, a=t["acc"]: a[ix].mean())),
                   pair_ordering=float(t["order"].mean()), same_decision=float(t["same"].mean()),
                   mean_abs_pair_diff=float(t["diff"].mean()),
                   train_balanced_accuracy_per_fold=[m.get("balanced_accuracy") for m in r["train"]],
                   swap=dict(mean_abs_change=float(np.mean([s.get("mean_abs_change", np.nan) for s in r["swap"]])),
                             flip_rate=float(np.mean([s.get("flip_rate", np.nan) for s in r["swap"]])),
                             moves_toward_partner=float(np.mean([s.get("moves_toward_partner", np.nan) for s in r["swap"]]))),
                   train_seconds_total=float(np.sum(r["train_seconds"])), p_mean=float(r["p_mean"].mean()), p_std=float(r["p_mean"].std()))
        if r["cfg"].get("gcue"):
            gb = lambda ix, a=t["acc"]: (a[ix][gp[ix]].mean() + a[ix][~gp[ix]].mean()) / 2
            row["g_balanced_accuracy"] = strip(boot(cl, gb))
            row["g1_accuracy"], row["g0_accuracy"] = float(t["acc"][gp].mean()), float(t["acc"][~gp].mean())
        if r["cfg"]["src"] != "clean":
            row["single_draw16_balanced_accuracy"] = float(per_pair(D, r, pairs, True)["acc"].mean())
        res["runs"][n] = row

    # ---- positive control capability
    cap = {}
    for a in "ABCD":
        n = f"PGC_{a}"
        if n not in runs:
            continue
        t = per_pair(D, runs[n], pairs)["acc"]
        gbal = lambda x: (lambda ix: (x[ix][gp[ix]].mean() + x[ix][~gp[ix]].mean()) / 2)
        row = dict(g_balanced=float(gbal(t)(np.arange(len(t)))))
        for ctrl in ("csi_only", "geometry_only", "shuffled_pose"):
            c = f"PGC_{a}_{ctrl}"
            if c in runs:
                tc = per_pair(D, runs[c], pairs)["acc"]
                row[f"gain_over_{ctrl}"] = strip(boot(cl, lambda ix: gbal(t)(ix) - gbal(tc)(ix)))
        need = ["csi_only"] + (["geometry_only", "shuffled_pose"] if a == "D" else [])
        row["controls_complete"] = all(f"gain_over_{c}" in row for c in need)
        row["capable"] = bool(row["g_balanced"] >= 0.80 and row["controls_complete"] and
                              all(row[f"gain_over_{c}"]["estimate"] >= 0.20 and row[f"gain_over_{c}"]["ci95"][0] > 0 for c in need))
        row["status"] = ("CAPABLE" if row["capable"] else "NOT CAPABLE (below 0.80)" if row["g_balanced"] < 0.80
                         else "PROVISIONAL (controls incomplete)" if not row["controls_complete"] else "NOT CAPABLE (shortcut)")
        cap[a] = row
    res["positive_control"] = cap

    # ---- natural information, Holm over the 4 architectures
    nat = {}
    gains = {}
    for a in "ABCD":
        n, s = f"NAT_{a}", f"NATSHUF_{a}"
        if n in runs and s in runs:
            t, ts = per_pair(D, runs[n], pairs)["acc"], per_pair(D, runs[s], pairs)["acc"]
            gains[a] = boot(cl, lambda ix: t[ix].mean() - ts[ix].mean())
            nat[a] = dict(accuracy=float(t.mean()), shuffled_accuracy=float(ts.mean()), gain=strip(gains[a]))
    if gains:
        keys = list(gains)
        h = holm([gains[k]["p_one_sided"] for k in keys])
        for k, hh in zip(keys, h):
            ok = nat[k]["accuracy"] >= 0.60 and gains[k]["estimate"] >= 0.05 and hh["significant"]
            inconc = gains[k]["halfwidth"] > 0.10
            pc = cap.get(k, {}).get("status", "missing")
            nat[k].update(holm=hh, meets_rule=bool(ok and not inconc),
                          verdict="INCONCLUSIVE (CI too wide)" if inconc else ("SIGNAL" if ok else "NO SIGNAL"),
                          sensing_interpretation=("valid" if pc == "CAPABLE" else f"inconclusive regarding sensing limits (positive control: {pc})"))
    for a in "ABCD":                                       # AM2-E20: no matched control needed below 0.60
        n = f"NAT_{a}"
        if n in runs and a not in nat:
            t = per_pair(D, runs[n], pairs)["acc"]
            pc = cap.get(a, {}).get("status", "missing")
            nat[a] = dict(accuracy=float(t.mean()), accuracy_ci=strip(boot(cl, lambda ix: t[ix].mean())),
                          matched_shuffled="not run (AM2-E20: accuracy < 0.60, control cannot change the verdict)",
                          meets_rule=False,
                          verdict="NO SIGNAL (accuracy < 0.60)" if t.mean() < 0.60 else "PENDING (matched control missing)",
                          sensing_interpretation=("valid" if pc == "CAPABLE" else f"inconclusive regarding sensing limits (positive control: {pc})"))
    res["natural"] = nat

    # ---- architecture contrasts, Holm over 4
    con = {}
    pairs_c = [("B", "A"), ("D", "C"), ("C", "A"), ("D", "B")]
    bs = {}
    for x, y in pairs_c:
        if f"NAT_{x}" in runs and f"NAT_{y}" in runs:
            tx_, ty_ = per_pair(D, runs[f"NAT_{x}"], pairs)["acc"], per_pair(D, runs[f"NAT_{y}"], pairs)["acc"]
            bs[f"{x}-{y}"] = boot(cl, lambda ix: tx_[ix].mean() - ty_[ix].mean())
    if bs:
        keys = list(bs)
        h = holm([bs[k]["p_one_sided"] for k in keys])
        for k, hh in zip(keys, h):
            better = k.split("-")[0]
            claim = bs[k]["estimate"] >= 0.05 and hh["significant"] and nat.get(better, {}).get("meets_rule", False)
            con[k] = dict(difference=strip(bs[k]), holm=hh, positive_claim=bool(claim),
                          verdict="INCONCLUSIVE (CI too wide)" if bs[k]["halfwidth"] > 0.10 else ("POSITIVE" if claim else "NO CLAIM"))
    res["architecture_contrasts"] = con
    # same contrasts on the planted control (g-balanced), descriptive
    pc_con = {}
    for x, y in pairs_c:
        if f"PGC_{x}" in runs and f"PGC_{y}" in runs:
            tx_, ty_ = per_pair(D, runs[f"PGC_{x}"], pairs)["acc"], per_pair(D, runs[f"PGC_{y}"], pairs)["acc"]
            gb = lambda a_, ix: (a_[ix][gp[ix]].mean() + a_[ix][~gp[ix]].mean()) / 2
            pc_con[f"{x}-{y}"] = strip(boot(cl, lambda ix: gb(tx_, ix) - gb(ty_, ix)))
    res["planted_contrasts_descriptive"] = pc_con

    # ---- strata (natural runs and planted D)
    M = D["meta"]
    tert = lambda x: np.digitize(x, np.quantile(x, [1 / 3, 2 / 3]))
    groups = dict(source=np.array([M[a]["source"] for a, _ in pairs]), motion=np.array([M[a]["motion"] for a, _ in pairs]),
                  tx=np.array([M[a]["tx_key"] for a, _ in pairs]), approach=np.array([str(M[a]["approach"]) for a, _ in pairs]),
                  wall=np.array([str(M[a].get("wall_material")) for a, _ in pairs]),
                  spacing_tertile=tert(np.array([D["stops"][a][2][0] - D["stops"][a][0][0] for a, _ in pairs])).astype(str),
                  perp_tertile=tert(np.array([abs(D["target"][a][1]) for a, _ in pairs])).astype(str),
                  txdist_tertile=tert(np.array([np.linalg.norm(D["tx"][a]) for a, _ in pairs])).astype(str))
    res["strata"] = {}
    for n in [k for k in runs if k.startswith("NAT_") and "_" not in k[4:]] + [k for k in ("PGC_D", "PGC_B", "PGC_C", "PGC_A") if k in runs]:
        t = per_pair(D, runs[n], pairs)["acc"]
        res["strata"][n] = {gname: {v: dict(pairs=int((lab == v).sum()), accuracy=float(t[lab == v].mean()),
                                            ci95=strip(boot(cl[lab == v], lambda ix, a=t[lab == v]: a[ix].mean()))["ci95"])
                                    for v in sorted(set(lab))} for gname, lab in groups.items()}
    # ---- seed 1 / impaired (if any)
    extra = {}
    for f in sorted((E.OUT / "runs").glob("*_seed1.npz")):
        n = f.name.rsplit("_seed", 1)[0]
        r = load(n, 1)
        extra[f"{n}@seed1"] = dict(balanced_accuracy=float(per_pair(D, r, pairs)["acc"].mean()))
    res["seed1"] = extra
    res["gpu_seconds_used"] = E.gpu_used()
    (E.OUT / "E2_0_RESULTS.json").write_text(json.dumps(res, indent=1))
    for n, r in res["runs"].items():
        print(f"{n:28s} acc {r['balanced_accuracy']:.3f} {np.round(r['acc_ci']['ci95'], 3)}"
              + (f" gbal {r['g_balanced_accuracy']['estimate']:.3f}" if "g_balanced_accuracy" in r else "")
              + f" same {r['same_decision']:.2f} train {np.round([x for x in r['train_balanced_accuracy_per_fold'] if x is not None], 2)}"
              + f" swapflip {r['swap']['flip_rate']:.2f}")
    print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk in ("g_balanced", "status")} for k, v in cap.items()}, indent=0))
    print(json.dumps({k: (round(v["accuracy"], 3), v.get("gain", {}).get("estimate"), v.get("gain", {}).get("ci95"), v.get("verdict")) for k, v in nat.items()}, indent=0))
    print(json.dumps({k: (round(v["difference"]["estimate"], 3), [round(x, 3) for x in v["difference"]["ci95"]], v["verdict"]) for k, v in con.items()}, indent=0))


if __name__ == "__main__":
    main()
