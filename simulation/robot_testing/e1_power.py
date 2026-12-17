"""E1 power simulation (v6, 14 Dec 2026), saved for reproducibility; written BEFORE any E1 result.

Data: the frozen Stage-1 complete primary pairs (manifest.json + manifest_proc.json; 252 pairs, 56 clusters with pairs).
Per mission, the model's along-route side prediction is correct with probability p_true; each control (map-only,
shuffled CSI) is correct with probability p_ctrl. Within-geometry correlation rho: with probability rho a mission's
outcome uses its (room, Tx) geometry's latent uniform instead of a fresh one (missions of one geometry tend to be right
or wrong together). Model and control outcomes are drawn independently of each other (the paired difference is NOT
helped by positive model-control correlation; conservative for the CI). Map-only is ~50% by construction (map, route
and Tx are identical within a matched pair); both controls are simulated at p_ctrl = 0.50.

Statistic: balanced accuracy over complete pairs (mean of the two members' correctness). Paired difference model -
strongest control (by point estimate); 95% CI from a cluster bootstrap over the clusters.
P(CI>0): the interval excludes 0.  P(PASS): ALL frozen criteria - accuracy >= 0.60, improvement >= 0.05 over the
strongest control, CI lower > 0, CI half-width <= 0.10.

    python simulation/robot_testing/e1_power.py -> slam_out/v6/e1/power.json
"""
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]


def complete_pairs():
    folds = json.loads((ROOT / "slam_out/v6/e1/folds.json").read_text())
    cl_of = {room: c["cluster"] for c in folds["clusters"] for room in c["rooms"]}
    P = []
    for f in ("manifest.json", "manifest_proc.json"):
        S = json.loads((ROOT / "slam_out/v6/e1" / f).read_text())["scenario_list"]
        acc = {(s["room"], s["tx_key"], s["motion"], s["label"]) for s in S
               if s["kind"] == "matched" and s["mode"] == "moving" and s["motion"] in ("B", "L")}
        P += [(r, t, m, cl_of[r]) for (r, t, m, l) in sorted(acc) if l == 1 and (r, t, m, 0) in acc]
    return P


def simulate(P, p_true, p_ctrl, rho, reps, boots, rng):
    geo = np.array([f"{p[0]}|{p[1]}" for p in P])
    cl = np.array([p[3] for p in P])
    ucl = np.unique(cl)
    idx = {c: np.flatnonzero(cl == c) for c in ucl}
    ugeo = np.unique(geo)
    gi = np.searchsorted(ugeo, geo)
    out = dict(ci_positive=0, pass_all=0, acc=[], halfwidth=[])

    def outcome(p):
        lat = rng.random((len(ugeo), 2))                     # per geometry, per pair member
        mix = rng.random((len(P), 2)) < rho
        u = np.where(mix, lat[gi], rng.random((len(P), 2)))
        return (u < p).mean(1)                               # balanced accuracy of each pair
    for _ in range(reps):
        a = outcome(p_true)
        c1, c2 = outcome(p_ctrl), outcome(p_ctrl)
        ctrl = c1 if c1.mean() >= c2.mean() else c2          # strongest control by point estimate
        d = a - ctrl
        bs = np.array([d[np.concatenate([idx[c] for c in rng.choice(ucl, len(ucl))])].mean() for _ in range(boots)])
        lo, hi = np.percentile(bs, [2.5, 97.5])
        hw = (hi - lo) / 2
        out["acc"].append(a.mean())
        out["halfwidth"].append(hw)
        out["ci_positive"] += lo > 0
        out["pass_all"] += (a.mean() >= 0.60) and (d.mean() >= 0.05) and (lo > 0) and (hw <= 0.10)
    return dict(p_ci_positive=out["ci_positive"] / reps, p_pass_all_criteria=out["pass_all"] / reps,
                median_ci_halfwidth=float(np.median(out["halfwidth"])), median_accuracy=float(np.median(out["acc"])))


def main():
    P = complete_pairs()
    rng = np.random.default_rng(20261214)
    res = []
    for p_true in (0.55, 0.60, 0.65, 0.70, 0.75):
        for rho in (0.0, 0.5, 0.9):
            r = simulate(P, p_true, 0.50, rho, reps=300, boots=500, rng=rng)
            r.update(p_true=p_true, p_ctrl=0.50, rho_within_geometry=rho)
            res.append(r)
            print(r, flush=True)
    out = dict(created="14 Dec 2026, before any E1 result", pairs=len(P), clusters=len({p[3] for p in P}),
               geometries=len({(p[0], p[1]) for p in P}), assumptions=__doc__, results=res)
    (ROOT / "slam_out/v6/e1/power.json").write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
