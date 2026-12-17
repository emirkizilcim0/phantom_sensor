"""Transfer 08 phase 2, Phase 1: reproduce the OLD-worker spatial result and audit nuisance shortcuts.
Writes only to slam_out/v6_next/transfer_08_phase2/audit_phase1.json (historical transfer_08 files untouched).
    python simulation/v6next/t8p2_audit.py"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "slam"), str(ROOT / "simulation"), str(ROOT / "simulation/v6next")]
import t8_spatial as S  # noqa: E402

OUT = ROOT / "slam_out/v6_next/transfer_08_phase2"


def nuisances():
    """Per hidden window (packets 400-800): speed, path length, heading, motion amplitude, Feed order position."""
    rows = []
    for m in S.dev_rooms():
        z = np.load(S.T6 / (m["name"] + ".npz"))
        order = list(np.random.default_rng(m["seed"]).permutation(len(z["labels"])))[::-1]   # Feed pops from the end
        for j in range(6):
            p = z["walk"][j, 400:800]
            v = np.linalg.norm(np.diff(p, axis=0), axis=1) * 100
            h = p[-1] - p[-26]
            rows.append([v.mean(), v.std(), np.linalg.norm(p[-1] - p[0]), np.cos(np.arctan2(h[1], h[0])), np.sin(np.arctan2(h[1], h[0])),
                         p.std(0).sum(), order.index(j)])
    return np.array(rows, float)


def acc_on(D, key, x=None, subset=None, drop_tx=False):
    """Same 4-fold building CV as t8_spatial.evaluate; optional replacement inputs and pair subset filter."""
    rooms = D["room"]; ub = np.unique(rooms)
    fold = {r: i % 4 for i, r in enumerate(np.random.default_rng(3).permutation(ub))}
    f = np.array([fold[r] for r in rooms])
    X = D[key] if x is None else x
    TX = np.zeros_like(D["tx"]) if drop_tx else D["tx"]
    accs = {}
    for k in range(4):
        tr, te = f != k, f == k
        nets = [S.fit(X[tr], D["y"][tr], TX[tr], rooms[tr], s) for s in S.SEEDS]
        Xt, Yt, Tt, Rt = (torch.tensor(a, dtype=torch.float32) for a in (X[te], D["y"][te], TX[te], np.zeros(1)))
        idx = np.flatnonzero(te)
        with torch.no_grad():
            for g in np.unique(rooms[te]):
                i = np.flatnonzero(rooms[te] == g)
                Sm = sum(n((Xt[i] - mu) / sd, Yt[i][None].expand(len(i), -1, -1), Tt[i]) for n, mu, sd in nets).numpy()
                for a in range(len(i)):
                    for b in range(a + 1, len(i)):
                        ga, gb = idx[i[a]], idx[i[b]]
                        if np.linalg.norm(D["y"][ga] - D["y"][gb]) < 1 or (subset is not None and not subset(ga, gb)):
                            continue
                        d = Sm[a, a] + Sm[b, b] - Sm[a, b] - Sm[b, a]
                        accs.setdefault(g, []).append(1. if d > 1e-9 else .5 if abs(d) <= 1e-9 else 0.)
    per = np.array([np.mean(v) for v in accs.values()])
    return dict(mean=float(per.mean()), ci=S.ci(per), pairs=int(sum(len(v) for v in accs.values())), buildings=len(per))


def main():
    torch.set_num_threads(4)
    OUT.mkdir(parents=True, exist_ok=True)
    D = S.build()
    res = {}
    orig = json.loads((ROOT / "slam_out/v6_next/transfer_08/spatial.json").read_text())
    rep = acc_on(D, "x_old")
    res["reproduction"] = dict(original=orig["old"]["natural"]["mean"], reproduced=rep["mean"], ci=rep["ci"],
                               identical=abs(rep["mean"] - orig["old"]["natural"]["mean"]) < 1e-9)
    N = nuisances()
    dist = np.linalg.norm(D["y"], axis=1); dtx = np.linalg.norm(D["y"] - D["tx"], axis=1)
    names = ["speed_mean", "speed_std", "net_displacement", "heading_cos", "heading_sin", "motion_spread", "order_position"]
    res["nuisance_target_correlation"] = {n: dict(dist_robot=float(np.corrcoef(N[:, i], dist)[0, 1]), dist_tx=float(np.corrcoef(N[:, i], dtx)[0, 1]))
                                          for i, n in enumerate(names)}
    res["nuisance_only_matcher"] = acc_on(D, "x_old", x=N)                           # trajectory/speed/orientation/timing/noise order
    res["no_tx_inputs"] = acc_on(D, "x_old", drop_tx=True)                            # transmitter shortcut
    sp = N[:, 0]; hd = np.arctan2(N[:, 4], N[:, 3]); od = N[:, 6]
    res["subset_speed_matched_0_1"] = acc_on(D, "x_old", subset=lambda a, b: abs(sp[a] - sp[b]) < .1)
    res["subset_heading_within_45deg"] = acc_on(D, "x_old", subset=lambda a, b: abs(np.angle(np.exp(1j * (hd[a] - hd[b])))) < np.pi / 4)
    res["subset_equidistant_0_5m"] = acc_on(D, "x_old", subset=lambda a, b: abs(dist[a] - dist[b]) < .5)
    res["subset_radial_gap_ge_1m"] = acc_on(D, "x_old", subset=lambda a, b: abs(dist[a] - dist[b]) >= 1.)
    res["subset_adjacent_order"] = acc_on(D, "x_old", subset=lambda a, b: abs(od[a] - od[b]) == 1)
    res["descriptors_plus_nuisance_removed"] = acc_on(D, "x_old", x=residual(D["x_old"], N))
    res["noise_audit"] = dict(
        old_worker="csi_worker creates np.random.default_rng(0) per call; T6 rendered each building in a fresh call, so the SAME standard-normal "
                   "sequence is reused in every building (scaled by 2% of that building's mean empty amplitude); within a building, trials consume it "
                   "in Feed order (seeded permutation), each trial after an 800x52 calibration draw.",
        t7_synthesis="t8_spatial draws N(0, 2% mean|static|) from default_rng(808000 + building seed): same distribution family, different realizations.",
        conclusion="OLD and T7 share the noise DISTRIBUTION, not the realization. Repeated realizations across OLD buildings map to Feed order, which is a "
                   "seeded permutation independent of the target position; tested by the order-position nuisance and adjacent-order subset.")
    res["planted_audit"] = "t8_spatial.plant() multiplied the RECORDED (already noisy) amplitude, i.e. AFTER receiver noise, contrary to PLAN.md (before noise). " \
                           "OLD recordings contain no clean signal, so a pre-noise plant needs new clean renders (done in phase 2)."
    (OUT / "audit_phase1.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({k: (v if not isinstance(v, dict) or "mean" not in v else (round(v["mean"], 3), [round(c, 3) for c in v["ci"]], v["pairs"])) for k, v in res.items()
                      if k not in ("noise_audit", "planted_audit", "nuisance_target_correlation")}, indent=0))
    print({k: {a: round(b, 2) for a, b in v.items()} for k, v in res["nuisance_target_correlation"].items()})


def residual(X, N):
    """Descriptors with the linear nuisance component removed (fit across all windows; diagnostic only)."""
    A = np.c_[N, np.ones(len(N))]
    beta, *_ = np.linalg.lstsq(A, X, rcond=None)
    return (X - A @ beta).astype("f")


if __name__ == "__main__":
    main()
