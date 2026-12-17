"""V6-next Phase A, diagnostic D1 (CPU, existing renders only): is there distance information in the rendered
person response of body E, and at which stage of the observation chain is it lost?

Diagnostic only. Physics, empty-room renders and geometry are used here to evaluate the SIMULATOR and the observation
chain. None of this is (or may become) a model input.

Data: the 540 occupied + 144 empty E1 Stage-1 missions (body E = wood box, centre-line walls, depth 10, 1 M rays,
0.1 s segments, ray seed 1), clean complex CFR [3 stops, 1000 packets @100 Hz, 52 subcarriers].

Per stop we measure the person's dynamic response at increasing distance from the physics:
  Pc    oracle complex dynamic power   mean_t,k |h - mean_t h|^2      (needs coherent phase: NOT available on ESP32)
  Pa    oracle linear-amplitude dynamic power  mean_k var_t |h_k|       (needs absolute gain: NOT available, AGC)
  Pagc  AGC-normalized amplitude dynamic  mean_k var_t (|h_k| / median_k |h|)   (available in principle)
  Plog  log-amplitude dynamic  mean_k var_t log|h_k|                 (what AM1 keeps, before its noise scaling)
  Pst   oracle static person effect  mean_k |mean_t h_occ - h_empty|^2   (needs the empty render: diagnostic only)
and test (a) single-mission nearest-end-stop agreement, (b) the paired double difference (pair members share room,
Tx and stops, so static-channel fading cancels), (c) rank correlation with the bistatic path-loss proxy.

    python simulation/v6next/rc_signal_physics.py      -> slam_out/v6_next/01_root_cause/D1_signal_physics.json
"""
import glob
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "slam_out/v6_next/01_root_cause"
CFR = Path("D:/kiroshi_cache/v6_e1/stage1_E_v6-centreline-2_r1000000_s1_seg10")
FEAT = Path("D:/kiroshi_cache/v6_e1/stage1_features")
TXH, RXH, PH = 1.0, 0.3, 1.0          # only used for the 3-D distance proxy; heights from sionna_robot_experiment


def spearman(a, b):
    ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1])


def boot_rate(x, groups, rng, n=2000):
    """Cluster bootstrap CI of a mean over groups."""
    ug = np.unique(groups)
    idx = [np.flatnonzero(groups == g) for g in ug]
    m = []
    for _ in range(n):
        s = rng.integers(0, len(ug), len(ug))
        m.append(np.mean(np.concatenate([x[idx[i]] for i in s])))
    return [float(np.quantile(m, 0.025)), float(np.quantile(m, 0.975))]


def measures(h):
    h = h.astype(np.complex128)
    a = np.abs(h)
    hm = h.mean(0)
    agc = a / np.median(a, 1, keepdims=True)
    return dict(Pc=np.mean(np.abs(h - hm) ** 2), Pa=np.mean(a.var(0)), Pagc=np.mean(agc.var(0)),
                Plog=np.mean(np.log(a + 1e-30).var(0)), Ps=np.mean(np.abs(hm) ** 2)), hm


def main():
    files = sorted(glob.glob(str(CFR / "*.npz")))
    occ, emp = [], {}
    for fn in files:
        z = np.load(fn)
        sc = json.loads(str(z["meta"]))["scenario"]
        key = Path(fn).stem
        ft = np.load(FEAT / f"{key}.npz")
        rec = dict(key=key, room=sc["room"], group=sc["group"], tx_key=sc["tx_key"], motion=sc["motion"], kind=sc["kind"],
                   stops=ft["stops"].astype(float), tx=ft["tx"].astype(float), target=ft["target"].astype(float),
                   side=float(ft["side"]))
        if sc["kind"] == "empty":
            emp[(sc["room"], sc["tx_key"])] = z["cfr"].mean(1)             # static (empty room is perfectly static)
            continue
        ms, hms = zip(*[measures(z["cfr"][s]) for s in range(3)])
        rec["m"] = {k: np.array([m[k] for m in ms]) for k in ms[0]}
        rec["hm"] = np.stack(hms)
        occ.append(rec)
    for r in occ:
        e = emp.get((r["room"], r["tx_key"]))
        r["m"]["Pst"] = np.mean(np.abs(r["hm"] - e) ** 2, 1) if e is not None else np.full(3, np.nan)
        d_rx = np.linalg.norm(r["stops"] - r["target"], axis=1)
        d_tx = np.linalg.norm(r["tx"] - r["target"])
        r["d_rx"], r["d_tx"] = d_rx, d_tx
        r["pl"] = -2 * np.log(np.sqrt(d_rx ** 2 + (PH - RXH) ** 2)) - 2 * np.log(np.sqrt(d_tx ** 2 + (PH - TXH) ** 2))
    keys = ["Pc", "Pa", "Pagc", "Plog", "Pst"]
    rng = np.random.default_rng(0)
    groups = np.array([r["group"] for r in occ])
    res = dict(n_occupied=len(occ), n_empty_static=len(emp), measures=keys)

    # level of the person response relative to the channel
    lvl = {}
    for k in ("Pc", "Pst"):
        v = np.concatenate([10 * np.log10(r["m"][k] / r["m"]["Ps"]) for r in occ])
        v = v[np.isfinite(v)]
        lvl[k + "_rel_static_dB"] = dict(median=float(np.median(v)), p10=float(np.quantile(v, .1)), p90=float(np.quantile(v, .9)))
    res["level"] = lvl

    # (a) nearest end stop agreement (single mission; no reference)
    A = {}
    for k in keys:
        ok = np.array([float(np.sign(np.log(r["m"][k][0]) - np.log(r["m"][k][2])) == np.sign(r["d_rx"][2] - r["d_rx"][0]))
                       for r in occ])
        A[k] = dict(agreement=float(ok.mean()), ci95=boot_rate(ok, groups, rng))
    res["a_nearest_end_stop_agreement"] = A

    # (b) paired double difference (pair = same room, Tx, motion; mirrored along-route side)
    pairs = {}
    for i, r in enumerate(occ):
        pairs.setdefault((r["room"], r["tx_key"], r["motion"]), []).append(i)
    P = [v for v in pairs.values() if len(v) == 2 and occ[v[0]]["side"] != occ[v[1]]["side"]]
    B = {}
    pg = np.array([occ[a]["group"] for a, _ in P])
    for k in keys:
        ok = []
        for a, b in P:
            ra, rb = occ[a], occ[b]
            obs = (np.log(ra["m"][k][0]) - np.log(ra["m"][k][2])) - (np.log(rb["m"][k][0]) - np.log(rb["m"][k][2]))
            geo = (ra["pl"][0] - ra["pl"][2]) - (rb["pl"][0] - rb["pl"][2])
            ok.append(float(np.sign(obs) == np.sign(geo)))
        ok = np.array(ok)
        B[k] = dict(agreement=float(np.nanmean(ok)), ci95=boot_rate(ok, pg, rng))
    res["b_paired_double_difference"] = dict(n_pairs=len(P), **B)

    # (c) rank correlation with the bistatic path-loss proxy (all mission-stops; and within-mission centred)
    C = {}
    pl = np.concatenate([r["pl"] for r in occ])
    plc = np.concatenate([r["pl"] - r["pl"].mean() for r in occ])
    for k in keys:
        v = np.concatenate([np.log(r["m"][k]) for r in occ])
        vc = np.concatenate([np.log(r["m"][k]) - np.log(r["m"][k]).mean() for r in occ])
        f = np.isfinite(v)
        C[k] = dict(spearman_all=spearman(v[f], pl[f]), spearman_within_mission=spearman(vc[f], plc[f]))
    res["c_rank_correlation_with_pathloss_proxy"] = C

    # within-mission spread of each measure across the 3 stops vs the geometric spread
    res["spread_dB_across_stops_median"] = {k: float(np.nanmedian([10 * np.ptp(np.log10(r["m"][k])) for r in occ])) for k in keys}
    res["geometric_pathloss_spread_dB_across_stops_median"] = float(np.median([10 / np.log(10) * np.ptp(r["pl"]) for r in occ]))
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "D1_signal_physics.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
