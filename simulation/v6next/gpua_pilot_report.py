"""Pilot report (CPU): summaries, room-cluster bootstrap, leave-one-room-out, matched design comparisons, IG and the
secondary continuation rule (frozen in GPU_A_RULES_FROZEN.md / GPU_A_PILOT_FROZEN.md), G5 separated, shared-incoming
check. Writes slam_out/v6_next/gpua/pilot_report.json and prints the key tables.

    python simulation/v6next/gpua_pilot_report.py
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "simulation/robot_testing"), str(ROOT / "simulation/v6next")]
OUT = ROOT / "slam_out/v6_next/gpua"
RNG = np.random.default_rng(2026)


def boot_rooms(vals_by_room, stat, n=4000):
    rooms = list(vals_by_room)
    b = []
    for _ in range(n):
        pick = RNG.integers(0, len(rooms), len(rooms))
        v = np.concatenate([vals_by_room[rooms[i]] for i in pick])
        b.append(stat(v))
    return [float(np.quantile(b, .025)), float(np.quantile(b, .975))]


def main():
    o = json.loads((OUT / "pilot_eval.json").read_text())
    raw = o["raw"]
    tpl = [dict(x, room=r["room"]) for r in raw for x in r["tpl"]]
    pde = [dict(x, room=r["room"]) for r in raw for x in r["pde"]]
    disc = [dict(x, room=r["room"]) for r in raw for x in r["disc"]]
    rep = dict(n_candidates=16, rooms=o["rooms"])

    def sel(rows, **kw):
        return [x for x in rows if all(x[k] == v for k, v in kw.items())]

    def summ(rows):
        e = np.array([x["err"] for x in rows]); m = np.array([x["medoid"] for x in rows]); rnd = np.array([x["random"] for x in rows])
        by = {}
        for x in rows:
            by.setdefault(x["room"], []).append(x)
        gain_room = {k: np.array([x["medoid"] - x["err"] for x in v]) for k, v in by.items()}
        err_room = {k: np.array([x["err"] for x in v]) for k, v in by.items()}
        loro = {k: float(np.median(np.concatenate([err_room[j] for j in err_room if j != k]))) for k in err_room}
        return dict(n=len(e), median=float(np.median(e)), p90=float(np.quantile(e, .9)), within_0_5=float((e < .5).mean()),
                    within_1=float((e < 1).mean()), within_2=float((e < 2).mean()), medoid_median=float(np.median(m)),
                    random_median=float(np.median(rnd)), random_within_1=None,
                    median_gain_vs_medoid=float(np.median(m - e)),
                    median_gain_vs_medoid_CI_rooms=boot_rooms(gain_room, np.median),
                    per_room_median={k: float(np.median(v)) for k, v in err_room.items()}, leave_one_room_out_median=loro)

    designs = sorted({x["design"] for x in tpl})
    motions = ["B", "BS", "L", "S"]
    conds = sorted({x["cond"] for x in tpl})
    rep["tpl"] = {}
    for g in ("+0dB", "+4dB", "+7dB", "no_person"):
        for d in designs:
            for mk in motions:
                for c in conds:
                    rows = sel(tpl, gain=g, design=d, motion=mk, cond=c)
                    if rows:
                        rep["tpl"][f"{g}|{d}|{mk}|{c}"] = summ(rows)
    rep["pde_subspace"] = {f"{d}|{mk}|esp32": summ(sel(pde, gain="+0dB", design=d, motion=mk, cond="esp32"))
                           for d in designs for mk in motions if sel(pde, gain="+0dB", design=d, motion=mk, cond="esp32")}
    # discrimination by separation with room bootstrap of the >= 1 m bin
    rep["disc"] = {}
    for g in ("+0dB", "+4dB", "+7dB", "no_person"):
        for d in designs:
            for mk in motions:
                for c in conds:
                    rows = sel(disc, gain=g, design=d, motion=mk, cond=c, shuffled=False)
                    if not rows:
                        continue
                    out = {}
                    for lo, hi in ((0.4, 1.0), (1.0, 2.0), (2.0, 99.0)):
                        a = [x["acc"] for x in rows if lo <= x["sep"] < hi]
                        out[f"{lo}-{hi}m"] = float(np.mean(a)) if a else None
                    far = {}
                    for x in rows:
                        if x["sep"] >= 1.0:
                            far.setdefault(x["room"], []).append(x["acc"])
                    far = {k: np.array(v) for k, v in far.items()}
                    out["ge1m_mean"] = float(np.mean(np.concatenate(list(far.values())))) if far else None
                    out["ge1m_CI_rooms"] = boot_rooms(far, np.mean) if far else None
                    rep["disc"][f"{g}|{d}|{mk}|{c}"] = out
    rep["disc_shuffled_esp32"] = float(np.mean([x["acc"] for x in disc if x["shuffled"] and x["cond"] == "esp32" and x["gain"] == "+0dB"]))
    # matched paired comparisons (same room, position, motion, realization), TPL, ESP32 15-30 dB, +0 dB
    comps = [("A", "B", "route geometry, equal 30 s"), ("A", "E2", "near-wall 3 stops vs straight, equal 30 s"),
             ("E1", "C", "5 stops incl. near-wall vs 3 straight stops, equal 50 s"),
             ("A", "E1", "longer listening 30 -> 50 s"), ("A", "D", "longer listening 30 -> 90 s")]
    rep["matched"] = {}
    for c in ("esp32", "clean_amplitude", "esp32_snr35"):
        for a, b, label in comps:
            for mk in motions:
                ra = {(x["room"], x["p"], x["r"]): x["err"] for x in sel(tpl, gain="+0dB", design=a, motion=mk, cond=c)}
                rb = {(x["room"], x["p"], x["r"]): x["err"] for x in sel(tpl, gain="+0dB", design=b, motion=mk, cond=c)}
                keys = sorted(set(ra) & set(rb))
                if not keys:
                    continue
                diff = {}
                for k in keys:
                    diff.setdefault(k[0], []).append(ra[k] - rb[k])
                diff = {k: np.array(v) for k, v in diff.items()}
                allv = np.concatenate(list(diff.values()))
                rep["matched"][f"{c}|{mk}|{a}_vs_{b}"] = dict(label=label, rooms=sorted(diff), n=int(len(allv)),
                                                              mean_err_reduction_m=float(allv.mean()),
                                                              CI_rooms=boot_rooms(diff, np.mean),
                                                              within1_a=float(np.mean([ra[k] < 1 for k in keys])),
                                                              within1_b=float(np.mean([rb[k] < 1 for k in keys])))
    # IG and secondary rule (ESP32 15-30 dB, +0 dB, per design x motion; S is a control)
    rep["IG"] = {}
    for d in designs:
        for mk in ("B", "BS", "L"):
            t = rep["tpl"].get(f"+0dB|{d}|{mk}|esp32")
            ds = rep["disc"].get(f"+0dB|{d}|{mk}|esp32")
            if not t or not ds:
                continue
            ig = t["median"] <= 1.0 and t["within_1"] >= 0.5
            sec = (ds["ge1m_CI_rooms"][0] > 0.55) and (t["median_gain_vs_medoid_CI_rooms"][0] > 0)
            rep["IG"][f"{d}|{mk}"] = dict(IG_pass=bool(ig), secondary_pass=bool(sec), tpl_median=t["median"], tpl_within1=t["within_1"],
                                         disc_ge1m=ds["ge1m_mean"], disc_ge1m_CI=ds["ge1m_CI_rooms"], gain_CI=t["median_gain_vs_medoid_CI_rooms"])
    rep["levels"] = {k: v for k, v in o["levels"].items()}
    (OUT / "pilot_report.json").write_text(json.dumps(rep, indent=1))
    print("IG / secondary (ESP32 15-30 dB, TPL, 16 candidates):")
    for k, v in rep["IG"].items():
        print(f"  {k:6s} IG={v['IG_pass']!s:5s} SEC={v['secondary_pass']!s:5s} med={v['tpl_median']:.2f} <1m={v['tpl_within1']:.2f} "
              f"disc>=1m={v['disc_ge1m']:.3f} CI={[round(x, 3) for x in v['disc_ge1m_CI']]} gainCI={[round(x, 2) for x in v['gain_CI']]}")
    print("matched (ESP32):")
    for k, v in rep["matched"].items():
        if k.startswith("esp32|"):
            print(f"  {k:22s} reduction={v['mean_err_reduction_m']:+.2f} m CI={[round(x, 2) for x in v['CI_rooms']]} <1m {v['within1_a']:.2f}->{v['within1_b']:.2f} rooms={v['rooms']}")


if __name__ == "__main__":
    main()
