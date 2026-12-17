"""Transfer 08 C: learned hidden-cell distribution displayed as a highest-density region (area vs coverage),
compared with the existing 150-degree assistant sector and T7's 120-degree cap on EXACTLY the same detected cases
(T6 fixed-pose replays: real online scans, original tracker records, final guarded assistant policy).
The tracker centre stays first when eligible (disk of radius rd around the displayed first estimate).
Selection on the 8 validation layouts only.   python simulation/v6next/t8_funnel.py -> transfer_08/funnel.json"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "simulation/v6next"), str(ROOT / "slam"), str(ROOT)]
from t6_score import *  # noqa: F401,F403,E402  (T6 pipeline: data, geometry, earlier, scores, ws, contains, OUT=transfer_06)
import numpy as np  # noqa: E402

T8 = ROOT / "slam_out/v6_next/transfer_08"
TAUS = (.3, .4, .5, .6, .7, .8)
RDS = (0., 1.0)
G = np.stack(np.meshgrid(np.arange(-7.15, 7.2, .1), np.arange(-7.15, 7.2, .1)), -1).reshape(-1, 2)   # 0.1 m area grid


def cases(part):
    w = torch.load(BUNDLE, map_location="cpu", weights_only=True)
    d = data(part)
    prop = earlier(part)[1]                                   # policy T4 (policy.json) proposals from the replay scans
    assert read(OUT / "policy.json")["search"] == "T4"
    base = d["base"]
    alarm = scores(d, w)[w["head"]] >= w["threshold"]
    g = torch.load(OUT / "interference.pt", map_location="cpu", weights_only=True)
    net = ws.load_heads(g["models"]); ok = []
    for m in read(OUT / "rooms.json"):
        if m["part"] == part:
            a = windows(np.load(OUT / "radio" / (m["name"] + ".npy"))).reshape(-1, 400, 52)
            ok.append(ws.score(net, ws.spectrum(a)).reshape(10, 9) < g["threshold"])
    alarm = alarm & np.stack(ok)
    old = base[..., 5] > 0
    visible = old & (base[..., 10] >= .5)
    confirmed = visible & (base[..., 6] > 0)
    recent = np.maximum.accumulate(confirmed & np.pad(confirmed[:, :, :-1], ((0, 0), (0, 0), (1, 0))), axis=2)
    active = (~recent) & (~visible) & (base[..., 5] <= 1) & (old | (alarm & w["assist"]))
    output = np.where(old[..., None, None], ws.alternatives(prop, base[..., 8:10]), prop)
    heat = d["heat"].reshape(*d["y"].shape[:-1], -1)
    return d, heat, output, active, old | active, part


def region_mask(heat, first, tau, rd):
    """0.1 m grid points inside the region: highest-density cells reaching mass tau, union a disk of rd at first."""
    o = np.argsort(-heat); c = np.cumsum(heat[o])
    keep = np.zeros(576, bool); keep[o[:int(np.searchsorted(c, tau)) + 1]] = True
    i = np.clip(np.floor(G / .6 + 12).astype(int), 0, 23)
    m = keep[i[:, 1] * 24 + i[:, 0]]
    if rd > 0:
        m |= np.linalg.norm(G - first, axis=1) <= rd
    return m


def sector_mask(f):
    if f is None:
        return np.zeros(len(G), bool)
    return np.array([contains(f, [0, 0], p) for p in G])


def clear_frac(mask, space, win, robot):
    if not mask.any():
        return np.nan
    a, b = win.to_cell(G[mask] + robot)
    ok = (a >= 0) & (b >= 0) & (a < space.shape[0]) & (b < space.shape[1])
    v = np.zeros(len(a), bool); v[ok] = space[a[ok], b[ok]] > .30
    return float(v.mean())


def evaluate(C, params):
    d, heat, output, active, detected, part = C
    from t6_select import sim_clear
    sim.AREA_DIR = AREAS
    metas = [m for m in read(OUT / "rooms.json") if m["part"] == part]
    rows = {k: dict(cov=[], area=[], clear=[], room=[]) for k in ["sector150", "sector120"] + [f"hpd_{t}_{r}" for t, r in params]}
    joint = {k: [] for k in rows}
    for ri, m in enumerate(metas):
        win = sim.load_window(m["name"], m["window"]); space = sim_clear(win); robot = d["robot"][ri]
        for j in range(6):
            for k in range(9):
                y = d["y"][ri, j, k]; idx = (ri, j, k)
                det = bool(active[idx])
                if not det:
                    for key in rows:
                        joint[key].append(0.)
                    continue
                f = ws.sector(heat[idx], output[idx][0])
                f120 = dict(f, width_deg=min(120., f["width_deg"])) if f else None
                masks = {"sector150": sector_mask(f), "sector120": sector_mask(f120)}
                for t, r in params:
                    masks[f"hpd_{t}_{r}"] = region_mask(heat[idx], output[idx][0], t, r)
                gi = np.argmin(np.linalg.norm(G - y, axis=1))
                for key, mk in masks.items():
                    hit = float(mk[gi] and np.linalg.norm(G[gi] - y) < .08)
                    rows[key]["cov"].append(hit); rows[key]["area"].append(mk.sum() * .01); rows[key]["room"].append(ri)
                    rows[key]["clear"].append(clear_frac(mk, space, win, robot)); joint[key].append(hit)
    out = {}
    for key, r in rows.items():
        cov, area, room = np.array(r["cov"]), np.array(r["area"]), np.array(r["room"])
        per = np.array([cov[room == i].mean() for i in np.unique(room)])
        out[key] = dict(cases=int(len(cov)), coverage=float(cov.mean()), mean_area_m2=float(area.mean()), median_area_m2=float(np.median(area)),
                        clear_frac=float(np.nanmean(r["clear"])), joint_over_all_hidden_checks=float(np.mean(joint[key])), per_room_cov=per.tolist())
    hidden_total = active[:, :6].size
    out["detected_hidden_checks"] = int(active[:, :6].sum()); out["hidden_checks"] = int(hidden_total)
    out["missed_detections"] = int(hidden_total - active[:, :6].sum())
    out["empty_checks_with_display"] = int(active[:, 7:].sum()); out["empty_checks"] = int(active[:, 7:].size)
    return out


def main():
    params = [(t, r) for t in TAUS for r in RDS]
    val = evaluate(cases("val"), params)
    base = val["sector150"]
    ok = [k for k in val if k.startswith("hpd_") and val[k]["coverage"] >= base["coverage"] - .02 and val[k]["mean_area_m2"] <= .85 * base["mean_area_m2"]]
    choice = min(ok, key=lambda k: val[k]["mean_area_m2"]) if ok else None
    res = dict(rule="val: coverage >= sector150 - 2 points AND mean area <= 85% of sector150 on the same detected cases",
               validation=val, choice=choice, passed=choice is not None,
               t7_120_on_full_replay=dict(coverage_change=val["sector120"]["coverage"] - base["coverage"],
                                          area_ratio=val["sector120"]["mean_area_m2"] / base["mean_area_m2"]))
    (T8 / "funnel.json").write_text(json.dumps(res, indent=1))
    for k in ["sector150", "sector120"] + sorted(k for k in val if k.startswith("hpd_")):
        v = val[k]; print(k, v["cases"], round(v["coverage"], 3), round(v["mean_area_m2"], 1), round(v["clear_frac"], 3), round(v["joint_over_all_hidden_checks"], 3))
    print("choice", choice, "detected", val["detected_hidden_checks"], "/", val["hidden_checks"])


if __name__ == "__main__":
    main()
