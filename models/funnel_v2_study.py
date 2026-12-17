"""Funnel v2 study (13 Dec 2026). Rule: slam_out/funnel/v2_rule.txt.

collect   run the installed localization network over the 27 small-room missions (clear + light fog) and keep, for
          every 3rd hidden moment, the unseen cells with their heatmap weight, the link (Tx, robot) and the Wi-Fi
          network's yes/no answer, plus the hidden people's true positions (truth used only for scoring)
          -> D:/kiroshi_cache/funnel_moments.pkl
evaluate  try funnel settings (Wi-Fi weighting on/off, covered share, minimum width, far-edge quantile) on the first
          14 missions, pick the smallest funnel that still holds the person in >= 75% of moments (never-seen and
          all), then report it next to the current funnel on the other 13 missions
          -> slam_out/funnel/v2_study.json

    KIROSHI_MP_CACHE=D:/kiroshi_cache/mp_small python -m models.funnel_v2_study collect
    python -m models.funnel_v2_study evaluate
"""
from __future__ import annotations

import itertools
import json
import pickle
import sys
from pathlib import Path

import numpy as np

from models.funnel import contains, dynamic_funnel, wifi_weight

CELL, TH = 0.25, 0.21
STORE = Path("D:/kiroshi_cache/funnel_moments.pkl")
OUT = Path("slam_out/funnel/v2_study.json")
CURRENT = dict(wifi=False, cover=0.80, min_w=60.0, q_far=0.90)


def collect():
    import torch

    from models.csi_presence_free import ReferenceFreeCSI
    from models.multi_frames import CACHE, MPFrames, wifi_vectors
    from models.multi_person_nets import load_net, peaks, run_mission
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    loc = load_net("localization").to(dev)
    wifi_th = ReferenceFreeCSI(Path("slam_out/csi_presence_free_v4.pt")).threshold
    names = sorted(j["name"] for j in json.loads(Path("slam_out/small_rooms.json").read_text()))
    moments = []
    for n in names:
        for tag in ("clear", "v_fog_light"):
            f = CACHE / f"lidar_{n}_{tag}.npz"
            if not f.is_file():
                continue
            vec_all, first = wifi_vectors(n, f, devices=0.35)
            m = MPFrames(f, vec_all, first, name=f"{n}:{tag}")
            center, off, vis, disp = run_mission(loc, m, dev)
            heat = torch.sigmoid(center).numpy()
            h, w = m.grid.shape
            X, Y = np.meshgrid(m.grid.origin[0] + (np.arange(w) + 0.5) * CELL,
                               m.grid.origin[1] + (np.arange(h) + 0.5) * CELL)
            seen = np.full(m.K, -np.inf)
            for i in range(m.n):
                st = m.status[i]
                seen[st == 1] = m.times[i]
                seen[st == 0] = -np.inf
                if i < 16 or i % 3 or not (st == 2).any():
                    continue
                g, vec = m.frames(i, i + 1)
                g, vec = g[0], vec[0]
                robot = m.robot[i, :2].astype(np.float32)
                blind = (g[0] <= 0.5) & ~((g[2] > 0) | (g[3] > 0))
                if not blind.any():
                    continue
                pk = peaks(center[i], off[i], vis[i], disp[i], m.grid.origin, k=8)
                hp = pk[pk[:, 3] < 0.5] if len(pk) else pk
                peak_dir = (float(np.arctan2(hp[np.argmax(hp[:, 2]), 1] - robot[1], hp[np.argmax(hp[:, 2]), 0] - robot[0]))
                            if len(hp) else None)
                streaming = bool(vec[0] > 0 and np.isfinite(m.link[i]).all())
                moments.append(dict(
                    mission=n, tag=tag, t=float(m.times[i]), robot=robot, peak_dir=peak_dir,
                    cells=np.column_stack([X[blind], Y[blind]]).astype(np.float32),
                    heat=heat[i][blind].astype(np.float16),
                    tx=np.asarray(m.tx[:2], np.float32), rx=(m.link[i].astype(np.float32) if streaming else None),
                    said=bool(streaming and vec[1] >= wifi_th),
                    people=[(m.people[i][k].astype(np.float32), bool(m.times[i] - seen[k] > 30))
                            for k in np.flatnonzero(st == 2)]))
            print(n, tag, len(moments), flush=True)
    STORE.parent.mkdir(parents=True, exist_ok=True)
    with open(STORE, "wb") as fh:
        pickle.dump(moments, fh)
    print("saved", STORE, len(moments), "moments", flush=True)


def score(moments, wifi, cover, min_w, q_far):
    """Containment and area of funnels with these settings: one row per hidden person per moment."""
    rows = []
    for mo in moments:
        weight = (wifi_weight(mo["cells"], mo["tx"], mo["rx"], mo["said"])
                  if wifi and mo["rx"] is not None else None)
        f = dynamic_funnel(mo["cells"], mo["heat"].astype(float), np.ones(len(mo["cells"]), bool), mo["robot"],
                           mo["peak_dir"], weight=weight, cover=cover, min_w=min_w, q_far=q_far)
        for p, never in mo["people"]:
            if f is None:
                rows.append((never, mo["rx"] is not None, False, np.nan, np.nan))
                continue
            area = float(np.deg2rad(f["width_deg"]) / 2 * (f["far"] ** 2 - f["near"] ** 2))
            rows.append((never, mo["rx"] is not None, contains(f, mo["robot"], p), area, f["width_deg"]))
    return rows


def summary(rows):
    def part(sel):
        r = [x for x in rows if sel(x)]
        if not r:
            return None
        a = [x[3] for x in r if np.isfinite(x[3])]
        return dict(n=len(r), inside=round(float(np.mean([x[2] for x in r])), 3),
                    area_median_m2=round(float(np.median(a)), 1) if a else None,
                    width_median_deg=round(float(np.median([x[4] for x in r if np.isfinite(x[4])])), 0) if a else None)
    return {"all hidden": part(lambda x: True), "never seen": part(lambda x: x[0]),
            "never seen, Wi-Fi streaming": part(lambda x: x[0] and x[1])}


def evaluate():
    with open(STORE, "rb") as fh:
        moments = pickle.load(fh)
    names = sorted({m["mission"] for m in moments})
    choose_set = set(names[:14])
    pick = [m for m in moments if m["mission"] in choose_set]
    test = [m for m in moments if m["mission"] not in choose_set]
    print(f"{len(pick)} choosing moments ({len(choose_set)} missions), {len(test)} test moments "
          f"({len(names) - len(choose_set)} missions)", flush=True)
    grid = [dict(wifi=wf, cover=c, min_w=mw, q_far=qf) for wf, c, mw, qf in
            itertools.product((False, True), (0.8, 0.7, 0.6, 0.5), (60.0, 45.0, 30.0), (0.9, 0.8, 0.7))]
    tried = []
    for s in grid:
        sm = summary(score(pick, **s))
        tried.append(dict(settings=s, choosing=sm))
        print(json.dumps(s), "| never", sm["never seen"], "| all", sm["all hidden"]["inside"], flush=True)
    ok = [t for t in tried if t["choosing"]["never seen"]["inside"] >= 0.75 and t["choosing"]["all hidden"]["inside"] >= 0.75]
    best = min(ok, key=lambda t: t["choosing"]["never seen"]["area_median_m2"]) if ok else None
    res = dict(rule="slam_out/funnel/v2_rule.txt", current=dict(settings=CURRENT, test=summary(score(test, **CURRENT))),
               chosen=None if best is None else dict(settings=best["settings"], choosing=best["choosing"],
                                                       test=summary(score(test, **best["settings"]))),
               tried=tried)
    if best is not None:
        cur, new = res["current"]["test"], res["chosen"]["test"]
        shrink = 1 - new["never seen"]["area_median_m2"] / cur["never seen"]["area_median_m2"]
        res["verdict"] = dict(area_smaller_by=round(float(shrink), 3),
                              never_seen_inside=new["never seen"]["inside"], all_inside=new["all hidden"]["inside"],
                              install=bool(shrink >= 0.40 and new["never seen"]["inside"] >= 0.75
                                           and new["all hidden"]["inside"] >= 0.75))
    OUT.write_text(json.dumps(res, indent=1) + "\n")
    print("current (test):", json.dumps(res["current"]["test"]))
    print("chosen  (test):", json.dumps(res["chosen"]))
    print("verdict:", json.dumps(res.get("verdict")))


if __name__ == "__main__":
    {"collect": collect, "evaluate": evaluate}[sys.argv[1]]()
