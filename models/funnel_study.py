"""Direction funnel to a never-seen hidden person (12 Dec 2026). Rule: slam_out/funnel/pass_rule.txt.

For every hidden moment of the small-room missions (D:/kiroshi_cache/mp_small), a 90 deg funnel from the robot
is chosen out of 24 directions (15 deg apart) in four ways, then scored against the hidden person's true
direction (truth used only for scoring):

  evidence  most cells in: blind spots & free space & Wi-Fi distance band (when the Wi-Fi network says someone)
            & reachable from the localization network's last visible report (as models/evidence_area_study.py)
  AI        most localization-network heatmap weight over cells the LiDAR cannot see now (the network reads the
            Wi-Fi network's outputs: P(person), distance from the link and its 8-value summary of all subcarriers)
  rule 1    most blind cells (no AI)
  rule 2    the direction of the nearest blind cell (no AI)

    KIROSHI_MP_CACHE=D:/kiroshi_cache/mp_small python -m models.funnel_study
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from models.multi_person_nets import load_net, peaks, run_mission

CELL, BAND, WALK, TH, HALF = 0.25, 1.5, 1.2, 0.21, np.deg2rad(45)
DIRS = np.deg2rad(np.arange(0, 360, 15))


def best_dir(bearing, weight):
    """Direction (of DIRS) whose +-45 deg funnel holds the most weight."""
    bearing, weight = np.ravel(bearing), np.ravel(weight)
    if weight.sum() <= 0:
        return None
    d = np.abs(np.angle(np.exp(1j * (bearing[None] - DIRS[:, None]))))
    return DIRS[int(np.argmax(((d <= HALF) * weight[None]).sum(1)))]


def main():
    from models.csi_presence_free import ReferenceFreeCSI
    from models.multi_frames import CACHE, MPFrames, wifi_vectors
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    loc = load_net("localization").to(dev)
    wifi_th = ReferenceFreeCSI(Path("slam_out/csi_presence_free_v4.pt")).threshold
    names = [j["name"] for j in json.loads(Path("slam_out/small_rooms.json").read_text())]
    rows = []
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
            X, Y = np.meshgrid(m.grid.origin[0] + (np.arange(w) + 0.5) * CELL, m.grid.origin[1] + (np.arange(h) + 0.5) * CELL)
            tx = np.asarray(m.tx[:2], float)
            last_xy, last_t = None, -np.inf
            seen = np.full(m.K, -np.inf)
            for i in range(m.n):
                st = m.status[i]
                seen[st == 1] = m.times[i]
                seen[st == 0] = -np.inf
                pk = peaks(center[i], off[i], vis[i], disp[i], m.grid.origin, k=8)
                v = pk[(pk[:, 2] >= TH) & (pk[:, 3] >= 0.5)] if len(pk) else pk
                if len(v):
                    last_xy, last_t = v[np.argmax(v[:, 2]), :2], m.times[i]
                if i < 16 or i % 3 or not (st == 2).any():
                    continue
                g, vec = m.frames(i, i + 1)
                g, vec = g[0], vec[0]
                robot = m.robot[i, :2]
                blind = (g[0] <= 0.5) & ~((g[2] > 0) | (g[3] > 0))
                bearing = np.arctan2(Y - robot[1], X - robot[0])
                dist = np.hypot(X - robot[0], Y - robot[1])
                ev = blind.copy()
                wifi_on = bool(vec[0] > 0 and vec[1] >= wifi_th and np.isfinite(m.link[i, 0]))
                if wifi_on:
                    rx = m.link[i]
                    det = np.hypot(X - tx[0], Y - tx[1]) + np.hypot(X - rx[0], Y - rx[1]) - np.linalg.norm(rx - tx)
                    d_hat = float(vec[2]) * 2.5
                    ev &= (np.abs(det - d_hat) <= BAND) if d_hat < 3.7 else (det >= 3.0 - BAND / 2)
                if last_xy is not None and m.times[i] - last_t <= 30:
                    ev &= np.hypot(X - last_xy[0], Y - last_xy[1]) <= WALK * (m.times[i] - last_t) + 0.5
                hp = pk[pk[:, 3] < 0.5] if len(pk) else pk            # strongest hidden peak (the reported person)
                peak_dir = (float(np.arctan2(hp[np.argmax(hp[:, 2]), 1] - robot[1], hp[np.argmax(hp[:, 2]), 0] - robot[0]))
                            if len(hp) else None)
                funnels = dict(ai_peak=peak_dir, evidence=best_dir(bearing, ev.astype(float)),
                               ai=best_dir(bearing, heat[i] * blind),
                               rule_most_blind=best_dir(bearing, blind.astype(float)),
                               rule_nearest_blind=(bearing[blind][np.argmin(dist[blind])] if blind.any() else None))
                from models.funnel import contains, dynamic_funnel
                cells = np.column_stack([X.ravel(), Y.ravel()])
                dyn = dynamic_funnel(cells, heat[i].ravel(), blind.ravel(), robot, peak_dir)
                for k in np.flatnonzero(st == 2):
                    p = m.people[i][k]
                    tb = np.arctan2(p[1] - robot[1], p[0] - robot[0])
                    hit = {name: (None if d is None else bool(abs(np.angle(np.exp(1j * (tb - d)))) <= HALF))
                           for name, d in funnels.items()}
                    hit["dynamic"] = None if dyn is None else contains(dyn, robot, p)
                    hit["dynamic_dir_only"] = None if dyn is None else bool(
                        abs(np.angle(np.exp(1j * (tb - dyn["direction"])))) <= np.deg2rad(dyn["width_deg"] / 2))
                    rows.append(dict(hit=hit, never=bool(m.times[i] - seen[k] > 30), wifi=wifi_on,
                                     width=None if dyn is None else dyn["width_deg"],
                                     band=None if dyn is None else dyn["far"] - dyn["near"],
                                     area=None if dyn is None else float(np.deg2rad(dyn["width_deg"]) / 2 * (dyn["far"] ** 2 - dyn["near"] ** 2)),
                                     dist=float(np.linalg.norm(p - robot))))
    Path("slam_out/funnel/funnel_study.json").write_text(json.dumps(rows) + "\n")

    def show(label, sel):
        r = [x for x in rows if sel(x)]
        if not r:
            return
        parts = []
        for name in ("dynamic", "dynamic_dir_only", "ai_peak", "rule_most_blind"):
            vals = [x["hit"][name] for x in r if x["hit"].get(name) is not None]
            parts.append(f"{name} {np.mean(vals):4.0%}" if vals else f"{name} -")
        wd = [x["width"] for x in r if x.get("width") is not None]
        bd = [x["band"] for x in r if x.get("band") is not None]
        ar = [x["area"] for x in r if x.get("area") is not None]
        if wd:
            parts.append(f"| width median {np.median(wd):.0f} deg, depth {np.median(bd):.1f} m, area {np.median(ar):.1f} m2")
        print(f"{label:38s} n={len(r):5d}  " + "  ".join(parts), flush=True)
        # honesty: is a narrow funnel right more often than a wide one?
        for lo, hi in ((30, 60), (60, 100), (100, 151)):
            sel_r = [x for x in r if x.get("width") is not None and lo <= x["width"] < hi]
            if sel_r:
                print(f"      width {lo:3d}-{hi - 1:3d} deg: {len(sel_r):5d} moments, inside {np.mean([x['hit']['dynamic'] for x in sel_r]):4.0%}", flush=True)
    print("share of moments whose person lies inside the chosen 90 deg funnel (chance 25%)")
    show("all hidden moments", lambda x: True)
    show("never seen (> 30 s)", lambda x: x["never"])
    show("never seen, Wi-Fi says someone", lambda x: x["never"] and x["wifi"])
    show("never seen, within 4 m of the robot", lambda x: x["never"] and x["dist"] <= 4)


if __name__ == "__main__":
    main()
