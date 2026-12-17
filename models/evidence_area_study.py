"""How small and how right can an evidence-based "hidden person is here" area be? (11 Dec 2026)

Best case for any model that uses this information: for every moment with a hidden person (validation missions,
clear air + light fog), the area is where all available evidence overlaps. Every piece comes from the AI models or
the robot's own live sensors, never from the truth:

  * blind spots     cells the LiDAR cannot see right now (not free and not hit in the current scan)
  * free space      not mapped as occupied by the robot's own map (unknown space counts as possible)
  * Wi-Fi band      only when the Wi-Fi network says "someone" (P >= its threshold): cells whose detour from the
                    current Tx -> robot link is within BAND m of the Wi-Fi network's own distance estimate
  * reachable       from the localization network's own last confident VISIBLE report (peak >= 0.21,
                    P(visible) >= 0.5): within walking speed x seconds since + 0.5 m (straight-line distance)

The truth is used only to score: is the hidden person inside the area (within 0.5 m)? How big is the area?
Reference: a same-size area of blind spots nearest to the robot (a simple rule, no AI).

    python -m models.evidence_area_study
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from models.multi_person_nets import load_net, load_set, peaks, run_mission

CELL, BAND, WALK, TH = 0.25, 1.5, 1.2, 0.21


def main():
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    loc = load_net("localization").to(dev)
    from models.csi_presence_free import ReferenceFreeCSI
    wifi_th = ReferenceFreeCSI(Path("slam_out/csi_presence_free_v4.pt")).threshold
    import sys
    if "--small" in sys.argv:                            # the small-room missions (slam_out/small_rooms.json)
        from models.multi_frames import CACHE, MPFrames, wifi_vectors
        names = [j["name"] for j in json.loads(Path("slam_out/small_rooms.json").read_text())]
        ms = []
        for n in names:
            for tag in ("clear", "v_fog_light"):
                f = CACHE / f"lidar_{n}_{tag}.npz"
                if f.is_file():
                    vec, first = wifi_vectors(n, f, devices=0.35)
                    ms.append(MPFrames(f, vec, first, name=f"{n}:{tag}"))
        print(f"small-room builds: {len(ms)}", flush=True)
    else:
        ms = load_set("validation", conditions={"clear", "v_fog_light"}, devices=0.35, extra_tags=("v_fog_light",))
    rows = []
    for m in ms:
        center, off, vis, disp = run_mission(loc, m, dev)
        h, w = m.grid.shape
        cx = m.grid.origin[0] + (np.arange(w) + 0.5) * CELL
        cy = m.grid.origin[1] + (np.arange(h) + 0.5) * CELL
        X, Y = np.meshgrid(cx, cy)
        tx = np.asarray(m.tx[:2], float)
        last_xy, last_t = None, -np.inf                        # the AI's own last visible report
        seen_truth = np.full(m.K, -np.inf)
        for i in range(m.n):
            st = m.status[i]
            seen_truth[st == 1] = m.times[i]
            seen_truth[st == 0] = -np.inf
            pk = peaks(center[i], off[i], vis[i], disp[i], m.grid.origin, k=8)
            v = pk[(pk[:, 2] >= TH) & (pk[:, 3] >= 0.5)] if len(pk) else pk
            if len(v):
                last_xy, last_t = v[np.argmax(v[:, 2]), :2], m.times[i]
            if i < 16 or i % 3 or not (st == 2).any():
                continue
            g, vec = m.frames(i, i + 1)
            g, vec = g[0], vec[0]
            occupied = g[0] > 0.5
            seen_now = (g[2] > 0) | (g[3] > 0)
            blind = ~occupied & ~seen_now
            area = blind.copy()
            used = []
            if vec[0] > 0 and vec[1] >= wifi_th and np.isfinite(m.link[i, 0]):
                rx = m.link[i]
                det = np.hypot(X - tx[0], Y - tx[1]) + np.hypot(X - rx[0], Y - rx[1]) - np.linalg.norm(rx - tx)
                d_hat = float(vec[2]) * 2.5                     # the Wi-Fi network's distance output (capped 3.75 m)
                band = (np.abs(det - d_hat) <= BAND) if d_hat < 3.7 else (det >= 3.0 - BAND / 2)
                area &= band
                used.append("wifi")
            dt = m.times[i] - last_t
            if last_xy is not None and dt <= 30:
                area &= np.hypot(X - last_xy[0], Y - last_xy[1]) <= WALK * dt + 0.5
                used.append("last_seen")
            n_area = int(area.sum())
            robot = m.robot[i, :2]
            # reference: the same number of blind cells, nearest to the robot (no AI)
            bd = np.hypot(X - robot[0], Y - robot[1])[blind]
            ref_cut = np.sort(bd)[min(max(n_area - 1, 0), len(bd) - 1)] if len(bd) else 0.0
            for k in np.flatnonzero(st == 2):
                p = m.people[i][k]
                near = np.hypot(X - p[0], Y - p[1]) <= 0.5
                inside = bool((area & near).any())
                ref_in = bool((blind & near & (np.hypot(X - robot[0], Y - robot[1]) <= ref_cut)).any()) if n_area else False
                small = max(np.linalg.norm(p - robot), np.linalg.norm(p - tx)) <= 4
                rows.append(dict(inside=inside, ref_inside=ref_in, area_m2=n_area * CELL ** 2,
                                 blind_m2=int(blind.sum()) * CELL ** 2, used="+".join(used) or "blind only",
                                 never=bool(m.times[i] - seen_truth[k] > 30), small=bool(small)))
    out = Path("slam_out/evidence_area_study_small.json" if "--small" in sys.argv else "slam_out/evidence_area_study.json")
    out.write_text(json.dumps(rows) + "\n")
    def show(label, sel):
        r = [x for x in rows if sel(x)]
        if not r:
            return
        a = np.array([x["area_m2"] for x in r]); b = np.array([x["blind_m2"] for x in r])
        print(f"{label:46s} n={len(r):5d}  inside {np.mean([x['inside'] for x in r]):4.0%}  "
              f"area median {np.median(a):5.1f} m2 (blind spots {np.median(b):5.1f} m2)  "
              f"same-size nearest-blind rule {np.mean([x['ref_inside'] for x in r]):4.0%}")
    show("all hidden moments", lambda x: True)
    for u in ("wifi+last_seen", "wifi", "last_seen", "blind only"):
        show(f"  evidence: {u}", lambda x, u=u: x["used"] == u)
    show("never seen (> 30 s)", lambda x: x["never"])
    show("never seen, small-room-like", lambda x: x["never"] and x["small"])
    show("never seen, Wi-Fi says someone", lambda x: x["never"] and "wifi" in x["used"])
    show("never seen, Wi-Fi says someone, small-room-like", lambda x: x["never"] and "wifi" in x["used"] and x["small"])


if __name__ == "__main__":
    main()
