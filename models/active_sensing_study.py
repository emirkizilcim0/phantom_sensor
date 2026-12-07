"""Where should the robot stop so that Wi-Fi catches hidden people? An offline study (7 Dec 2026).

The robot senses with Wi-Fi only while it stands still, and the link mainly notices people near the straight
line from the transmitter (Tx) to the robot (Rx). Today the robot stops at fixed patrol stops. This study asks,
on the 27 unseen test missions, how often a hidden person would be caught at a stop if the robot stopped
  1. at the fixed stop (today),
  2. at a nearby spot chosen from the localization network's heatmap of where hidden people may be
     (AI-informed: no truth used),
  3. at the best nearby spot knowing where the hidden people really are (oracle: the upper limit).
Nearby = reachable free floor within 3 m of the fixed stop.

How likely Wi-Fi is to catch a person is not a physics formula: it is the Wi-Fi network's own measured
detection rate as a function of the person's detour from the Tx -> Rx line (simulated validation stops). A first
check compares this curve's prediction at the fixed stops with what the network really reported there.
Limits: one number per detour ignores walls between person and link, and moving to a new spot costs driving time
(reported as metres).

    python -m models.active_sensing_study          # slam_out/active_sensing_study.json
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

import numpy as np
import torch

DATA = Path("datasets/robot_rx")
RADIUS = float(os.environ.get("STUDY_RADIUS", "3.0"))
OUT = Path(f"slam_out/active_sensing_study_r{RADIUS:g}.json" if RADIUS != 3.0 else "slam_out/active_sensing_study.json")
EDGES = np.array([0.0, 0.25, 0.5, 1.0, 1.5, 2.0, 3.0, 5.0, 1e9])


def detection_curve(device):
    """P(Wi-Fi says "someone") per detour bin, and its false-alarm rate, on the simulated validation stops."""
    from models import csi_presence_free as cf
    from models.tracking_common_names import VALIDATION
    jobs = json.loads(Path("slam_out/multi_missions.json").read_text())
    ws = cf.mission_windows(VALIDATION + [j["name"] for j in jobs if j["role"] == "validation"])
    model = cf.ReferenceFreeCSI(Path("slam_out/csi_presence_free_v4.pt"))
    prob = cf.predict(model.net.to(device), ws, device)[0]
    said = prob >= model.threshold
    y, d = np.asarray(ws.y, bool), np.asarray(ws.detour, float)
    rate = []
    for a, b in zip(EDGES[:-1], EDGES[1:]):
        sel = y & (d >= a) & (d < b)
        rate.append(float(said[sel].mean()) if sel.sum() >= 20 else np.nan)
    rate = np.array(rate)
    rate = np.where(np.isnan(rate), np.nanmin(rate), rate)
    return dict(edges=EDGES.tolist(), rate=rate.tolist(), false_alarm=float(said[~y].mean()),
                threshold=float(model.threshold), windows=int(len(y)))


def p_catch(curve, people_xy, rx_xy, tx):
    """P(at least one of these people is caught) for a robot at each rx (rows): [len(rx)]."""
    rx = np.atleast_2d(rx_xy)
    if not len(people_xy):
        return np.zeros(len(rx))
    rate = np.asarray(curve["rate"])
    miss = np.ones(len(rx))
    for p in np.atleast_2d(people_xy):
        detour = np.linalg.norm(p - tx) + np.linalg.norm(rx - p, axis=1) - np.linalg.norm(rx - tx, axis=1)
        k = np.clip(np.searchsorted(EDGES, detour, side="right") - 1, 0, len(rate) - 1)
        miss *= 1 - rate[k]
    return 1 - miss


def expected_catch(curve, heat_xy, heat_w, rx_xy, tx):
    """Heatmap-weighted P(caught) for each candidate rx: what the robot can expect without knowing the truth."""
    rx = np.atleast_2d(rx_xy)
    rate = np.asarray(curve["rate"])
    d = (np.linalg.norm(heat_xy - tx, axis=1)[None] + np.linalg.norm(rx[:, None] - heat_xy[None], axis=2)
         - np.linalg.norm(rx - tx, axis=1)[:, None])
    k = np.clip(np.searchsorted(EDGES, d, side="right") - 1, 0, len(rate) - 1)
    return (rate[k] * heat_w[None]).sum(1) / max(heat_w.sum(), 1e-9)


def main():
    from models.eval_mp import load_build
    from models.multi_frames import names_of
    from models.multi_person_nets import load_net, run_mission
    from simulation import s3dis_robot_mission as sim
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t0 = time.time()
    curve = detection_curve(device)
    print(f"Wi-Fi detection rate by detour (m) {dict(zip(EDGES[:-1].tolist(), np.round(curve['rate'], 3).tolist()))}, "
          f"false alarms {curve['false_alarm']:.3f} ({time.time() - t0:.0f} s)", flush=True)
    loc = load_net("localization").to(device)
    rows = []
    for st in ("test_rooms", "test_area6", "test_procedural"):
        for name in names_of(st):
            m = load_build(name, "clear")
            if m is None:
                continue
            with np.load(DATA / f"{name}.npz") as z:
                win = sim.Window(z["occ"], z["wall"], z["floor"], float(z["res"]), z["origin"])
                stops, stop_pose, tx = z["stops_patrol"], z["stop_patrol_pose"], z["tx"][:2]
            free = sim.cell_xy(win, np.argwhere(sim.largest_component(sim.plan_grid(win, 0.20))))
            center, _off, vis, _disp = run_mission(loc, m, device)
            heat = (torch.sigmoid(center) * (1 - torch.sigmoid(vis))).numpy()      # hidden-person heat per cell
            cells = m.grid.centres.reshape(-1, 2)
            th = curve["threshold"]
            for s, row in enumerate(stops):
                inside = np.flatnonzero((m.times >= row[0]) & (m.times < row[1]))
                if len(inside) < 3:
                    continue
                mid = inside[len(inside) // 2]
                hidden = m.people[mid, np.flatnonzero(m.status[mid] == 2)]
                if not len(hidden):
                    continue
                stop_xy = stop_pose[s][:2]
                cand = free[np.linalg.norm(free - stop_xy, axis=1) <= RADIUS]
                if not len(cand):
                    continue
                pc = p_catch(curve, hidden, cand, tx)
                h = heat[max(inside[0] - 1, 0)].ravel()                             # just before stopping
                keep = h > 0.02
                pick = int(np.argmax(expected_catch(curve, cells[keep], h[keep], cand, tx))) if keep.any() else \
                    int(np.argmin(np.linalg.norm(cand - stop_xy, axis=1)))
                on = m.vec[inside, 0] > 0                                            # the network's own answers
                actual = bool((m.vec[inside[on], 1] >= th).any()) if on.any() else None
                rows.append(dict(set=st, mission=name, stop=s, hidden=int(len(hidden)), people=int(m.K),
                                 fixed=float(p_catch(curve, hidden, stop_xy, tx)[0]), informed=float(pc[pick]),
                                 oracle=float(pc.max()), drive_informed=float(np.linalg.norm(cand[pick] - stop_xy)),
                                 drive_oracle=float(np.linalg.norm(cand[int(np.argmax(pc))] - stop_xy)),
                                 actual=actual))
            print(f"{name}: {sum(r['mission'] == name for r in rows)} stops with a hidden person ({time.time() - t0:.0f} s)",
                  flush=True)
    r = {k: np.array([x[k] for x in rows], float) for k in ("fixed", "informed", "oracle", "drive_informed", "drive_oracle")}
    act = np.array([x["actual"] for x in rows if x["actual"] is not None], float)
    pred = np.array([x["fixed"] for x in rows if x["actual"] is not None], float)
    summary = dict(stops_with_hidden_person=len(rows),
                   caught_fixed_stops=round(float(r["fixed"].mean()), 3),
                   caught_ai_informed_stops=round(float(r["informed"].mean()), 3),
                   caught_oracle_stops=round(float(r["oracle"].mean()), 3),
                   drive_m_informed=round(float(np.median(r["drive_informed"])), 2),
                   drive_m_oracle=round(float(np.median(r["drive_oracle"])), 2),
                   check_curve_vs_network_at_fixed_stops=dict(predicted=round(float(pred.mean()), 3),
                                                              network_said=round(float(act.mean()), 3),
                                                              stops=int(len(act))))
    for g, pick in (("single person", lambda x: x["people"] == 1), ("2-4 people", lambda x: x["people"] > 1)):
        sel = [x for x in rows if pick(x)]
        if sel:
            summary[g] = {k: round(float(np.mean([x[k] for x in sel])), 3) for k in ("fixed", "informed", "oracle")} | \
                         dict(stops=len(sel))
    OUT.write_text(json.dumps(dict(summary=summary, curve=curve, rows=rows), indent=1) + "\n")
    print(json.dumps(summary, indent=1), flush=True)


if __name__ == "__main__":
    main()
