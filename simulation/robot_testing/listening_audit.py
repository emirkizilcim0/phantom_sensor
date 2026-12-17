"""Independent audit of the 13 Dec listening-policy runs (CPU only; reads the saved traces, renders nothing).

For every mission in slam_out/listening/closed_loop_*.jsonl the executed trajectory is replayed exactly as
listening_policy.py ran it: start at s1, 10 s listens at the logged positions, STRAIGHT-LINE drives between them at
0.4 m/s (as executed), the person's breathing / micro-motion from the same seed (Room: rng = default_rng(seed),
micro_motion first), person time advancing +1000 packets per listen and +distance/speed per drive.

movement   each executed drive is checked on the TRUE map: does the straight segment cross an occupied cell, does it
           pass closer than the robot's 0.25 m planning clearance, and how much longer is the shortest collision-free
           path (grid A* on the true map with 0.25 m clearance) than the straight segment that was charged.
visibility the LiDAR is simulated at its real rate (5.5 Hz) for the WHOLE mission (while listening and while driving),
           with the person as a 0.2 m body at its micro-motion position: first visible scan time, number of scans
           with a person return, number of person returns (beams), visible duration. (The original runs scanned only at
           the start and every 0.5 m of driving, and with the person frozen at the base position.)
budget     listening time + charged driving time vs the 60 s budget, and the same with true path lengths.

    python simulation/robot_testing/listening_audit.py    -> slam_out/listening/audit.json (+ audit_missions.jsonl)
"""
from __future__ import annotations

import json
import sys
import zlib
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from simulation import s3dis_robot_mission as sim  # noqa: E402

SCAN_HZ, SPEED, LISTEN_S, CLEAR = 5.5, 0.4, 10.0, 0.25
OUT = ROOT / "slam_out/listening"


def person_spec(room, scenario):
    if scenario.startswith("person, Tx robot side"):
        return "robot_side", room["pL"]
    if scenario.startswith("person realistic"):
        return "human_side", room["realistic"][2]
    return "robot_side", None


def segment_check(win, dist_m, a, b):
    n = max(2, int(np.linalg.norm(b - a) / 0.02))
    pts = a[None] + (b - a)[None] * np.linspace(0, 1, n)[:, None]
    r, c = win.to_cell(pts)
    ok = (r >= 0) & (r < win.occ.shape[0]) & (c >= 0) & (c < win.occ.shape[1])
    clear = np.full(len(pts), 0.0)
    clear[ok] = dist_m[r[ok], c[ok]]
    return dict(crosses_occupied=bool((clear <= 0).any()), min_clearance_m=round(float(clear.min()), 3))


def true_path_length(win, free, a, b):
    try:
        path = sim.astar(free, sim.xy_cell(win, a), sim.xy_cell(win, b))
    except (ValueError, KeyError, IndexError):
        return None
    xy = sim.cell_xy(win, np.array(path))
    return float(np.linalg.norm(np.diff(xy, axis=0), axis=1).sum())


def audit_mission(rec, room):
    from scipy import ndimage
    win = sim.load_window(room["area"], room["window"])
    dist_m = ndimage.distance_transform_edt(~win.occ) * win.res
    free = sim.largest_component(sim.plan_grid(win, CLEAR))
    tx_key, person = person_spec(room, rec["scenario"])
    seed = zlib.crc32(f"{room['name']}|{rec['scenario']}".encode())
    rng = np.random.default_rng(seed)
    micro = sim.micro_motion(int((60 + 60) * 100), rng, 0.01)
    pos = [np.array(room["stops"][0], float)] + [np.array(s["xy"], float) for s in rec["trace"]]
    # timeline: listen at pos[k+1]? No: the robot listens at its current position, then drives to the next.
    listen_at = [np.array(s["xy"], float) for s in rec["trace"]]
    moves, t, t_person = [], 0.0, 0
    events = []                                         # (kind, start_t, duration, from, to, person packet start)
    here = np.array(room["stops"][0], float)
    for k, xy in enumerate(listen_at):
        if np.linalg.norm(xy - here) > 0.05:            # a drive happened before this listen
            d = float(np.linalg.norm(xy - here))
            events.append(("drive", t, d / SPEED, here, xy, t_person))
            t_person += int(d / SPEED * 100)
            t += d / SPEED
            here = xy
        events.append(("listen", t, LISTEN_S, here, here, t_person))
        t_person += 1000
        t += LISTEN_S
    for kind, t0, dur, a, b, tp in events:
        if kind == "drive":
            seg = segment_check(win, dist_m, a, b)
            tl = true_path_length(win, free, a, b)
            moves.append(dict(frm=[round(float(v), 2) for v in a], to=[round(float(v), 2) for v in b],
                              straight_m=round(float(np.linalg.norm(b - a)), 3), true_path_m=None if tl is None else round(tl, 3),
                              reachable_with_clearance=tl is not None, **seg))
    vis = dict(scans=0, visible_scans=0, person_returns=0, first_visible_s=None, before_first_listen=0, while_listening=0,
               while_driving=0)
    if person is not None:
        p0 = np.asarray(person, float)
        for kind, t0, dur, a, b, tp in events:
            n = max(1, int(dur * SCAN_HZ))
            for i in range(n):
                f = i / n
                robot = a + (b - a) * f
                k = min(int(tp + f * dur * 100), len(micro) - 1)
                body = p0 + micro[k]
                _ang, _r, lab = sim.lidar_scan(win, (robot[0], robot[1], 0.0), bodies=[(body, sim.HUMAN_LIDAR_RADIUS, 0)],
                                               rng=np.random.default_rng(i), return_hits=True)
                vis["scans"] += 1
                hits = int((lab == 0).sum())
                if hits:
                    vis["visible_scans"] += 1
                    vis["person_returns"] += hits
                    vis["while_listening" if kind == "listen" else "while_driving"] += 1
                    if vis["first_visible_s"] is None:
                        vis["first_visible_s"] = round(t0 + f * dur, 2)
        vis["visible_duration_s"] = round(vis["visible_scans"] / SCAN_HZ, 2)
    charged = sum(e[2] for e in events)
    true_drive = sum((m["true_path_m"] or m["straight_m"]) / SPEED for m in moves)
    return dict(room=rec["room"], scenario=rec["scenario"], policy=rec["policy"], person=person is not None,
                moves=moves, visibility=vis, listens=len(listen_at),
                time_charged_s=round(charged, 1),
                time_with_true_paths_s=round(len(listen_at) * LISTEN_S + true_drive, 1))


def main():
    plan = json.loads((ROOT / "slam_out/spatial/plan.json").read_text())
    rooms = {r["name"]: r for role in plan for r in plan[role]}
    files = sorted(OUT.glob("closed_loop_dev_0-3_cost*.jsonl")) + [OUT / "closed_loop_test_all.jsonl"]
    out_lines, res = [], {}
    for f in files:
        rows = [json.loads(x) for x in f.read_text().splitlines() if x.strip()]
        audits = [audit_mission(r, rooms[r["room"]]) for r in rows]
        out_lines += [dict(a, file=f.name) for a in audits]
        mv = [m for a in audits for m in a["moves"]]
        occ = [a for a in audits if a["person"]]
        seen = [a for a in occ if a["visibility"]["visible_scans"] > 0]
        res[f.name] = dict(
            missions=len(audits), drives=len(mv),
            drives_crossing_occupied=sum(m["crosses_occupied"] for m in mv),
            drives_below_clearance=sum(m["min_clearance_m"] < CLEAR for m in mv),
            drives_unreachable_with_clearance=sum(not m["reachable_with_clearance"] for m in mv),
            charged_vs_true_length_median=round(float(np.median([m["true_path_m"] / max(m["straight_m"], 1e-6) for m in mv if m["true_path_m"]])), 3) if mv else None,
            missions_over_60s_with_true_paths=sum(a["time_with_true_paths_s"] > 60 + 1e-6 for a in audits),
            occupied_missions=len(occ), occupied_missions_person_visible=len(seen),
            visible_by_policy={p: f"{sum(1 for a in seen if a['policy'] == p)}/{sum(1 for a in occ if a['policy'] == p)}"
                               for p in sorted({a["policy"] for a in occ})},
            visible_by_scenario={s: f"{sum(1 for a in seen if a['scenario'] == s)}/{sum(1 for a in occ if a['scenario'] == s)}"
                                 for s in sorted({a["scenario"] for a in occ})},
            visible_before_first_listen=sum(1 for a in seen if a["visibility"]["first_visible_s"] is not None and a["visibility"]["first_visible_s"] < LISTEN_S),
            drives_by_policy={p: f"{sum(m['crosses_occupied'] for a in audits if a['policy'] == p for m in a['moves'])} crossing / "
                                 f"{sum(len(a['moves']) for a in audits if a['policy'] == p)}" for p in sorted({a["policy"] for a in audits})})
        print(f.name, json.dumps(res[f.name]), flush=True)
    (OUT / "audit_missions.jsonl").write_text("\n".join(json.dumps(x) for x in out_lines) + "\n")
    (OUT / "audit.json").write_text(json.dumps(res, indent=1) + "\n")


if __name__ == "__main__":
    main()
