"""E2 pilots - Phase 2 position manifest (CPU). 12 development rooms x 8 hidden positions, robot-side Tx, the room's
existing straight E1 route and timeline. 2 positions per room are the existing E1 Stage-1 mirrored pair (renders reused,
identical locked settings); 6 new ARBITRARY positions per room are chosen by a deterministic, label-blind rule:
  candidates on a 0.2 m grid in the route frame, |x| <= 3.0 m, 1.2 <= |y| <= 4.5 m, free with 0.3 m clearance, no line of
  sight from any stop, >= 1.0 m from every already-chosen position; greedy farthest-point selection, alternating route
  sides when both sides have candidates; every new position must pass the full-timeline LiDAR audit (every 5.5 Hz scan,
  driving included, with its own motion track) with zero person returns, otherwise the next candidate is used.
Rooms: rooms with a complete robot-side E1 pair, ranked by the number of feasible candidates; 6 S3DIS rooms from distinct
room-overlap clusters + 6 procedural buildings. Writes slam_out/v6/e2_pilots/POSITION_MANIFEST.json, POSITION_SPLITS.json.
"""
import json, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "simulation/robot_testing")]
from simulation import s3dis_robot_mission as sim  # noqa: E402
from e1_missions import timeline, audit, motion_track, MOTIONS  # noqa: E402
from e1_data import rooms as all_rooms, route_frame  # noqa: E402
from e1_render import stage1_missions, key  # noqa: E402

OUT = ROOT / "slam_out/v6/e2_pilots"
SEP = 1.0


def inv_frame(room):
    c, u = np.asarray(room["c"], float), np.asarray(room["u"], float)
    u = u / np.linalg.norm(u)
    R = np.array([u, [-u[1], u[0]]])
    return lambda q: np.asarray(q, float) @ R + c


def candidates(room, win, avoid):
    to, back = route_frame(room), inv_frame(room)
    stops = [np.asarray(s, float) for s in room["stops"]]
    out = []
    for x in np.arange(-3.0, 3.01, 0.2):
        for y in np.r_[np.arange(-4.5, -1.19, 0.2), np.arange(1.2, 4.51, 0.2)]:
            w = back([x, y])
            ring = w + 0.3 * np.c_[np.cos(np.arange(8) * np.pi / 4), np.sin(np.arange(8) * np.pi / 4)]
            if win.occupied(np.vstack([w[None], ring])).any():
                continue
            if any(sim.line_of_sight(win, q, w) for q in stops):
                continue
            if any(np.linalg.norm(to(w) - to(a)) < SEP for a in avoid):
                continue
            out.append((float(x), float(y)))
    return np.array(out)


def main():
    folds = json.loads((ROOT / "slam_out/v6/e1/folds.json").read_text())
    cl_of = {r: c["cluster"] for c in folds["clusters"] for r in c["rooms"]}
    R = all_rooms()
    mis = stage1_missions()
    pairs = {}
    for src, i, s in mis:
        if s["kind"] == "matched" and s["tx_key"] == "robot_side":
            pairs.setdefault(s["room"], {}).setdefault(s["label"], {})[s["motion"]] = (src, i, s)
    full = {r: d for r, d in pairs.items() if all(l in d and set(d[l]) >= {"B", "L"} for l in (0, 1))}
    info = {}
    for r in sorted(full):
        room = R[r]
        win = sim.load_window(room["area"], room["window"])
        avoid = [full[r][l]["B"][2]["person_base"] for l in (0, 1)]
        cand = candidates(room, win, avoid)
        info[r] = dict(n=len(cand), sides=int(len(set(np.sign(cand[:, 1])))) if len(cand) else 0,
                       source="s3dis" if r.startswith("dev_") else "procedural", cluster=cl_of[r])
        print(r, info[r], flush=True)
    ranked_by_src = {src: sorted([r for r in info if info[r]["source"] == src and info[r]["n"] >= 20],
                                 key=lambda r: (-info[r]["sides"], -info[r]["n"], r)) for src in ("s3dis", "procedural")}
    rooms_out, skipped = [], []
    queue = [(src, r) for src in ("s3dis", "procedural") for r in ranked_by_src[src]]
    used_cl, taken = set(), {"s3dis": 0, "procedural": 0}
    ri = -1
    for src_q, r in queue:
        if taken[src_q] >= 6 or info[r]["cluster"] in used_cl:
            continue
        ri += 1
        room = R[r]
        win = sim.load_window(room["area"], room["window"])
        to, back = route_frame(room), inv_frame(room)
        xy, head, windows = timeline(room, win, False)
        pos = []
        # the 2 reused E1 positions: motions balanced across rooms (label 1 -> B in even rooms, L in odd rooms)
        for lab in (1, 0):
            m = ("B" if lab == 1 else "L") if ri % 2 == 0 else ("L" if lab == 1 else "B")
            src, i, s = full[r][lab][m]
            pos.append(dict(pid=None, origin="E1_stage1", stage1_key=key(src, i, s), motion=m, world=s["person_base"],
                            route=[round(float(v), 3) for v in to(s["person_base"])], seed=s["seed"]))
        cand = candidates(room, win, [p["world"] for p in pos])
        rng = np.random.default_rng([int(room["seed"]), 2026, 12, 16])
        motions = list(rng.permutation(["B", "B", "B", "L", "L", "L"]))
        rejected = 0
        while len(pos) < 8 and len(cand):
            have = np.array([p["route"] for p in pos])
            d = np.min(np.linalg.norm(cand[:, None, :] - have[None], axis=2), axis=1)
            nside = {sgn: sum(np.sign(p["route"][1]) == sgn for p in pos) for sgn in (-1, 1)}
            want = -1 if nside[-1] < nside[1] else 1
            mask = np.sign(cand[:, 1]) == want
            pool = np.flatnonzero(mask) if mask.any() else np.arange(len(cand))
            j = pool[np.argmax(d[pool])]
            if d[j] < SEP:
                break
            base_w = back(cand[j])
            m = motions[len(pos) - 2]
            seed = [int(room["seed"]), 0, 10 + len(pos), MOTIONS.index(m), 72]
            track = motion_track(m, len(xy) + 20, seed)
            n_scans, hits = audit(win, xy, head, base_w[None] + track[:len(xy)])
            if hits == 0:
                pos.append(dict(pid=None, origin="new", motion=m, world=[round(float(v), 3) for v in base_w],
                                route=[round(float(v), 3) for v in cand[j]], seed=seed, lidar_scans_audited=n_scans, lidar_person_returns=0))
            else:
                rejected += 1
            cand = np.delete(cand, j, axis=0)
        if len(pos) < 8:                                   # room cannot host 8 separated, never-seen positions -> next room
            skipped.append(dict(room=r, positions_found=len(pos), audit_rejections=rejected))
            print(r, "SKIPPED (only", len(pos), "positions)", flush=True)
            ri -= 1
            continue
        used_cl.add(info[r]["cluster"]); taken[src_q] += 1
        perm = np.random.default_rng([int(room["seed"]), 77]).permutation(len(pos))
        for k, p in enumerate(pos):
            p["pid"] = f"{r}_P{int(np.flatnonzero(perm == k)[0]) + 1}"          # ids carry no geometry / order information
        rooms_out.append(dict(room=r, area=room["area"], source=info[r]["source"], cluster=info[r]["cluster"],
                              wall_material=room["wall_material"], tx_key="robot_side", windows=[dict(stop=s, packets=[a, b]) for s, a, b in windows],
                              mission_s=round(len(xy) / 100.0, 2), positions=pos, rejected_by_audit=rejected,
                              stops_route=[[round(float(v), 3) for v in to(s)] for s in room["stops"]],
                              tx_route=[round(float(v), 3) for v in to(room["tx"]["robot_side"])]))
        print(r, len(pos), "positions; audit rejections", rejected, flush=True)
    # ---------------- splits: 4 rotating position folds; test = 2 positions, validation = 1, training = 5 per room
    splits = dict(note="Per room the 8 positions are shuffled (seeded) into 4 test pairs. Fold f: test = pair f, validation = "
                       "first position of pair (f+1)%4, training = the other 5. Every physical position is held out exactly once.", folds=[])
    groups = {}
    for ro in rooms_out:
        order = list(np.random.default_rng([hash(ro["room"]) % 2**31 if False else sum(map(ord, ro["room"])), 5]).permutation([p["pid"] for p in ro["positions"]]))
        groups[ro["room"]] = [order[2 * g:2 * g + 2] for g in range(4)]
    for f in range(4):
        fs = dict(fold=f, train=[], val=[], test=[])
        for r, g in groups.items():
            fs["test"] += g[f]; fs["val"] += g[(f + 1) % 4][:1]
            fs["train"] += [p for gg in range(4) if gg != f for p in g[gg] if p not in g[(f + 1) % 4][:1]]
        splits["folds"].append(fs)
    # building-held-out (exploratory): 4 folds of 3 rooms
    rr = [ro["room"] for ro in rooms_out]
    perm = np.random.default_rng(1612).permutation(len(rr))
    splits["building_folds"] = [dict(fold=f, test_rooms=[rr[i] for i in perm[3 * f:3 * f + 3]],
                                     val_rooms=[rr[i] for i in perm[3 * ((f + 1) % 4):3 * ((f + 1) % 4) + 3]]) for f in range(4)]
    # ---------------- label-free / prior baselines and separations
    allp = [(ro["room"], np.array(p["route"])) for ro in rooms_out for p in ro["positions"]]
    seps = [np.linalg.norm(a - b) for ro in rooms_out for i, a in enumerate([np.array(p["route"]) for p in ro["positions"]])
            for b in [np.array(p["route"]) for p in ro["positions"]][i + 1:]]
    prior_err, centre_err = [], []
    for fs in splits["folds"]:
        pr = {p["pid"]: np.array(p["route"]) for ro in rooms_out for p in ro["positions"]}
        for ro in rooms_out:
            tr = [pr[p] for p in fs["train"] if p.startswith(ro["room"] + "_")]
            te = [pr[p] for p in fs["test"] if p.startswith(ro["room"] + "_")]
            mu = np.mean(tr, 0)
            prior_err += [float(np.linalg.norm(t - mu)) for t in te]
            centre_err += [float(np.linalg.norm(t)) for t in te]
    pe, ce = np.array(prior_err), np.array(centre_err)
    stats = dict(rooms=len(rooms_out), positions=sum(len(ro["positions"]) for ro in rooms_out),
                 new_missions_to_render=sum(p["origin"] == "new" for ro in rooms_out for p in ro["positions"]),
                 pairwise_separation_m=dict(min=float(np.min(seps)), median=float(np.median(seps)), max=float(np.max(seps))),
                 along_abs_m=dict(median=float(np.median([abs(p[1][0]) for p in allp])), max=float(np.max([abs(p[1][0]) for p in allp]))),
                 perp_abs_m=dict(median=float(np.median([abs(p[1][1]) for p in allp])), min=float(np.min([abs(p[1][1]) for p in allp])),
                                 max=float(np.max([abs(p[1][1]) for p in allp]))),
                 both_sides_rooms=int(sum(len({np.sign(p["route"][1]) for p in ro["positions"]}) == 2 for ro in rooms_out)),
                 training_position_prior_baseline=dict(median_error_m=float(np.median(pe)), p90=float(np.percentile(pe, 90)),
                                                       within_1m=float((pe <= 1).mean()), within_2m=float((pe <= 2).mean())),
                 route_centre_baseline=dict(median_error_m=float(np.median(ce)), within_2m=float((ce <= 2).mean())),
                 expected_render_gpu_min=round(sum(p["origin"] == "new" for ro in rooms_out for p in ro["positions"]) * 30.5 / 60 + 12 * 0.3, 1))
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "POSITION_MANIFEST.json").write_text(json.dumps(dict(created="16 Dec 2026", rule=__doc__.strip(), room_feasibility=info,
                                                                rooms=rooms_out, skipped_rooms=skipped, stats=stats), indent=1))
    (OUT / "POSITION_SPLITS.json").write_text(json.dumps(splits, indent=1))
    print(json.dumps(stats, indent=1))


if __name__ == "__main__":
    main()
