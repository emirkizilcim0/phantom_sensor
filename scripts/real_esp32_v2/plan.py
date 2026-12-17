"""Frozen, seeded trial plan for one room (pilot v2).   python -m scripts.real_esp32_v2.plan --study D:/kiroshi_study_v2 --room R01 --seed 2101

Per room: 96 occupied trials = 3 independently randomized blocks x (8 positions x 2 activities x 2 routes);
20 no-hidden-target trials (10 per route): 12 'empty' + 8 'visible_passerby' (robot side, no hidden target), interleaved
6 / 8 / 6 across blocks. Disturbances (fan / passerby) are balanced: in every block each position gets exactly one
disturbed trial, rotating activity x route across blocks (Latin assignment), disturbance kind alternating.
Leave-two-positions-out pairs: the perfect matching of P1..P8 into 4 pairs that maximizes the minimum pair separation,
requiring both |dx| and |dy| > 0.3 m where feasible (frozen at plan time from the surveyed marks; labels only).
Writes rooms/<room>/plan.json (+ plan.csv) with seeds, order and SHA-256 of room.json and of the plan.
"""
import argparse, csv, itertools, json, time
from pathlib import Path
import numpy as np

from .common import PROTOCOL_VERSION, ACTIVITIES, ROUTES, read_json, sha256_json, validate_room, write_json

SCALES = {"pilot": dict(blocks=3, activities=ACTIVITIES, routes=ROUTES, neg_split=(6, 8, 6), neg_empty=12),
          "rehearsal": dict(blocks=3, activities=("B",), routes=ROUTES, neg_split=(2, 2, 2), neg_empty=4)}


def matchings(items):
    if not items:
        yield []
        return
    a = items[0]
    for i in range(1, len(items)):
        b = items[i]
        rest = items[1:i] + items[i + 1:]
        for m in matchings(rest):
            yield [(a, b)] + m


def swap_pairs(xy):
    best, best_key = None, None
    for m in matchings(list(range(8))):
        both = all(abs(xy[a, 0] - xy[b, 0]) > 0.3 and abs(xy[a, 1] - xy[b, 1]) > 0.3 for a, b in m)
        sep = min(np.linalg.norm(xy[a] - xy[b]) for a, b in m)
        key = (both, sep)
        if best_key is None or key > best_key:
            best, best_key = m, key
    return [[f"P{a + 1}", f"P{b + 1}"] for a, b in best], dict(both_axes=bool(best_key[0]), min_separation_m=float(best_key[1]))


def make_plan(room, seed, scale="pilot"):
    S = SCALES[scale]
    xy = validate_room(room)
    rng = np.random.default_rng(seed)
    acts, routes = S["activities"], S["routes"]
    cells = [(f"P{p}", a, r) for p in range(1, 9) for a in acts for r in routes]
    combos = [(a, r) for a in acts for r in routes]
    trials = []
    n_neg = sum(S["neg_split"])
    neg_kinds = ["empty"] * S["neg_empty"] + ["visible_passerby"] * (n_neg - S["neg_empty"])
    neg_kinds = list(rng.permutation(neg_kinds))
    neg_routes = list(itertools.islice(itertools.cycle(routes), n_neg))
    neg_routes = list(rng.permutation(neg_routes))
    k = 0
    for b in range(S["blocks"]):
        block = []
        for pos, a, r in cells:
            block.append(dict(kind="occupied", position=pos, activity=a, route=r, disturbance="none"))
        for p in range(1, 9):                                   # one disturbed trial per position per block (Latin rotation)
            a, r = combos[(p + b) % len(combos)]
            t = next(t for t in block if t["position"] == f"P{p}" and t["activity"] == a and t["route"] == r)
            t["disturbance"] = "fan" if (p + b) % 2 == 0 else "passerby"
        for _ in range(S["neg_split"][b]):
            kind, r = neg_kinds[k], neg_routes[k]
            dist = "passerby" if kind == "visible_passerby" else ("fan" if k % 2 == 0 else "none")
            block.append(dict(kind=kind, position=None, activity=None, route=r, disturbance=dist))
            k += 1
        order = rng.permutation(len(block))
        for j in order:
            trials.append(dict(block=b + 1, **block[j]))
    for i, t in enumerate(trials):
        t["trial"] = f"T{i + 1:03d}"
        t["heading"] = "participant faces the wall (towards the robot side)" if t["kind"] == "occupied" else None
        t["posture"] = {"B": "seated, normal breathing", "L": "standing, breathing + small weight shifts"}.get(t["activity"])
    pairs, pair_info = swap_pairs(xy)
    plan = dict(protocol=PROTOCOL_VERSION, created=time.strftime("%Y-%m-%d %H:%M:%S"), room=room["room"], building=room["building"],
                scale=scale, seed=seed, room_sha256=sha256_json(room), trials=trials, swap_pairs=pairs, swap_pair_info=pair_info,
                counts=dict(occupied=sum(t["kind"] == "occupied" for t in trials), empty=sum(t["kind"] == "empty" for t in trials),
                            visible_passerby=sum(t["kind"] == "visible_passerby" for t in trials)),
                selection_rule="for each planned trial, the FIRST attempt (chronological) whose QC passes; all attempts kept in the QC ledger",
                estimated_hours=round(len(trials) * 70 / 3600, 2))
    plan["plan_sha256"] = sha256_json({k: v for k, v in plan.items() if k != "created"})
    return plan


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--study", required=True); ap.add_argument("--room", required=True)
    ap.add_argument("--seed", type=int, required=True); ap.add_argument("--scale", default="pilot", choices=SCALES)
    a = ap.parse_args()
    d = Path(a.study) / "rooms" / a.room
    plan = make_plan(read_json(d / "room.json"), a.seed, a.scale)
    write_json(d / "plan.json", plan, exclusive=True)                 # a frozen plan is never overwritten
    with open(d / "plan.csv", "x", newline="") as f:
        w = csv.DictWriter(f, ["trial", "block", "kind", "position", "activity", "route", "disturbance", "posture", "heading"])
        w.writeheader()
        for t in plan["trials"]:
            w.writerow({k: t.get(k) for k in w.fieldnames})
    print(f"{a.room}: {plan['counts']} -> {len(plan['trials'])} trials, about {plan['estimated_hours']} h at 70 s/trial; "
          f"swap pairs {plan['swap_pairs']} ({plan['swap_pair_info']}); plan sha256 {plan['plan_sha256'][:12]}")


if __name__ == "__main__":
    main()
