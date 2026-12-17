"""Real-ESP32 study: randomized trial plan per room (CPU, no hardware).

    python scripts/real_esp32/plan_trials.py --protocol pilot --room R01 --seed 1501 --out study/R01/plan.csv
    python scripts/real_esp32/plan_trials.py --protocol full  --room R03 --seed 1503 --out study/R03/plan.csv

Positions P1..P8 are tape marks in the ROUTE FRAME (x along the route from the centre stop c, y to the left, metres),
measured on site and entered in study/<room>/room.json (see REAL_ESP32_FULL_VALIDATION.md). The plan only references
their ids; the order is randomized with the given seed so that it is reproducible but not chosen by the operator.
"""
import argparse, csv, itertools
from pathlib import Path
import numpy as np

PROTOCOLS = {
    #          positions                         activities    routes                    Tx placements   reps  empty  disturb_share
    "pilot": dict(pos=["P1", "P2", "P3", "P4"], act=["B", "L"], route=["straight", "L"], tx=["TX1"], reps=3, empty=20, disturb=0.25),
    "full":  dict(pos=[f"P{i}" for i in range(1, 9)], act=["B", "L"], route=["straight", "L"], tx=["TX1", "TX2"], reps=2, empty=36, disturb=0.25),
}


def plan(protocol, seed):
    P = PROTOCOLS[protocol]
    rng = np.random.default_rng(seed)
    rows = []
    for pos, act, route, rep in itertools.product(P["pos"], P["act"], P["route"], range(P["reps"])):
        tx = P["tx"][rep % len(P["tx"])]                      # Tx placements alternate across repetitions
        rows.append(dict(kind="occupied", position=pos, activity=act, route=route, tx=tx, rep=rep))
    combos = list(itertools.product(P["route"], P["tx"]))       # every route x Tx cell gets the same number of empties
    assert P["empty"] % len(combos) == 0, "empty trials must divide evenly over route x Tx"
    for e in range(P["empty"]):
        route, tx = combos[e % len(combos)]
        rows.append(dict(kind="empty", position="-", activity="-", route=route, tx=tx, rep=e // len(combos)))
    for r in rows:                                            # realistic disturbance on the ROBOT side (fan / passer-by)
        r["disturbance"] = rng.choice(["fan", "passerby"]) if rng.random() < P["disturb"] else "none"
    order = rng.permutation(len(rows))
    out = []
    for k, i in enumerate(order):
        r = dict(rows[i]); r["trial"] = f"T{k + 1:03d}"; out.append(r)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--protocol", choices=PROTOCOLS, required=True)
    ap.add_argument("--room", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    rows = plan(a.protocol, a.seed)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, ["trial", "kind", "position", "activity", "route", "tx", "rep", "disturbance"])
        w.writeheader(); w.writerows(rows)
    occ = sum(r["kind"] == "occupied" for r in rows)
    print(f"{a.room}: {len(rows)} trials ({occ} occupied, {len(rows) - occ} empty); est. {len(rows) * 70 / 3600:.1f} h at 70 s/trial")


if __name__ == "__main__":
    main()
