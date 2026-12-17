"""Perpendicular left/right feasibility (v6, 14 Dec 2026; CPU, development rooms only; no rendering).
For each development route (24 S3DIS + 48 procedural rooms, existing plan stops), search hidden positions p with a
mirror image p' across the ROUTE LINE (c + a u + b n  <->  c + a u - b n) such that both are free, both are hidden
from every route point (spatial_feasibility.body_hidden), |b| in [1, 4] m and |a| <= 2 m. Also tries fresh routes
(plan_room-style straight routes) in the same development windows. Reports how many rooms admit >= 1 such pair.
    python simulation/robot_testing/e1_perp_feasibility.py -> slam_out/v6/e1_perp/feasibility.json"""
import json, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "simulation/robot_testing")]
from simulation import s3dis_robot_mission as sim


def pairs_for_route(win, stops, rng, n_try=400):
    import spatial_feasibility as sf
    s1, c, s3 = (np.asarray(x, float) for x in stops)
    u = (s3 - s1) / np.linalg.norm(s3 - s1)
    nv = np.array([-u[1], u[0]])
    route = s1[None] + (s3 - s1)[None] * np.linspace(0, 1, int(np.linalg.norm(s3 - s1) / 0.2) + 1)[:, None]
    pf = sim.plan_grid(win, 0.25)
    found = []
    for _ in range(n_try):
        a, b = rng.uniform(-2.0, 2.0), rng.uniform(1.0, 4.0)
        p, q = c + a * u + b * nv, c + a * u - b * nv
        if sf.at(pf, win, p) and sf.at(pf, win, q) and sf.body_hidden(win, route, p) and sf.body_hidden(win, route, q):
            found.append([round(float(a), 2), round(float(b), 2)])
            if len(found) >= 3:
                break
    return found


def room_job(room):
    import spatial_feasibility as sf
    win = sim.load_window(room["area"], room["window"])
    rng = np.random.default_rng([int(room["seed"]), 5])
    existing = pairs_for_route(win, room["stops"], rng)
    fresh, tried = [], 0
    rf = sim.largest_component(sim.plan_grid(win, 0.25))
    rc = sim.cell_xy(win, np.argwhere(rf))
    for _ in range(300):
        if len(fresh) >= 1:
            break
        c = rc[rng.integers(len(rc))]
        ang = rng.uniform(0, 2 * np.pi)
        u = np.array([np.cos(ang), np.sin(ang)])
        s = rng.uniform(1.0, 2.0)
        s1, s3 = c - s * u, c + s * u
        if not (sf.at(rf, win, s1) and sf.at(rf, win, s3) and sim.line_free(rf, sim.xy_cell(win, s1), sim.xy_cell(win, s3))):
            continue
        tried += 1
        pr = pairs_for_route(win, [s1, c, s3], rng, n_try=150)
        if pr:
            fresh.append(dict(stops=[[round(float(v), 3) for v in x] for x in (s1, c, s3)], pairs=pr))
    return dict(room=room["name"], area=room["area"], existing_route_pairs=existing, fresh_routes_tried=tried, fresh_route_found=fresh)


def main():
    from multiprocessing import Pool
    rooms = [r for f in ("slam_out/spatial/plan.json", "slam_out/v6/e1/plan_proc.json") for r in json.loads((ROOT / f).read_text())["dev"]]
    with Pool(8) as pool:
        res = pool.map(room_job, rooms)
    s3 = [r for r in res if r["area"].startswith("Area")]
    pr = [r for r in res if r["area"].startswith("Proc")]
    summ = {name: dict(rooms=len(R), existing_route_feasible=sum(bool(r["existing_route_pairs"]) for r in R),
                       fresh_route_feasible=sum(bool(r["fresh_route_found"]) for r in R),
                       either=sum(bool(r["existing_route_pairs"] or r["fresh_route_found"]) for r in R)) for name, R in (("S3DIS", s3), ("procedural", pr))}
    out = ROOT / "slam_out/v6/e1_perp/feasibility.json"
    out.write_text(json.dumps(dict(summary=summ, rooms=res), indent=1) + "\n")
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
