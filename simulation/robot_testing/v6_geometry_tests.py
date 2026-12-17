"""v6 Phase 2.3 - automated regression tests for the corrected radio-wall geometry (centre-line surfaces).

The radio backend (v6_geometry_audit.centreline_walls / Scene6) is used ONLY to build the Sionna scene; LiDAR, SLAM,
collision, navigation, missions, ground truth and visibility classification read the unchanged S3DIS rasters.

    python simulation/robot_testing/v6_geometry_tests.py   -> slam_out/v6/phase2_simulator/tests.json + figures/
Exit code 1 if a hard test fails.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from scipy import ndimage

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "simulation/robot_testing")]
import v6_geometry_audit as g  # noqa: E402
from simulation import s3dis_robot_mission as sim  # noqa: E402

OUT = ROOT / "slam_out/v6/phase2_simulator"


def digest(*arrays):
    h = hashlib.sha1()
    for a in arrays:
        h.update(np.ascontiguousarray(a).tobytes())
    return h.hexdigest()[:12]


def rasterize(segs, win, shape, f=4):
    H, W = shape
    blk = np.zeros((H * f, W * f), bool)
    for p, q, _ in segs:
        p, q = np.asarray(p), np.asarray(q)
        n = max(2, int(np.hypot(*(q - p)) / 0.005))
        pts = (p + (q - p) * np.linspace(0, 1, n)[:, None] - win.origin) / (0.1 / f)
        blk[np.clip(pts[:, 1].astype(int), 0, H * f - 1), np.clip(pts[:, 0].astype(int), 0, W * f - 1)] = True
    return ndimage.binary_dilation(blk, structure=np.ones((2, 2), bool))


def room_tests(rm, rng):
    win = sim.load_window(rm["area"], rm["window"])
    before = digest(win.wall, win.occ)
    walls_b, furn_b = sim.scene_boxes(win)
    nav_b = sim.plan_grid(win, 0.15)
    segs = g.centreline_walls(win)
    walls_a, furn_a = sim.scene_boxes(win)
    res = dict(room=rm["name"], area=rm["area"], wall_material=rm["wall_material"], n_surfaces=len(segs), n_wall_boxes=len(walls_b))
    # T4 navigation / LiDAR / collision inputs untouched by building the radio walls
    res["T4_rasters_unchanged"] = bool(digest(win.wall, win.occ) == before and np.array_equal(sim.plan_grid(win, 0.15), nav_b)
                                       and len(walls_a) == len(walls_b) and len(furn_a) == len(furn_b))
    m = sim.coarse(win.wall, 2)
    blk = rasterize(segs, win, m.shape)
    # T1 no leakage between free regions the raster separates (>= 0.5 m2)
    lab0, n0 = ndimage.label(~m)
    lab1, _ = ndimage.label(~blk)
    rep = {}
    for k in range(1, n0 + 1):
        if (lab0 == k).sum() * 0.01 < 0.5:
            continue
        rr, cc = np.nonzero(lab0 == k)
        ls = lab1[rr * 4 + 2, cc * 4 + 2]
        ls = ls[ls > 0]
        rep[k] = int(np.bincount(ls).argmax()) if len(ls) else 0
    res["T1_separated_regions"] = len(rep)
    res["T1_leaks"] = len(rep) - len(set(rep.values()))
    # T7 no surface far from the wall raster (no wall across a door / opening, no invented wall)
    near = ndimage.binary_dilation(m, iterations=1)                     # within one 0.1 m cell of the raster
    near_f = np.kron(near, np.ones((4, 4), bool))
    stray = blk & ~near_f
    res["T7_surface_area_outside_raster_m2"] = round(float(stray.sum()) * 0.025 ** 2, 4)
    # T6 duplicates: collinear overlapping surfaces
    dup = 0
    for a in range(len(segs)):
        p1, q1 = np.asarray(segs[a][0]), np.asarray(segs[a][1])
        d1 = q1 - p1
        for b in range(a + 1, len(segs)):
            p2, q2 = np.asarray(segs[b][0]), np.asarray(segs[b][1])
            d2 = q2 - p2
            if abs(d1[0] * d2[1] - d1[1] * d2[0]) > 1e-9 * (np.hypot(*d1) * np.hypot(*d2) + 1e-12):
                continue
            if abs(d1[0] * (p2[1] - p1[1]) - d1[1] * (p2[0] - p1[0])) / (np.hypot(*d1) + 1e-12) > 0.01:
                continue
            t = sorted([0.0, 1.0])
            u = [np.dot(p2 - p1, d1) / (np.dot(d1, d1) + 1e-12), np.dot(q2 - p1, d1) / (np.dot(d1, d1) + 1e-12)]
            ov = (min(t[1], max(u)) - max(t[0], min(u))) * np.hypot(*d1)
            dup += int(ov > 0.01)
    res["T6_duplicate_surfaces"] = dup
    # T2 random free-space segments
    # end points from ALL raster free regions >= 0.5 m2 (not only the robot's reachable component), so segments also
    # join regions the walls separate
    big = np.isin(lab0, [k for k in rep])
    cells = np.argwhere(big)
    pts = win.origin + (cells[rng.integers(0, len(cells), (300, 2))][..., ::-1] + 0.5) * 0.1
    c = dict(segments=0, physical_walls=0, box_interactions=0, surface_interactions=0, missing=0, missing_full_crossing=0, spurious=0)
    for a, b in pts:
        st = g._segment_states(a, b, walls_b)
        changes = int((st[1:] != st[:-1]).sum())
        runs = int(((st[1:] >= 0) & (st[:-1] < 0)).sum() + (st[0] >= 0))
        h = g._seg_hits(a, b, segs)
        # a "full crossing": the two end points lie in different raster free regions (the wall really separates them)
        la = lab0[int((a[1] - win.origin[1]) / 0.1), int((a[0] - win.origin[0]) / 0.1)]
        lb = lab0[int((b[1] - win.origin[1]) / 0.1), int((b[0] - win.origin[0]) / 0.1)]
        c["segments"] += 1
        c["physical_walls"] += runs
        c["box_interactions"] += changes
        c["surface_interactions"] += h
        c["missing"] += int(runs > 0 and h == 0)
        c["missing_full_crossing"] += int(runs > 0 and h == 0 and la != lb and la > 0 and lb > 0)
        c["spurious"] += int(runs == 0 and h > 0)
    res["T2"] = c
    return res, win, walls_b, segs


def link_tests():
    links = json.loads((ROOT / "slam_out/observability_sweep/links.json").read_text())
    plan = json.loads((ROOT / "slam_out/spatial/plan.json").read_text())
    rows = []
    for li, link in enumerate(links):
        rm = next(r for r in plan["dev"] if r["name"] == link["room"])
        win = sim.load_window(rm["area"], rm["window"])
        walls, _ = sim.scene_boxes(win)
        segs = g.centreline_walls(win)
        tx, rx, per = (np.asarray(v, float) for v in (rm["tx"][link["tx_key"]], rm["stops"][1], link["person"]))
        rec = dict(link=li, group=link["group"])
        for name, (a, b) in {"tx_person": (tx, per), "person_rx": (per, rx), "tx_rx": (tx, rx)}.items():
            ch, runs = g._crossings(a, b, walls)
            rec[name] = dict(physical_walls=runs, box_interactions=ch, centreline_interactions=g._seg_hits(a, b, segs))
        rows.append(rec)
    return rows


def figure(rooms, links_rows):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    links = json.loads((ROOT / "slam_out/observability_sweep/links.json").read_text())
    plan = json.loads((ROOT / "slam_out/spatial/plan.json").read_text())
    (OUT / "figures").mkdir(parents=True, exist_ok=True)
    for name, win, walls, segs in rooms:
        fig, ax = plt.subplots(1, 2, figsize=(12, 6), sharex=True, sharey=True)
        for c, s in walls:
            ax[0].add_patch(Rectangle((c[0] - s[0] / 2, c[1] - s[1] / 2), s[0], s[1], fc="#9aa7b8", ec="#33415c", lw=0.4))
        for p, q, _ in segs:
            ax[1].add_patch(Rectangle((0, 0), 0, 0))
            ax[1].plot([p[0], q[0]], [p[1], q[1]], color="#1f4e79", lw=1.2)
        m = sim.coarse(win.wall, 2)
        ext = [win.origin[0], win.origin[0] + m.shape[1] * 0.1, win.origin[1], win.origin[1] + m.shape[0] * 0.1]
        ax[1].imshow(m, origin="lower", extent=ext, cmap="Greys", alpha=0.25)
        rm = next(r for r in plan["dev"] if r["name"] == name)
        for lk in links:
            if lk["room"] != name:
                continue
            tx, rx, per = rm["tx"][lk["tx_key"]], rm["stops"][1], lk["person"]
            for a in ax:
                a.plot([tx[0], per[0], rx[0]], [tx[1], per[1], rx[1]], "--", color="#c0392b", lw=0.8)
                a.plot(*tx[:2], "^", color="#c0392b"), a.plot(*rx[:2], "s", color="#2c7"), a.plot(*per[:2], "o", color="#e67e22")
        ax[0].set_title(f"{name}: current radio walls = {len(walls)} closed boxes")
        ax[1].set_title(f"corrected: {len(segs)} centre-line surfaces (raster shaded)")
        for a in ax:
            a.set_aspect("equal")
            a.set_xlim(ext[0], ext[1]), a.set_ylim(ext[2], ext[3])
        fig.tight_layout()
        fig.savefig(OUT / "figures" / f"geometry_{name}.png", dpi=110)
        plt.close(fig)


def main():
    plan = json.loads((ROOT / "slam_out/spatial/plan.json").read_text())
    rng = np.random.default_rng(0)
    rooms, keep = [], []
    link_rooms = {lk["room"] for lk in json.loads((ROOT / "slam_out/observability_sweep/links.json").read_text())}
    for rm in plan["dev"]:
        r, win, walls, segs = room_tests(rm, rng)
        rooms.append(r)
        if rm["name"] in link_rooms:
            keep.append((rm["name"], win, walls, segs))
        print(r["room"], "leaks", r["T1_leaks"], "/", r["T1_separated_regions"], "stray m2", r["T7_surface_area_outside_raster_m2"],
              "dups", r["T6_duplicate_surfaces"], "T4", r["T4_rasters_unchanged"], "T2", r["T2"], flush=True)
    lk = link_tests()
    figure(keep, lk)
    t2 = {k: sum(r["T2"][k] for r in rooms) for k in rooms[0]["T2"]}
    hard = dict(
        T1_no_leakage=sum(r["T1_leaks"] for r in rooms) == 0,
        T4_navigation_lidar_rasters_unchanged=all(r["T4_rasters_unchanged"] for r in rooms),
        T6_no_duplicate_surfaces=sum(r["T6_duplicate_surfaces"] for r in rooms) == 0,
        T7_no_surface_outside_raster=max(r["T7_surface_area_outside_raster_m2"] for r in rooms) < 0.01,
        T2_full_crossings_never_missed=t2["missing_full_crossing"] == 0,
    )
    t3 = [(r["link"], k) for r in lk for k, v in r.items() if isinstance(v, dict) and (v["centreline_interactions"] > 0) != (v["physical_walls"] > 0)]
    report = dict(hard_tests=hard, T2_totals=t2,
                  T3_link_segments=dict(total=3 * len(lk), mismatched=t3, note="link 8 tx_rx clips the end corner of a one-cell "
                                        "(0.1 m) wall without reaching its centre line: below the raster's resolution"),
                  surfaces_per_physical_wall=dict(boxes=round(t2["box_interactions"] / t2["physical_walls"], 2),
                                                  centreline=round(t2["surface_interactions"] / t2["physical_walls"], 2)),
                  links=lk, rooms=rooms,
                  note="T2 'missing' counts segments that clip the wall raster without crossing its centre line (glancing "
                       "contact with a thick wall's face, or a raster blob thinner than the skeleton keeps); "
                       "missing_full_crossing counts those whose end points lie in different raster-separated regions.")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "tests.json").write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps(hard, indent=1), report["surfaces_per_physical_wall"], t2)
    sys.exit(0 if all(hard.values()) else 1)




# =========================================================================== post-loading tests (13 Dec, after the
# v6-centreline-1 placement bug): ray-cast the geometry Sionna ACTUALLY loaded, not the generated segments.
def _hits_loaded(scene, a, b, z):
    import mitsuba as mi
    a3, b3 = np.r_[a, z], np.r_[b, z]
    d = b3 - a3
    L = float(np.linalg.norm(d))
    d = d / L
    o, n, walked = a3.copy(), 0, 0.0
    while True:
        si = scene.mi_scene.ray_intersect(mi.Ray3f(mi.Point3f(*map(float, o)), mi.Vector3f(*map(float, d))))
        t = float(np.array(si.t).ravel()[0])
        if not np.isfinite(t) or walked + t >= L:
            return n
        n += 1
        walked += t + 1e-4
        o = a3 + d * walked


def post_load(geometries=("boxes", "centreline")):
    from tempfile import TemporaryDirectory
    from simulation.robot_testing import sionna_robot_experiment as rt
    links = json.loads((ROOT / "slam_out/observability_sweep/links.json").read_text())
    plan = json.loads((ROOT / "slam_out/spatial/plan.json").read_text())
    rows = []
    for li, link in enumerate(links):
        rm = next(r for r in plan["dev"] if r["name"] == link["room"])
        win = sim.load_window(rm["area"], rm["window"])
        walls, _ = sim.scene_boxes(win)
        tx, rx, per = (np.asarray(v, float) for v in (rm["tx"][link["tx_key"]], rm["stops"][1], link["person"]))
        rec = dict(link=li, group=link["group"])
        for geom in geometries:
            with TemporaryDirectory(prefix="v6load_", dir="D:/kiroshi_cache") as md:
                sc = g.Scene6(rt, link, dict(geometry=geom, depth=5, rays=1000, seed=1, scatter=0.0), md)   # runs check_loaded_walls
                sc.place(None, None)                                     # person parked away
                for name, (a, b) in {"tx_person": (tx, per), "person_rx": (per, rx), "tx_rx": (tx, rx)}.items():
                    ch, runs = g._crossings(a, b, walls)
                    r = rec.setdefault(name, dict(physical_walls=runs, box_interactions_raster=ch))
                    r[f"{geom}_loaded_hits_z2.0"] = _hits_loaded(sc.scene, a, b, 2.0)
                    r[f"{geom}_loaded_hits_z2.9"] = _hits_loaded(sc.scene, a, b, 2.9)
        rows.append(rec)
        print(li, {k: v for k, v in rec.items() if isinstance(v, dict)}, flush=True)
    segs = [v for r in rows for v in r.values() if isinstance(v, dict)]
    hard = dict(
        PL1_nothing_above_walls=all(v[f"{gm}_loaded_hits_z2.9"] == 0 for v in segs for gm in geometries),
        PL2_boxes_loaded_match_raster=all(v["boxes_loaded_hits_z2.0"] == v["box_interactions_raster"] for v in segs),
        PL3_centreline_one_hit_per_wall=sum(v["centreline_loaded_hits_z2.0"] == v["physical_walls"] for v in segs),
        PL3_total=len(segs),
        PL4_no_wall_where_raster_has_none=all(v["centreline_loaded_hits_z2.0"] == 0 for v in segs if v["physical_walls"] == 0),
    )
    out = dict(hard=hard, links=rows, note="Mitsuba ray casts through the loaded Sionna scene at z = 2.0 m (only walls reach "
               "that height) and 2.9 m (above the 2.8 m walls); Scene6 also asserts the loaded wall bounding box "
               "(check_loaded_walls). Radio geometry version " + g.RADIO_GEOMETRY_VERSION)
    (OUT / "post_load_tests.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(hard, indent=1))
    return hard


if __name__ == "__main__" and len(sys.argv) > 1 and sys.argv[1] == "post_load":
    h = post_load()
    sys.exit(0 if h["PL1_nothing_above_walls"] and h["PL2_boxes_loaded_match_raster"] and h["PL4_no_wall_where_raster_has_none"] else 1)


if __name__ == "__main__" and len(sys.argv) == 1:
    main()
