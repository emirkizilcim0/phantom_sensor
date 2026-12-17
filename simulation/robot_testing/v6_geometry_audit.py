"""v6 Phase 1 - radio geometry audit (13 Dec 2026). DIAGNOSTIC (offline); rules: slam_out/v6/phase1_geometry_audit/rules.txt.

isolated  Tx and Rx only, plus the wall(s) under test - no floor, no other objects. Walls are 40 m x 20 m so nothing goes
          around them. Cases: A none | B one plane | C one closed box (current, 0.1 m) | C2 box 0.2 m thick | D two planes
          | E two boxes | F one 0.1 m wall split into two face-sharing 0.05 m boxes (raster artefact). Materials ITU
          plasterboard / brick / concrete, slab thickness 0.1 m; incidence 0 / 30 / 60 deg; 2.462 GHz.
room      the 12 frozen development links (slam_out/observability_sweep/links.json): current box walls vs the same walls
          converted to single vertical surfaces on each box's centre line (slab thickness = the box's geometric
          thickness, ends extended by half the thickness so junctions stay closed), depth 5 and 10; person effect vs a
          matched empty render, valid paths, paths touching the person; box-vs-box ray-seed variability as reference.

    python simulation/robot_testing/v6_geometry_audit.py isolated   -> slam_out/v6/phase1_geometry_audit/isolated.json
    python simulation/robot_testing/v6_geometry_audit.py room       -> slam_out/v6/phase1_geometry_audit/room.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "simulation/robot_testing")]
from simulation import s3dis_robot_mission as sim  # noqa: E402

OUT = ROOT / "slam_out/v6/phase1_geometry_audit"
CARRIER = 2.462e9
REFRACTION, SPECULAR, DIFFRACTION = 4, 1, 8


def write_plane_obj(path, width, height):
    """Single vertical surface in the local y-z plane (normal +x), centred at the origin."""
    w, h = width / 2, height / 2
    with open(path, "w") as f:
        for y, z in ((-w, -h), (w, -h), (w, h), (-w, h)):
            f.write(f"v 0 {y} {z}\n")
        f.write("vn 1 0 0\n")
        f.write("f 1//1 2//1 3//1\nf 1//1 3//1 4//1\n")
    return str(Path(path).resolve())


def to_np(x):
    return np.array(x.numpy() if hasattr(x, "numpy") else x)


def path_table(paths):
    a, tau = paths.cir(out_type="numpy", normalize_delays=False)
    if np.asarray(a).size == 0:
        return []
    a = np.asarray(a).reshape(-1, np.asarray(a).shape[-2], np.asarray(a).shape[-1])[0, :, 0] if np.asarray(a).ndim > 2 else np.asarray(a)
    tau = np.asarray(tau).reshape(-1)[:len(a)] if np.asarray(tau).size >= len(a) else np.asarray(tau).reshape(-1)
    inter = to_np(paths.interactions)
    inter = inter.reshape(inter.shape[0], -1)
    valid = to_np(paths.valid).reshape(-1).astype(bool)
    rows = []
    for k in np.flatnonzero(valid):
        types = [int(t) for t in inter[:, k] if int(t) != 0]
        rows.append(dict(n_interactions=len(types), n_refraction=sum(t == REFRACTION for t in types),
                         n_specular=sum(t == SPECULAR for t in types), power_db=round(float(10 * np.log10(np.abs(a[k]) ** 2 + 1e-30)), 2),
                         phase_rad=round(float(np.angle(a[k])), 4), delay_ns=round(float(tau[k] * 1e9), 4) if k < len(tau) else None))
    return rows


def isolated(args):
    from simulation.robot_testing import sionna_robot_experiment as rt
    OUT.mkdir(parents=True, exist_ok=True)
    tx = np.array([0.0, 0.0, 1.2])
    cases = {"A none": [], "B one plane": [("plane", 3.0, 0.0)], "C one box 0.1 m (current)": [("box", 3.0, 0.1)],
             "C2 one box 0.2 m": [("box", 3.0, 0.2)], "D two planes": [("plane", 2.0, 0.0), ("plane", 4.0, 0.0)],
             "E two boxes 0.1 m": [("box", 2.0, 0.1), ("box", 4.0, 0.1)],
             "F one wall as two face-sharing 0.05 m boxes": [("box", 2.975, 0.05), ("box", 3.025, 0.05)]}
    res, t0 = [], perf_counter()
    for material in ("plasterboard", "brick", "concrete"):
        for ang in (0, 30, 60):
            rx = np.array([6.0, 6.0 * np.tan(np.radians(ang)), 1.2])
            for cname, walls in cases.items():
                for rays, seed in ((200000, 1), (1000000, 2)):
                    if rays == 1000000 and not (ang == 0 and cname[0] in "BC"):
                        continue
                    with TemporaryDirectory(prefix="geo_", dir="D:/kiroshi_cache") as md:
                        scene = rt.load_scene()
                        scene.frequency = CARRIER
                        mat = rt.ITURadioMaterial(name="wall_mat", itu_type=material, thickness=0.1)
                        for i, (kind, x, th) in enumerate(walls):
                            mesh = (write_plane_obj(Path(md) / f"p{i}.obj", 40.0, 20.0) if kind == "plane"
                                    else rt.write_box_obj(Path(md) / f"b{i}.obj", (th, 40.0, 20.0)))
                            scene.add(rt.SceneObject(fname=mesh, name=f"w{i}", radio_material=mat, position=[x, 0.0, 1.2]))
                        scene.tx_array = rt.PlanarArray(num_rows=1, num_cols=1, pattern="iso", polarization="V")
                        scene.rx_array = rt.PlanarArray(num_rows=1, num_cols=1, pattern="iso", polarization="V")
                        scene.add(rt.Transmitter(name="tx", position=[float(v) for v in tx]))
                        scene.add(rt.Receiver(name="rx", position=[float(v) for v in rx]))
                        solver = rt.PathSolver(deterministic=True)
                        tab, min_depth = None, None
                        for depth in (1, 2, 3, 4, 6):
                            p = solver(scene=scene, max_depth=depth, samples_per_src=rays, los=True, specular_reflection=True,
                                       diffuse_reflection=False, refraction=True, seed=seed)
                            t = path_table(p)
                            if t and min_depth is None:
                                min_depth = depth
                            tab = t
                    power = float(10 * np.log10(sum(10 ** (r["power_db"] / 10) for r in tab) + 1e-30)) if tab else None
                    direct = min(tab, key=lambda r: r["delay_ns"] or 1e9) if tab else None
                    res.append(dict(material=material, incidence_deg=ang, case=cname, rays=rays, seed=seed, valid_paths=len(tab or []),
                                    total_power_db=None if power is None else round(power, 2), smallest_depth_with_a_path=min_depth,
                                    direct_path=direct, all_paths=tab))
                    print(material, ang, cname, rays, "paths", len(tab or []), "power", res[-1]["total_power_db"], "min depth", min_depth,
                          "direct refr", direct["n_refraction"] if direct else None, flush=True)
    base = {(r["material"], r["incidence_deg"]): r["total_power_db"] for r in res if r["case"] == "A none" and r["rays"] == 200000}
    for r in res:
        b = base[(r["material"], r["incidence_deg"])]
        r["attenuation_db_vs_no_wall"] = None if r["total_power_db"] is None or b is None else round(b - r["total_power_db"], 2)
    (OUT / "isolated.json").write_text(json.dumps(res, indent=1) + "\n")
    print(f"GPU/elapsed {perf_counter() - t0:.0f} s")


def main():
    {"isolated": isolated, "room": room, "geometry": geometry, "regression": regression, "body": body, "convergence": convergence, "motion": motion, "multistop": multistop, "segtest": segtest}[sys.argv[1]](None)


# =========================================================================== room-level comparison (Phase 1.3 / 3.1)
RADIO_GEOMETRY_VERSION = "v6-centreline-2"     # v6-centreline-1 (13 Dec) had the walls displaced: invalid


def check_loaded_walls(scene, segs, height, tol=1e-3):
    """Post-loading check: the wall geometry Sionna actually holds must equal the intended centre-line surfaces
    (bounding box of all wall objects vs the segments' extent, z 0..height). Raises on any mismatch."""
    lo = np.full(3, np.inf)
    hi = np.full(3, -np.inf)
    for name, o in scene.objects.items():
        if name.startswith("walls_"):
            bb = o.mi_mesh.bbox()
            lo, hi = np.minimum(lo, np.array(bb.min)), np.maximum(hi, np.array(bb.max))
    P = np.array([p for s_ in segs for p in (s_[0], s_[1])], float)
    want_lo, want_hi = np.r_[P.min(0), 0.0], np.r_[P.max(0), height]
    if not (np.abs(lo - want_lo).max() < tol and np.abs(hi - want_hi).max() < tol):
        raise RuntimeError(f"loaded radio walls misplaced: bbox {lo}..{hi}, intended {want_lo}..{want_hi}")


class Scene6:
    """observability_sweep_v2.Scene with a radio-wall geometry switch. geometry: "boxes" (current: closed wall boxes,
    slab 0.1 m) | "centreline" (one vertical surface per wall on the raster's centre line, slab 0.1 m - only the
    geometry changes) | "centreline_geomslab" (slab = local raster wall thickness). Floor, furniture, robot, person,
    carrier (2.462 GHz), Tx / Rx positions and the original breathing trajectory are identical."""

    def __init__(self, rt, link, cfg, mesh_dir):
        import observability_sweep_v2 as v2
        if "room_dict" in link:                               # E1 extension rooms (procedural buildings)
            self.room = link["room_dict"]
        else:
            plan = json.loads((ROOT / "slam_out/spatial/plan.json").read_text())
            self.room = next(r for r in plan["dev"] if r["name"] == link["room"])
        self.rt, self.cfg = rt, cfg
        self.win = win = sim.load_window(self.room["area"], self.room["window"])
        walls, furn = sim.scene_boxes(win)
        if cfg["geometry"] == "boxes":
            scene, movers = sim.build_scene(rt, Path(mesh_dir), win, walls, furn, with_human=1, wall_material=self.room["wall_material"])
        else:
            scene, movers = sim.build_scene(rt, Path(mesh_dir), win, [], furn, with_human=1, wall_material=self.room["wall_material"])
            segs = centreline_walls(win)
            groups = {}
            for p, q, th in segs:
                key = 0.1 if cfg["geometry"] == "centreline" else round(min(max(th, 0.1), 0.4), 1)
                groups.setdefault(key, []).append((p, q, th))
            for g, (th, ss) in enumerate(sorted(groups.items())):
                mat = rt.ITURadioMaterial(name=f"wallc_{g}", itu_type=self.room["wall_material"], thickness=float(th))
                mesh = write_segments_obj(Path(mesh_dir) / f"walls_{g}.obj", ss, 2.8)
                # NO position: the mesh is already in world coordinates (13 Dec fix - position=[0,0,0] moved the
                # mesh's bounding-box centre to the origin; that was v6-centreline-1, invalid)
                scene.add(rt.SceneObject(fname=mesh, name=f"walls_{g}", radio_material=mat))
            check_loaded_walls(scene, segs, 2.8)
        self.scene = scene
        scene.frequency = CARRIER
        box, self.zb = movers[sim.human_names(1)[0]]
        if cfg.get("material", "wood") != "wood" or cfg.get("scatter", 0) > 0:
            box.radio_material = v2.material(rt, dict(v2.BASE, **{k: cfg[k] for k in ("material", "scatter") if k in cfg}), "human_mat_v6")
        self.far = win.origin + win.size / 2 + np.array([sim.AWAY, 0.0])
        if cfg.get("body", "box") == "cross":
            # body = two crossing 1.72 m tissue plates with the box's footprint (Phase 2.2); the box is parked away
            from sionna.rt import RadioMaterial
            eps, sig = v2.MATERIALS[cfg.get("material", "tissue_muscle")]
            mat = RadioMaterial(name="human_cross_mat", relative_permittivity=eps, conductivity=sig, thickness=0.24)
            box.position = [float(self.far[0]), float(self.far[1]), self.zb]
            mesh = write_segments_obj(Path(mesh_dir) / "human_cross.obj", ROOM_CROSS_BODY, 1.72)
            cross = rt.SceneObject(fname=mesh, name="human_cross", radio_material=mat,
                                   position=[float(self.far[0]) + 3.0, float(self.far[1]), 0.86])   # centred mesh: position is right
            scene.add(cross)
            self.parts = [(cross, (0.0, 0.0), 0.86)]
            self.human_ids = {int(cross.object_id)}
        else:
            self.parts = [(box, (0.0, 0.0), self.zb)]
            self.human_ids = {int(box.object_id)}
        txy = self.room["tx"][link["tx_key"]]
        scene.add(rt.Transmitter(name="tx", position=[float(txy[0]), float(txy[1]), sim.TX_HEIGHT]))
        c = self.room["stops"][1]
        scene.add(rt.Receiver(name="rx", position=[float(c[0]), float(c[1]), sim.RX_HEIGHT]))
        robot, zr = movers["robot"]
        robot.position = [float(c[0]), float(c[1]), zr]
        self.robot, self.zr = robot, zr
        self.solver = rt.PathSolver(deterministic=True)
        self.freqs = rt.subcarrier_frequencies(sim.SUBCARRIERS, sim.SPACING_HZ)

    def move_receiver(self, xy):
        """Robot (and the Rx on it) to another listening stop."""
        self.scene.get("rx").position = [float(xy[0]), float(xy[1]), sim.RX_HEIGHT]
        self.robot.position = [float(xy[0]), float(xy[1]), self.zr]

    def _v2(self):
        import observability_sweep_v2 as v2
        return v2.Scene

    def place(self, xy, vel):
        return self._v2().place(self, xy, vel)

    def trace(self, steps, seed):
        c = self.cfg
        p = self.solver(scene=self.scene, max_depth=c["depth"], samples_per_src=c["rays"], los=True, specular_reflection=True,
                        diffuse_reflection=c.get("scatter", 0) > 0, refraction=True, diffraction=c.get("diffraction", False),
                        edge_diffraction=c.get("diffraction", False), seed=seed)
        cfr = p.cfr(frequencies=self.freqs, sampling_frequency=100, num_time_steps=steps, out_type="numpy")[0, 0, 0, 0]
        obj = to_np(p.objects)
        valid = to_np(p.valid).reshape(-1).astype(bool)
        obj = obj.reshape(obj.shape[0], -1)[:, :valid.size]
        touch = np.isin(obj, list(self.human_ids)).any(0) & valid
        return cfr, int(valid.sum()), int(touch.sum())

    def observe(self, person, micro, seed, k0=1200, n=200, detail=False, seg=None):
        """n packets from packet k0 of trajectory `micro`, rendered in `seg`-packet segments (default cfg["seg"] or 50 =
        the original 0.5 s); within a segment Sionna extrapolates with the velocity at the segment start."""
        seg = int(seg or self.cfg.get("seg", 50))
        out, paths, touch = [], [], []
        for j in range(0, n, seg):
            k = k0 + j
            if person is None:
                self.place(None, None)
            else:
                self.place(np.asarray(person) + micro[k], (micro[k + 10] - micro[k]) / 0.1)
            c, nv, t = self.trace(min(seg, n - j), seed)
            out.append(c)
            paths.append(nv)
            touch.append(t)
        if detail:
            return np.concatenate(out), paths, touch
        return np.concatenate(out), int(np.median(paths)), int(np.median(touch))


ROOM_CONFIGS = [  # (label, geometry, depth, extra seed renders?, partner renders?)
    ("A boxes d5", "boxes", 5, True, True),
    ("B boxes d10", "boxes", 10, False, True),
    ("C centreline d5", "centreline", 5, True, True),
    ("D centreline d8", "centreline", 8, False, True),
    ("E centreline d10", "centreline", 10, True, True),
]


CANDIDATE_CONFIGS = [  # Phase 3 F / G: physically motivated human / propagation changes on the corrected geometry
    ("F centreline d10 muscle box", "centreline", 10, False, True, dict(material="tissue_muscle")),
    ("G0 centreline d10 wood box + edge diffraction", "centreline", 10, False, True, dict(diffraction=True)),
    ("G centreline d10 muscle cross-plates + edge diffraction", "centreline", 10, True, True,
     dict(material="tissue_muscle", body="cross", diffraction=True)),
]


def room(args):
    """12 frozen links; the original 10 s centre observation (5 x 2 s windows, packets 1200-2200) with the original
    carrier, scenario breathing and partner position. Per config: occupied (seed 1), partner (seed 1), matched empty
    (seed 1); for configs with seed renders also occupied + matched empty with seed 101. Writes room.jsonl."""
    import os
    import observability_sweep_v2 as v2
    from simulation.robot_testing import sionna_robot_experiment as rt
    links = json.loads((ROOT / "slam_out/observability_sweep/links.json").read_text())
    plan = json.loads((ROOT / "slam_out/spatial/plan.json").read_text())
    only = os.environ.get("V6_ONLY")
    n_links = int(os.environ.get("V6_LINKS", "12"))
    budget = float(os.environ.get("V6_BUDGET_MIN", "40")) * 60
    out_path = OUT / os.environ.get("V6_OUT", "room.jsonl")
    done = {(r["link"], r["config"]) for r in map(json.loads, out_path.read_text().splitlines())} if out_path.is_file() else set()
    t_all = perf_counter()
    configs = ROOM_CONFIGS + CANDIDATE_CONFIGS if os.environ.get("V6_CANDIDATES") else ROOM_CONFIGS
    for label, geom, depth, seeds, partner_on, *extra in configs:
        if only and only not in label:
            continue
        for li, link in enumerate(links[:n_links]):
            if (li, label) in done:
                continue
            if perf_counter() - t_all > budget:
                print("BUDGET STOP", label, li, flush=True)
                return
            rm, i, j, e, micro, partner = v2.original(link, plan)
            cfg = dict(dict(geometry=geom, depth=depth, rays=200000, seed=1, scatter=0.0), **(extra[0] if extra else {}))
            t0 = perf_counter()
            with TemporaryDirectory(prefix="v6room_", dir="D:/kiroshi_cache") as md:
                sc = Scene6(rt, link, cfg, md)
                occ, paths, touch = sc.observe(link["person"], micro, 1, n=1000, detail=True)
                t_occ = perf_counter() - t0
                par = sc.observe(partner, micro, 1, n=1000)[0] if partner_on else None
                sc.place(None, None)
                emp, n_emp, _ = sc.trace(1, 1)
                emp = emp[0]
                occ2 = emp2 = None
                if seeds:
                    occ2 = sc.observe(link["person"], micro, 101, n=1000)[0]
                    sc.place(None, None)
                    emp2 = sc.trace(1, 101)[0][0]
            wins = []
            for w in range(5):
                sl = slice(200 * w, 200 * w + 200)
                st = v2.stats(occ[sl], emp, par[sl] if par is not None else occ[sl], occ2[sl] if occ2 is not None else None,
                              np.random.default_rng([li, w]), emp2)
                st.update(paths_touching_person_median=float(np.median(touch[4 * w:4 * w + 4])), valid_paths_median=float(np.median(paths[4 * w:4 * w + 4])))
                wins.append(st)
            rec = dict(link=li, room=link["room"], group=link["group"], config=label, geometry=geom, depth=depth, rays=200000, cfg=cfg,
                       radio_geometry_version="boxes-original" if geom == "boxes" else RADIO_GEOMETRY_VERSION,
                       carrier_hz=CARRIER, windows=wins, valid_paths_empty=n_emp, segments_with_touching_path=int(sum(t > 0 for t in touch)),
                       empty_power_db=round(float(10 * np.log10(np.mean(np.abs(emp) ** 2) + 1e-30)), 2) if np.abs(emp).any() else None,
                       seconds_occupied_10s=round(t_occ, 1), seconds_total=round(perf_counter() - t0, 1))
            with open(out_path, "a") as f:
                f.write(json.dumps(rec) + "\n")
            print(label, li, link["group"][:6], "obs windows", sum(not x["nearly_identical"] for x in wins), "/5 touch segs",
                  rec["segments_with_touching_path"], "/20 empty", rec["empty_power_db"], "dB",
                  "d'", [round(x["left_right_dprime_esp32"], 2) for x in wins], f"({rec['seconds_total']} s)", flush=True)
    print(f"total {perf_counter() - t_all:.0f} s")


# =========================================================================== geometric crossing count (CPU)
def _segment_states(a, b, walls, step=0.005):
    n = max(2, int(np.linalg.norm(b - a) / step))
    pts = a[None] + (b - a)[None] * np.linspace(0, 1, n)[:, None]
    state = np.full(n, -1)
    for k, (c, s) in enumerate(walls):
        inside = (np.abs(pts[:, 0] - c[0]) < s[0] / 2) & (np.abs(pts[:, 1] - c[1]) < s[1] / 2)
        state[inside & (state < 0)] = k
    return state


def _crossings(a, b, walls):
    """Box geometry: surface crossings along the straight segment (a coincident face between two touching boxes counts
    once, as Sionna did in case F) and physical walls (contiguous runs inside any wall box)."""
    st = _segment_states(a, b, walls)
    changes = int((st[1:] != st[:-1]).sum())
    runs = int(((st[1:] >= 0) & (st[:-1] < 0)).sum() + (st[0] >= 0))
    return changes, runs


def _surface_hits(a, b, surfaces):
    hits = 0
    for c, length, along_x, _th in surfaces:
        c = np.asarray(c, float)
        p, q = (c - [length / 2, 0], c + [length / 2, 0]) if along_x else (c - [0, length / 2], c + [0, length / 2])
        d1, d2 = b - a, q - p
        den = d1[0] * d2[1] - d1[1] * d2[0]
        if abs(den) < 1e-12:
            continue
        t = ((p[0] - a[0]) * d2[1] - (p[1] - a[1]) * d2[0]) / den
        u = ((p[0] - a[0]) * d1[1] - (p[1] - a[1]) * d1[0]) / den
        hits += int(0 < t < 1 and 0 <= u <= 1)
    return hits


def geometry(args):
    links = json.loads((ROOT / "slam_out/observability_sweep/links.json").read_text())
    plan = json.loads((ROOT / "slam_out/spatial/plan.json").read_text())
    rows = []
    for li, link in enumerate(links):
        rm = next(r for r in plan["dev"] if r["name"] == link["room"])
        win = sim.load_window(rm["area"], rm["window"])
        walls, _ = sim.scene_boxes(win)
        surf = wall_surfaces(walls)
        tx = np.asarray(rm["tx"][link["tx_key"]], float)
        rx = np.asarray(rm["stops"][1], float)
        per = np.asarray(link["person"], float)
        rec = dict(link=li, group=link["group"], room=link["room"])
        for name, (a, b) in {"tx_person": (tx, per), "person_rx": (per, rx), "tx_rx": (tx, rx)}.items():
            ch, runs = _crossings(a, b, walls)
            rec[name] = dict(physical_walls=runs, box_surface_crossings=ch, single_surface_hits=_surface_hits(a, b, surf))
        rows.append(rec)
        print(li, link["group"][:6], {k: tuple(v.values()) for k, v in rec.items() if isinstance(v, dict)}, flush=True)
    tot = {k: [sum(r[n][k] for r in rows for n in ("tx_person", "person_rx", "tx_rx")) for _ in [0]][0]
           for k in ("physical_walls", "box_surface_crossings", "single_surface_hits")}
    out = dict(note="straight 2D segments; physical walls = contiguous runs of wall raster along the segment; box crossings = "
                    "Sionna-style surface interactions (coincident faces once); single-surface hits = centre-line surfaces from "
                    "wall_surfaces(); diagnostic only", totals=tot, links=rows)
    (OUT / "crossings.json").write_text(json.dumps(out, indent=1) + "\n")
    print("totals", tot)


# =========================================================================== corrected radio walls: centre-line surfaces
def _simplify(pts, tol):
    """Douglas-Peucker on a polyline (keeps the end points, so neighbouring chains stay joined)."""
    pts = np.asarray(pts, float)
    if len(pts) <= 2:
        return pts
    a, b = pts[0], pts[-1]
    d = b - a
    nrm = np.hypot(*d)
    dist = (np.abs(d[0] * (pts[:, 1] - a[1]) - d[1] * (pts[:, 0] - a[0])) / nrm) if nrm > 1e-12 else np.hypot(*(pts - a).T)
    k = int(np.argmax(dist))
    if dist[k] <= tol:
        return np.stack([a, b])
    return np.vstack([_simplify(pts[:k + 1], tol)[:-1], _simplify(pts[k:], tol)])


def centreline_walls(win, res=0.1, tol=0.05):
    """Radio walls for Sionna's single-surface model: the (same) 0.1 m wall raster used by scene_boxes is thinned to its
    centre line (skimage skeletonize), the 8-connected skeleton is turned into chains between junctions / end points,
    each chain simplified (Douglas-Peucker, 5 cm) into straight segments that share their end points (watertight: no
    gaps at bends or junctions), and chain end points are extended along the chain direction to the raster's edge (so
    wall ends and door jambs keep their original extent). Returns [(p, q, thickness_m)] with the local wall thickness
    from the distance transform (used only for the optional geometric slab)."""
    from scipy import ndimage
    from skimage.morphology import skeletonize
    k = int(round(res / win.res))
    m = sim.coarse(win.wall, k)
    sk = skeletonize(m)
    dt = ndimage.distance_transform_edt(m)
    H, W = m.shape
    xy = lambda rc: win.origin + (np.asarray(rc[::-1], float) + 0.5) * res
    nodes = {tuple(rc) for rc in np.argwhere(sk)}
    nb = {}
    for (r, c) in nodes:
        orth = [(r + dr, c + dc) for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)) if (r + dr, c + dc) in nodes]
        diag = []
        for dr, dc in ((1, 1), (1, -1), (-1, 1), (-1, -1)):
            q = (r + dr, c + dc)
            if q in nodes and (r + dr, c) not in nodes and (r, c + dc) not in nodes:   # no triangle with an orthogonal pair
                diag.append(q)
        nb[(r, c)] = orth + diag
    deg = {n: len(v) for n, v in nb.items()}
    segs, seen = [], set()

    def thick(rc):
        return float(max(1.0, 2 * dt[rc] - 1) * res)

    def extend(end, prev):
        """Walk from a chain end, away from its neighbour, while still inside the wall raster."""
        d = np.asarray(end, float) - np.asarray(prev, float)
        d /= np.hypot(*d)
        p = np.asarray(end, float)
        while True:                                           # whole-cell steps (13 Dec fix: half steps + round-half-even
            q = p + d                                         # overshot wall ends by half a cell)
            rq, cq = int(np.floor(q[0] + 0.5)), int(np.floor(q[1] + 0.5))
            if not (0 <= rq < H and 0 <= cq < W and m[rq, cq]):
                break
            p = q
        return p + d * 0.5                                    # to the last raster cell's edge

    for start in nodes:
        if deg[start] == 2:
            continue
        for nxt in nb[start]:
            if (start, nxt) in seen:
                continue
            chain = [start, nxt]
            seen.add((start, nxt)), seen.add((nxt, start))
            while deg[chain[-1]] == 2:
                cand = [q for q in nb[chain[-1]] if q != chain[-2]]
                if not cand or (chain[-1], cand[0]) in seen:
                    break
                seen.add((chain[-1], cand[0])), seen.add((cand[0], chain[-1]))
                chain.append(cand[0])
            pts = [np.asarray(c, float) for c in chain]
            if deg[chain[0]] == 1:
                pts[0] = extend(chain[0], chain[1])
            if deg[chain[-1]] == 1:
                pts[-1] = extend(chain[-1], chain[-2])
            simp = _simplify(np.stack(pts), tol / res)
            th = float(np.median([thick(c) for c in chain]))
            for a, b in zip(simp[:-1], simp[1:]):
                segs.append((xy(a[::-1][::-1]) if False else win.origin + (a[::-1] + 0.5) * res,
                             win.origin + (b[::-1] + 0.5) * res, th))
    for n in nodes:                                           # closed loops (all degree 2) and isolated pixels
        if deg[n] == 0:
            c = win.origin + (np.asarray(n[::-1], float) + 0.5) * res
            h = thick(n) / 2 + res / 2
            segs += [(c - [h, 0], c + [h, 0], thick(n)), (c - [0, h], c + [0, h], thick(n))]
    loop_nodes = [n for n in nodes if deg[n] == 2 and not any((n, q) in seen for q in nb[n])]
    for n in loop_nodes:
        for q in nb[n]:
            if (n, q) not in seen:
                seen.add((n, q)), seen.add((q, n))
                segs.append((win.origin + (np.asarray(n[::-1], float) + 0.5) * res, win.origin + (np.asarray(q[::-1], float) + 0.5) * res, thick(n)))
    return segs


def write_segments_obj(path, segs, height):
    """All segments as vertical quads (0 .. height) in ONE mesh; neighbouring quads share their edge vertices."""
    with open(path, "w") as f:
        k = 0
        for p, q, _ in segs:
            for x, y, z in ((p[0], p[1], 0.0), (q[0], q[1], 0.0), (q[0], q[1], height), (p[0], p[1], height)):
                f.write(f"v {x} {y} {z}\n")
            f.write(f"f {k + 1} {k + 2} {k + 3}\nf {k + 1} {k + 3} {k + 4}\n")
            k += 4
    return str(Path(path).resolve())


def _seg_hits(a, b, segs):
    hits = 0
    for p, q, _ in segs:
        p, q = np.asarray(p), np.asarray(q)
        d1, d2 = b - a, q - p
        den = d1[0] * d2[1] - d1[1] * d2[0]
        if abs(den) < 1e-12:
            continue
        t = ((p[0] - a[0]) * d2[1] - (p[1] - a[1]) * d2[0]) / den
        u = ((p[0] - a[0]) * d1[1] - (p[1] - a[1]) * d1[0]) / den
        hits += int(0 < t < 1 and 0 <= u <= 1)
    return hits


def regression(args):
    """Phase 2.3 automated checks on every development room: random free-space segments; physical walls crossed (runs
    of the wall raster) vs surface hits. Reports missing walls (runs > 0, hits 0 - leakage), spurious walls (runs 0,
    hits > 0) and surfaces per physical wall, for the current boxes and for the corrected centre-line walls."""
    plan = json.loads((ROOT / "slam_out/spatial/plan.json").read_text())
    rng = np.random.default_rng(0)
    rows = []
    for rm in plan["dev"]:
        win = sim.load_window(rm["area"], rm["window"])
        walls, _ = sim.scene_boxes(win)
        segs = centreline_walls(win)
        free = sim.largest_component(sim.plan_grid(win, 0.15))
        cells = np.argwhere(free)
        pts = sim.cell_xy(win, cells[rng.integers(0, len(cells), (300, 2))])
        c = dict(n=0, walls=0, box_cross=0, surf=0, box_missing=0, surf_missing=0, surf_spurious=0, box_spurious=0, surf_double=0)
        for a, b in pts:
            ch, runs = _crossings(a, b, walls)
            h = _seg_hits(a, b, segs)
            c["n"] += 1
            c["walls"] += runs
            c["box_cross"] += ch
            c["surf"] += h
            c["surf_missing"] += int(runs > 0 and h == 0)
            c["surf_spurious"] += int(runs == 0 and h > 0)
            c["surf_double"] += int(h > runs)
        rows.append(dict(room=rm["name"], area=rm["area"], n_segments=len(segs), n_wall_boxes=len(walls), **c))
        print(rows[-1], flush=True)
    tot = {k: sum(r[k] for r in rows) for k in rows[0] if isinstance(rows[0][k], int)}
    (OUT.parent / "phase2_simulator").mkdir(parents=True, exist_ok=True)
    (OUT.parent / "phase2_simulator/regression.json").write_text(json.dumps(dict(totals=tot, rooms=rows), indent=1) + "\n")
    print("totals", tot, "| surfaces per physical wall: boxes", round(tot["box_cross"] / tot["walls"], 2), "centre-line", round(tot["surf"] / tot["walls"], 2))


# =========================================================================== Phase 2.2: the human body in isolation
# body as two crossing vertical plates through its centre (0.24 m deep plate along x, 0.45 m wide plate along y - the
# same footprint as the box), so first-order edge diffraction can reach the shadow behind it
CROSS_BODY = [((-0.12, 0.0), (0.12, 0.0), 0.24), ((0.0, -0.225), (0.0, 0.225), 0.24)]
# rooms: sim.HUMAN is 0.45 m along x and 0.24 m along y
ROOM_CROSS_BODY = [((-0.225, 0.0), (0.225, 0.0), 0.24), ((0.0, -0.12), (0.0, 0.12), 0.24)]
def body(args):
    """Tx (0,0,1.2) and Rx (6,y,1.2) with the person's box (0.45 x 0.24 x 1.72 m, broadside) centred at (3,0); no
    floor or walls. Shadow depth = received power without the body minus with it, for Rx on the body's axis (y = 0)
    and 0.3 / 0.6 m to the side; current wood box vs tissue; diffraction off / on (first order, Sionna 2.2)."""
    from sionna.rt import RadioMaterial
    from simulation.robot_testing import sionna_robot_experiment as rt
    res = []
    mats = {"none": None, "wood slab 0.08 (current)": ("itu", "wood", 0.08), "muscle slab 0.24 (sweep v2)": (52.7, 1.74, 0.24),
            "muscle slab 0.12": (52.7, 1.74, 0.12), "cross plates muscle 0.24": (52.7, 1.74, 0.24),
            "cross plates wood 0.24": ("itu", "wood", 0.24)}
    for y in (0.0, 0.02, 0.1, 0.3, 0.6):
        for mname, m in mats.items():
            for diff in (False, True):
                with TemporaryDirectory(prefix="body_", dir="D:/kiroshi_cache") as md:
                    scene = rt.load_scene()
                    scene.frequency = CARRIER
                    if m is not None:
                        mat = (rt.ITURadioMaterial(name="hm", itu_type=m[1], thickness=m[2]) if m[0] == "itu"
                               else RadioMaterial(name="hm", relative_permittivity=m[0], conductivity=m[1], thickness=m[2]))
                        mesh = (write_segments_obj(Path(md) / "h.obj", CROSS_BODY, 1.72) if "cross" in mname
                                else rt.write_box_obj(Path(md) / "h.obj", (0.24, 0.45, 1.72)))
                        scene.add(rt.SceneObject(fname=mesh, name="human", radio_material=mat, position=[3.0, 0.0, 0.86]))
                    scene.tx_array = rt.PlanarArray(num_rows=1, num_cols=1, pattern="iso", polarization="V")
                    scene.rx_array = rt.PlanarArray(num_rows=1, num_cols=1, pattern="iso", polarization="V")
                    scene.add(rt.Transmitter(name="tx", position=[0.0, 0.0, 1.2]))
                    scene.add(rt.Receiver(name="rx", position=[6.0, y, 1.2]))
                    p = rt.PathSolver(deterministic=True)(scene=scene, max_depth=3, samples_per_src=200000, los=True,
                                                          specular_reflection=True, diffuse_reflection=False, refraction=True,
                                                          diffraction=diff, edge_diffraction=diff, seed=1)
                    tab = path_table(p)
                pw = float(10 * np.log10(sum(10 ** (r["power_db"] / 10) for r in tab) + 1e-30)) if tab else None
                res.append(dict(rx_offset_m=y, body=mname, diffraction=diff, paths=len(tab), power_db=None if pw is None else round(pw, 2),
                                refractions_on_strongest=max(tab, key=lambda r: r["power_db"])["n_refraction"] if tab else None))
    for r in res:
        b = next(x["power_db"] for x in res if x["rx_offset_m"] == r["rx_offset_m"] and x["body"] == "none" and x["diffraction"] == r["diffraction"])
        r["shadow_db"] = None if r["power_db"] is None else round(b - r["power_db"], 2)
        print(r, flush=True)
    (OUT / "body.json").write_text(json.dumps(res, indent=1) + chr(10))


# =========================================================================== Phase 3.3 / 3.4: convergence and motion
def cache_path(directory, kind, label, rays, seed, seg, link):
    """Collision-free cache key (13 Dec fix): kind, configuration id, geometry version, rays, seed, segment length, link."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    cfg_id = label.split()[0]
    return directory / f"{kind}_{cfg_id}_{RADIO_GEOMETRY_VERSION}_r{rays}_s{seed}_seg{seg}_link{li_fmt(link)}.npz"


def li_fmt(link):
    return f"{int(link):02d}"


def micro_parts(n, rng, dt=0.01):
    """Replays sim.micro_motion's random draws (same order) and returns its three parts separately:
    breathing (0.2-0.4 Hz, 0.5-1.5 cm), small shifts (0.5-1.5 Hz, 0.3-1.2 cm), lean (5-12 cm, every 5-15 s),
    each [n, 2], with the same 0.5 s fade. breathing + shifts + lean == sim.micro_motion(n, same rng)."""
    t = np.arange(n) * dt
    parts = {k: np.zeros((n, 2)) for k in ("breathing", "shifts", "lean")}
    for ax in range(2):
        a = rng.uniform(0.005, 0.015)
        parts["breathing"][:, ax] = a * np.sin(2 * np.pi * rng.uniform(0.2, 0.4) * t + rng.uniform(0, 6.3))
        a = rng.uniform(0.003, 0.012)
        parts["shifts"][:, ax] = a * np.sin(2 * np.pi * rng.uniform(0.5, 1.5) * t + rng.uniform(0, 6.3))
        period = rng.uniform(5, 15)
        a = rng.uniform(0.05, 0.12)
        parts["lean"][:, ax] = a * np.sin(2 * np.pi * t / period + rng.uniform(0, 6.3)) ** 3
    ramp = np.minimum(1.0, np.minimum(t, t[-1] - t) / 0.5)
    return {k: v * ramp[:, None] for k, v in parts.items()}


def _cfg_of(label):
    for row in ROOM_CONFIGS + CANDIDATE_CONFIGS:
        if row[0] == label:
            return dict(dict(geometry=row[1], depth=row[2], rays=200000, seed=1, scatter=0.0), **(row[5] if len(row) > 5 else {}))
    raise KeyError(label)


def convergence(args):
    """Rays 200k / 500k / 1M x ray seeds 1 / 101 for one configuration (V6_CONFIG), 12 links, windows 0 and 2
    (packets 1200-1400 and 1600-1800); matched empty per (rays, seed); partner at each (rays, seed=1)."""
    import os
    import observability_sweep_v2 as v2
    from simulation.robot_testing import sionna_robot_experiment as rt
    label = os.environ["V6_CONFIG"]
    links = json.loads((ROOT / "slam_out/observability_sweep/links.json").read_text())
    plan = json.loads((ROOT / "slam_out/spatial/plan.json").read_text())
    out_path = OUT.parent / "phase3_observability" / os.environ.get("V6_OUT", "convergence.jsonl")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    budget = float(os.environ.get("V6_BUDGET_MIN", "20")) * 60
    done = {(r["link"], r["rays"], r["seed"], r["config"]) for r in map(json.loads, out_path.read_text().splitlines())} if out_path.is_file() else set()
    t_all = perf_counter()
    for rays in (200000, 500000, 1000000):
        for seed in (1, 101):
            for li, link in enumerate(links):
                if (li, rays, seed, label) in done:
                    continue
                if perf_counter() - t_all > budget:
                    print("BUDGET STOP", rays, seed, li, flush=True)
                    return
                rm, i, j, e, micro, partner = v2.original(link, plan)
                cfg = dict(_cfg_of(label), rays=rays)
                t0 = perf_counter()
                with TemporaryDirectory(prefix="v6conv_", dir="D:/kiroshi_cache") as md:
                    sc = Scene6(rt, link, cfg, md)
                    wins = []
                    for w, k0 in ((0, 1200), (2, 1600)):
                        occ, paths, touch = sc.observe(link["person"], micro, seed, k0=k0, n=200, detail=True)
                        par = sc.observe(partner, micro, seed, k0=k0, n=200)[0]
                        wins.append((w, occ, par, paths, touch))
                    sc.place(None, None)
                    emp = sc.trace(1, seed)[0][0]
                rec = dict(link=li, group=link["group"], config=label, rays=rays, seed=seed, radio_geometry_version=RADIO_GEOMETRY_VERSION,
                           segment_packets=int(cfg.get("seg", 50)),
                           empty_power_db=round(float(10 * np.log10(np.mean(np.abs(emp) ** 2) + 1e-30)), 3) if np.abs(emp).any() else None,
                           seconds=round(perf_counter() - t0, 1), windows=[])
                for w, occ, par, paths, touch in wins:
                    st = v2.stats(occ, emp, par, None, np.random.default_rng([li, w]))
                    st.update(window=w, paths_touching_person_median=float(np.median(touch)), valid_paths_median=float(np.median(paths)),
                              occ_mean_abs=float(np.abs(occ).mean()), lr_mean_abs_diff=float(np.abs(occ - par).mean()))
                    rec["windows"].append(st)
                np.savez_compressed(cache_path(out_path.parent / "cfr_v2", "conv", label, rays, seed, cfg.get("seg", 50), li), emp=emp,
                                    **{f"occ{w}": o for w, o, _, _, _ in wins}, **{f"par{w}": p for w, _, p, _, _ in wins})
                with open(out_path, "a") as f:
                    f.write(json.dumps(rec) + chr(10))
                print(label[:12], rays, seed, li, "effects", [f"{x['person_effect']:.1e}" for x in rec["windows"]],
                      "d'", [round(x["left_right_dprime_esp32"], 2) for x in rec["windows"]], f"({rec['seconds']} s)", flush=True)


def motion(args):
    """Phase 3.4 on one configuration (V6_CONFIG), 12 links, window 0 (packets 1200-1400): stationary body, breathing
    only, breathing + shifts, original (+ lean), doubled lean, and walking (0.5 m/s for 2 s along x); plus the original
    motion rendered in 10-packet instead of 50-packet segments (segmentation check). Matched empty, seed 1."""
    import os
    import observability_sweep_v2 as v2
    from simulation.robot_testing import sionna_robot_experiment as rt
    label = os.environ["V6_CONFIG"]
    links = json.loads((ROOT / "slam_out/observability_sweep/links.json").read_text())
    plan = json.loads((ROOT / "slam_out/spatial/plan.json").read_text())
    out_path = OUT.parent / "phase3_observability/motion.jsonl"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    done = {(r["link"], r["config"]) for r in map(json.loads, out_path.read_text().splitlines())} if out_path.is_file() else set()
    for li, link in enumerate(links):
        if (li, label) in done:
            continue
        rm, i, j, e, micro, partner = v2.original(link, plan)
        parts = micro_parts(60 * 100, np.random.default_rng([rm["seed"], i, 7]))
        assert np.allclose(parts["breathing"] + parts["shifts"] + parts["lean"], micro, atol=1e-12)
        t = (np.arange(6000) - 1200) * 0.01
        walk = np.zeros((6000, 2))
        walk[:, 0] = np.clip(t, 0, 2.0) * 0.5
        variants = {"stationary": np.zeros_like(micro), "breathing": parts["breathing"],
                    "breathing+shifts": parts["breathing"] + parts["shifts"], "original (+lean)": micro,
                    "doubled lean": parts["breathing"] + parts["shifts"] + 2 * parts["lean"], "walking 0.5 m/s": walk + parts["breathing"]}
        cfg = _cfg_of(label)
        t0 = perf_counter()
        rec = dict(link=li, group=link["group"], config=label, radio_geometry_version=RADIO_GEOMETRY_VERSION, variants={})
        with TemporaryDirectory(prefix="v6mot_", dir="D:/kiroshi_cache") as md:
            sc = Scene6(rt, link, cfg, md)
            sc.place(None, None)
            emp = sc.trace(1, 1)[0][0]
            for vname, mm in variants.items():
                occ, paths, touch = sc.observe(link["person"], mm, 1, k0=1200, n=200, detail=True)
                a = np.abs(occ)
                rec["variants"][vname] = dict(person_effect=float(np.abs(occ - emp[None]).max() / (np.abs(emp).mean() + 1e-12)),
                                              temporal_variation=float(np.median(a.std(0) / (a.mean(0) + 1e-12))),
                                              paths_touching_person_median=float(np.median(touch)))
            # segmentation: 10-packet segments for the original motion
            segs = []
            for k in range(1200, 1400, 10):
                sc.place(np.asarray(link["person"]) + micro[k], (micro[k + 10] - micro[k]) / 0.1)
                segs.append(sc.trace(10, 1)[0])
            fine = np.concatenate(segs)
            coarse = sc.observe(link["person"], micro, 1, k0=1200, n=200)[0]
        def jumps(h, seg):
            d = np.abs(np.diff(h, axis=0)).mean(1) / (np.abs(h).mean() + 1e-12)
            b = np.array([(k + 1) % seg == 0 for k in range(len(d))])
            return float(d[b].mean()), float(d[~b].mean())
        cb, cw = jumps(coarse, 50)
        rec["segmentation"] = dict(coarse_boundary_jump=cb, coarse_within_step=cw, fine10_vs_coarse50_max_rel_diff=float(
            np.abs(fine - coarse).max() / (np.abs(coarse).mean() + 1e-12)), fine_boundary_jump=jumps(fine, 10)[0], fine_within_step=jumps(fine, 10)[1])
        rec["seconds"] = round(perf_counter() - t0, 1)
        with open(out_path, "a") as f:
            f.write(json.dumps(rec) + chr(10))
        print(li, {k: f"{v['person_effect']:.1e}/{v['temporal_variation']:.1e}" for k, v in rec["variants"].items()},
              "seg", {k: f"{v:.1e}" for k, v in rec["segmentation"].items()}, f"({rec['seconds']} s)", flush=True)


def multistop(args):
    """Phase 3.6 on one configuration (V6_CONFIG): 2 s observations (packets from k0) of the matched left / right pair
    at the three listening stops (k0 = 1200 each) and two more at the centre stop at other times (k0 = 1600, 2000) -
    the same layout as spatial_diversity_check.py (stops 0 / 1 / 2 = different positions; centre x 3 = same position).
    Saves the CFRs; statistics in v6_summarize.multistop_summary."""
    import os
    import observability_sweep_v2 as v2
    from simulation.robot_testing import sionna_robot_experiment as rt
    label = os.environ["V6_CONFIG"]
    links = json.loads((ROOT / "slam_out/observability_sweep/links.json").read_text())
    plan = json.loads((ROOT / "slam_out/spatial/plan.json").read_text())
    out_dir = OUT.parent / "phase3_observability/multistop"
    out_dir.mkdir(parents=True, exist_ok=True)
    for li, link in enumerate(links):
        f = out_dir / f"link{li}_{label.split()[0]}.npz"
        if f.is_file():
            continue
        rm, i, j, e, micro, partner = v2.original(link, plan)
        t0 = perf_counter()
        obs = {}
        with TemporaryDirectory(prefix="v6ms_", dir="D:/kiroshi_cache") as md:
            sc = Scene6(rt, link, _cfg_of(label), md)
            for o, (stop, k0) in enumerate(((0, 1200), (1, 1200), (2, 1200), (1, 1600), (1, 2000))):
                sc.move_receiver(rm["stops"][stop])
                obs[f"L{o}"] = sc.observe(link["person"], micro, 1, k0=k0, n=200)[0]
                obs[f"R{o}"] = sc.observe(partner, micro, 1, k0=k0, n=200)[0]
        np.savez_compressed(f, **obs, meta=json.dumps(dict(link=li, group=link["group"], config=label, version=RADIO_GEOMETRY_VERSION,
                                                           observations="0,1,2 = stops 0/1/2 at k0 1200; 3,4 = stop 1 at k0 1600/2000")))
        print("multistop", li, f"({perf_counter() - t0:.1f} s)", flush=True)


def segtest(args):
    """Phase 3.5: render-segment duration. Config V6_CONFIG at V6_RAYS rays, 12 links, 4 s from packet 1200 of the
    original trajectory, occupied only (seed 1), with 50 / 25 / 10-packet segments (0.5 / 0.25 / 0.1 s), and 5-packet
    (0.05 s) on the first V6_REF_LINKS links as a finer reference. CFRs saved with collision-free keys."""
    import os
    import observability_sweep_v2 as v2
    from simulation.robot_testing import sionna_robot_experiment as rt
    label = os.environ["V6_CONFIG"]
    rays = int(os.environ.get("V6_RAYS", "500000"))
    n_ref = int(os.environ.get("V6_REF_LINKS", "4"))
    links = json.loads((ROOT / "slam_out/observability_sweep/links.json").read_text())
    plan = json.loads((ROOT / "slam_out/spatial/plan.json").read_text())
    d = OUT.parent / "phase3_observability/segtest"
    for li, link in enumerate(links):
        rm, i, j, e, micro, partner = v2.original(link, plan)
        cfg = dict(_cfg_of(label), rays=rays)
        with TemporaryDirectory(prefix="v6seg_", dir="D:/kiroshi_cache") as md:
            sc = Scene6(rt, link, cfg, md)
            for seg in ((50, 25, 10, 5) if li < n_ref else (50, 25, 10)):
                f = cache_path(d, "seg", label, rays, 1, seg, li)
                if f.is_file():
                    continue
                t0 = perf_counter()
                occ = sc.observe(link["person"], micro, 1, k0=1200, n=400, seg=seg)[0]
                np.savez_compressed(f, occ=occ, seconds=perf_counter() - t0)
                print("segtest", li, seg, f"{perf_counter() - t0:.1f} s", flush=True)


if __name__ == "__main__":
    main()
