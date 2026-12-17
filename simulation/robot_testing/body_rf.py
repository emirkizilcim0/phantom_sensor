"""Body-candidate RF-0 / RF-1 (approved 15 Dec 2026: 480 GPU s hard cap incl. setup, retries, failures).
Frozen criteria: docs/reports/body_candidates_2026-12-15/CLAUDE_REVIEW.md section 4 (on-axis isolated shadow 5-25 dB and
non-zero paths). Separate folder + ledger: slam_out/v6/body_rf/. Each body runs in its own SUBPROCESS so a CUDA / Dr.Jit
abort is recorded instead of killing the run. No RF-2/RF-3, no data, no training.

    python simulation/robot_testing/body_rf.py drive          # driver (ledger owner)
    python simulation/robot_testing/body_rf.py work <body>    # worker (called by the driver)
"""
import json, os, subprocess, sys, time
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "simulation/robot_testing")]
OUT = ROOT / "slam_out/v6/body_rf"
LEDGER = OUT / "RF_GPU_LEDGER.jsonl"
CAP = 480.0
ORDER = ["E", "G", "S2", "S1", "EMPTY", "Fstar", "SCR"]      # E/G first (handoff), then S2, S1, empties, diagnostics
MUSCLE = (52.7, 1.74)
CARRIER = 2.462e9


def used():
    return sum(json.loads(l)["seconds"] for l in LEDGER.read_text().splitlines() if l.strip()) if LEDGER.is_file() else 0.0


# ======================================================================================= worker
def body_objects(rt, kind, yaw, md, x0=3.0, y0=0.0):
    """Scene objects for one body in the ISOLATED scene, footprint centred at (x0, y0), feet on z = 0 (+2 mm for v2)."""
    from sionna.rt import RadioMaterial
    import v6_geometry_audit as g
    objs = []
    # COMMON YAW CONVENTION (fixed 15 Dec after Codex review): yaw 0 = chest faces +Y = 0.45 m width along X (side-on to
    # the X-axis link); yaw 90 = chest broadside to the link (0.24 m depth along X). Applies to E, F*, G, S1, S2, SCR alike.
    if kind == "E":
        size = (0.45, 0.24, 1.72) if yaw == 0 else (0.24, 0.45, 1.72)
        mat = rt.ITURadioMaterial(name="e_mat", itu_type="wood", thickness=0.08)
        objs.append(rt.SceneObject(fname=str(rt.write_box_obj(Path(md) / "e.obj", size)), name="human_e", radio_material=mat, position=[x0, y0, 0.86]))
    elif kind == "Fstar":
        size = (0.45, 0.24, 1.72) if yaw == 0 else (0.24, 0.45, 1.72)
        mat = RadioMaterial(name="f_mat", relative_permittivity=MUSCLE[0], conductivity=MUSCLE[1], thickness=0.24)
        objs.append(rt.SceneObject(fname=str(rt.write_box_obj(Path(md) / "f.obj", size)), name="human_f", radio_material=mat, position=[x0, y0, 0.86]))
    elif kind == "G":
        segs = g.ROOM_CROSS_BODY if yaw == 0 else g.CROSS_BODY          # 0.45 m plate along X at yaw 0
        mat = RadioMaterial(name="g_mat", relative_permittivity=MUSCLE[0], conductivity=MUSCLE[1], thickness=0.24)
        mesh = g.write_segments_obj(Path(md) / "g.obj", segs, 1.72)
        objs.append(rt.SceneObject(fname=str(mesh), name="human_g", radio_material=mat, position=[x0, y0, 0.86]))
    elif kind in ("S2", "S1", "SCR"):
        from simulation.body_candidate.phantom import export
        k = {"S2": "compact", "S1": "segmented", "SCR": "screen"}[kind]
        spec = export(Path(md) / f"{k}_{yaw}", k, yaw)
        for p in spec["parts"]:
            mat = RadioMaterial(name=f"c_{p['name']}_mat", relative_permittivity=spec["relative_permittivity"],
                                conductivity=spec["conductivity_S_m"], thickness=p["slab_m"])
            c = np.asarray(p["centre_m"], float) + [x0, y0, 0.0]
            objs.append(rt.SceneObject(fname=str(Path(md) / f"{k}_{yaw}" / (p["name"] + ".obj")), name=f"human_{p['name']}",
                                       radio_material=mat, position=c.tolist()))
        assert abs(spec["relative_permittivity"] - MUSCLE[0]) < 1e-6 and abs(spec["conductivity_S_m"] - MUSCLE[1]) < 1e-6, "material differs from G"
    return objs


def trace_iso(rt, scene, rays, seed, diff, ids):
    from v6_geometry_audit import to_np
    t0 = time.time()
    p = rt.PathSolver(deterministic=True)(scene=scene, max_depth=3, samples_per_src=rays, los=True, specular_reflection=True,
                                         diffuse_reflection=False, refraction=True, diffraction=diff, edge_diffraction=diff, seed=seed)
    a, tau = p.cir(out_type="numpy", normalize_delays=False)
    a = np.asarray(a).reshape(-1)
    inter = to_np(p.interactions)
    inter = inter.reshape(inter.shape[0], -1)
    valid = to_np(p.valid).reshape(-1).astype(bool)
    obj = to_np(p.objects); obj = obj.reshape(obj.shape[0], -1)[:, :valid.size]
    k = np.flatnonzero(valid)
    a = a[:valid.size][k] if a.size >= valid.size else a[:len(k)]
    dif = np.array([(inter[:, j] == 8).any() for j in k], bool)
    touch = np.array([np.isin(obj[:, j], list(ids)).any() for j in k], bool) if ids else np.zeros(len(k), bool)
    ninter = np.array([(inter[:, j] != 0).sum() for j in k], int)
    los = ninter == 0
    coh = float(np.abs(a.sum()) ** 2) if len(a) else 0.0
    inc = float((np.abs(a) ** 2).sum()) if len(a) else 0.0
    bt = touch & ~los                                      # paths that interact with the body (LoS can never touch it)
    db = lambda x: None if x <= 0 else round(10 * np.log10(x), 3)
    return dict(paths=int(len(k)), los_paths=int(los.sum()), diffracted_paths=int(dif.sum()), touching_paths=int(touch.sum()),
                diffracted_touching=int((dif & touch).sum()), coherent_db=db(coh), power_sum_db=db(inc),
                body_path_power_sum_db=db(float((np.abs(a[bt]) ** 2).sum()) if bt.any() else 0.0),
                body_path_coherent_db=db(float(np.abs(a[bt].sum()) ** 2) if bt.any() else 0.0),
                non_body_power_sum_db=db(float((np.abs(a[~bt]) ** 2).sum()) if (~bt).any() else 0.0),
                seconds=round(time.time() - t0, 3))


def work(kind):
    from simulation.robot_testing import sionna_robot_experiment as rt
    log = open(OUT / f"rf_{kind}.jsonl", "a")
    emit = lambda rec: (log.write(json.dumps(rec) + "\n"), log.flush(), print(rec, flush=True))
    yaws = (0, 90)
    # ---------------- RF-0 + RF-1 isolated (Phase 2.2 geometry: Tx (0,0,1.2), Rx (6,y,1.2), body mid-link)
    for yaw in yaws if kind != "EMPTY" else (0,):
        with TemporaryDirectory(prefix="bodyrf_", dir="D:/kiroshi_cache") as md:
            t0 = time.time()
            try:
                scene = rt.load_scene()
                scene.frequency = CARRIER
                objs = [] if kind == "EMPTY" else body_objects(rt, kind, yaw, md)
                for o in objs:
                    scene.add(o)
                scene.tx_array = rt.PlanarArray(num_rows=1, num_cols=1, pattern="iso", polarization="V")
                scene.rx_array = rt.PlanarArray(num_rows=1, num_cols=1, pattern="iso", polarization="V")
                scene.add(rt.Transmitter(name="tx", position=[0.0, 0.0, 1.2]))
                scene.add(rt.Receiver(name="rx", position=[6.0, 0.0, 1.2]))
                ids = {int(o.object_id) for o in objs}
                names = sorted(scene.objects.keys())
                emit(dict(stage="RF-0", setting="isolated build", body=kind, yaw=yaw, ok=True, objects=names, n_body_objects=len(objs),
                          build_s=round(time.time() - t0, 2)))
            except Exception as exc:
                emit(dict(stage="RF-0", setting="isolated build", body=kind, yaw=yaw, ok=False, error=repr(exc)[:400])); continue
            cases = [(1000000, 1, y) for y in (0.0, 0.1, 0.3, 0.6)] + [(4000000, 1, 0.0), (4000000, 101, 0.0)]
            for diff in (False, True):
                for rays, seed, y in cases:
                    scene.get("tx").position = [0.0, 0.0, 1.2]
                    scene.get("rx").position = [6.0, float(y), 1.2]
                    try:
                        r = trace_iso(rt, scene, rays, seed, diff, ids)
                        ok = True
                    except Exception as exc:
                        r, ok = dict(error=repr(exc)[:400]), False
                    emit(dict(stage="RF-1", setting="through", body=kind, yaw=yaw, diffraction=diff, rays=rays, seed=seed, rx_offset_m=y, ok=ok, **r))
                # bistatic reflection case: Tx and Rx on the same side, 30 degrees apart, 3 m from the body
                a = np.radians(15)
                scene.get("tx").position = [float(3.0 - 3 * np.cos(a)), float(3 * np.sin(a)), 1.2]     # python floats (run-1 bug)
                scene.get("rx").position = [float(3.0 - 3 * np.cos(a)), float(-3 * np.sin(a)), 1.2]
                try:
                    r = trace_iso(rt, scene, 1000000, 1, diff, ids); ok = True
                except Exception as exc:
                    r, ok = dict(error=repr(exc)[:400]), False
                emit(dict(stage="RF-1", setting="bistatic reflection", body=kind, yaw=yaw, diffraction=diff, rays=1000000, seed=1, ok=ok, **r))
    # ---------------- RF-0 in one development room (fresh Scene6 per setting; identical motion track)
    room_case = json.loads((OUT / "room_case.json").read_text())
    import v6_geometry_audit as g
    from e1_render import check_cfg
    from e1_missions import motion_track
    plan = {r["name"]: r for f in ("slam_out/spatial/plan.json", "slam_out/v6/e1/plan_proc.json") for r in json.loads((ROOT / f).read_text())["dev"]}
    room = plan[room_case["room"]]
    track = motion_track(room_case["motion"], room_case["n"], room_case["seed"])
    for diff in (False, True):
        with TemporaryDirectory(prefix="bodyrf_room_", dir="D:/kiroshi_cache") as md:
            t0 = time.time()
            try:
                cfg = dict(check_cfg(g), diffraction=diff)
                if kind == "G":
                    cfg.update(body="cross", material="tissue_muscle")
                if kind == "Fstar":
                    cfg.update(material="tissue_muscle")
                sc = g.Scene6(rt, dict(room=room_case["room"], tx_key="robot_side", room_dict=room), cfg, md)
                if kind == "G":                                   # Scene6 parks the original box 200 m away: remove it
                    parked = sc.scene.get("human")
                    if parked is not None:
                        sc.scene.edit(remove=[parked])
                    assert "human" not in sc.scene.objects, "parked box still present"
                sc.move_receiver(room["stops"][room_case["stop"]])
                k0, n = room_case["k0"], 30
                if kind in ("E", "G", "Fstar"):
                    h, paths, touch = sc.observe(room_case["world"], track, 1, k0=k0, n=n, seg=10, detail=True)
                else:
                    from simulation.body_candidate.scene_adapter import DiagnosticBody
                    k = {"S2": "compact", "S1": "segmented", "SCR": "screen", "EMPTY": "empty"}[kind]
                    body = DiagnosticBody(sc, Path(md) / "adapter", k, room_case["yaw"])
                    shift = np.zeros_like(track) if kind == "EMPTY" else track
                    h, paths, touch = body.observe(room_case["world"], shift, 1, k0, n, None)
                objs = sorted(sc.scene.objects.keys())
                emit(dict(stage="RF-0", setting="room", body=kind, diffraction=diff, ok=bool(np.isfinite(h).all()), shape=list(h.shape),
                          paths_per_trace=list(map(int, paths)), touching_per_trace=list(map(int, touch)),
                          power_db=round(float(10 * np.log10(np.mean(np.abs(h) ** 2) + 1e-30)), 3),
                          human_objects=[o for o in objs if o.startswith(("human", "candidate"))], seconds=round(time.time() - t0, 2)))
                np.savez_compressed(OUT / f"room_{kind}_diff{int(diff)}.npz", cfr=h)
            except Exception as exc:
                emit(dict(stage="RF-0", setting="room", body=kind, diffraction=diff, ok=False, error=repr(exc)[:600], seconds=round(time.time() - t0, 2)))


# ======================================================================================= driver
def drive():
    OUT.mkdir(parents=True, exist_ok=True)
    if used() >= CAP:
        raise SystemExit("RF cap reached")
    # one clear development position for the room test: not flagged for E or any candidate (Codex audit, reproduced)
    cl = json.loads((ROOT / "slam_out/v6/e2_pilots/clearance_reproduced_codex_script.json").read_text())
    flagged = set(cl["E_intersections"]) | {p for v in cl["possible_collisions"].values() for p in v}
    M = json.loads((ROOT / "slam_out/v6/e2_pilots/POSITION_MANIFEST.json").read_text())
    ro, p = next((ro, p) for ro in M["rooms"] for p in ro["positions"] if p["pid"] not in flagged)
    w = ro["windows"][1]
    (OUT / "room_case.json").write_text(json.dumps(dict(room=ro["room"], pid=p["pid"], world=p["world"], motion=p["motion"], seed=p["seed"],
                                                        n=max(x["packets"][1] for x in ro["windows"]) + 20, stop=w["stop"], k0=w["packets"][0],
                                                        yaw=0.0, note="first manifest position not flagged by any clearance check")))
    t_start = time.time()
    status = {}
    try:
        for kind in ORDER:
            left = CAP - used() - (time.time() - t_start)
            if left < 25:
                status[kind] = "UNTESTED (budget)"; continue
            t0 = time.time()
            try:
                r = subprocess.run([sys.executable, "-u", __file__, "work", kind], cwd=ROOT, timeout=max(20, min(left - 5, 150)),
                                   capture_output=True, text=True)
                status[kind] = f"exit {r.returncode}"
                (OUT / f"stderr_{kind}.txt").write_text(r.stderr[-20000:])
            except subprocess.TimeoutExpired:
                status[kind] = "TIMEOUT (killed; partial results kept)"
            status[kind] += f" ({time.time() - t0:.0f} s)"
            print(kind, status[kind], flush=True)
    finally:
        with open(LEDGER, "a") as f:
            f.write(json.dumps(dict(kind="process", tag="RF-0/RF-1 driver (children included)", start=time.strftime("%F %T", time.localtime(t_start)),
                                    seconds=round(time.time() - t_start, 1), status=status)) + "\n")
    (OUT / "driver_status.json").write_text(json.dumps(status, indent=1))


if __name__ == "__main__":
    {"drive": lambda: drive(), "work": lambda: work(sys.argv[2])}[sys.argv[1]]()
