"""GPU-A extraction queue (GPU; budget-guarded, resumable, cache-keyed). Priority order (review item 9):
  1. G1 plate (2 rooms): 1.5 x 1.5 m tissue plate, Sionna (GO) contribution vs H4-PO (PO) contribution at stop c
  2. G4 line (1 room): 21 body positions at 5 cm along 1 m (3 reference heights), stop c
  3. G5 convergence (4 rooms, stop c, 8 positions x 3 refs): (1M, seed 2), (2M, seed 1); high-ray reference (4M,
     seed 3) for 2 rooms x 4 positions. (1M, seed 1) comes from the main matrix.
  4. main: every room, stops in priority order (s1, c, s3 | nwC, nwS3, L | e0, e4); per stop one S job (source at
     the receiver, Tx-independent) and one T job per Tx placement; body points in chunks of 12.
     REVISION (16 Dec, after timing in items 1-3, before any analysis): main uses the TORSO reference point only
     (1.10 m; all body parts referenced to it) and all positions at s1/c/s3, the first 16 positions at the other
     stops. The three-reference sensitivity is measured on the G5 subset (8 positions x 3 refs, 4 rooms).
Each job writes D:/kiroshi_cache/v6_next/gpua/<job>.npz atomically with its cache key; existing valid files skip.
A job runs only if the remaining budget exceeds its estimate (0.06 s per point-solve x rays/1M + 1 s; scene builds
8 s); otherwise the queue stops and the progress file records what is missing (-> INCONCLUSIVE parts).

    python simulation/v6next/gpua_extract.py
"""
import json
import os
import sys
import time
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "simulation/robot_testing"), str(ROOT / "simulation/v6next")]
from gpu_budget import Budget, BudgetExceeded  # noqa: E402
import h4po_paths as HP  # noqa: E402

CACHE = Path("D:/kiroshi_cache/v6_next/gpua")
PROG = ROOT / "slam_out/v6_next/gpua/extract_progress.json"
MAN = ROOT / "slam_out/v6_next/04_dataset_design/gpua_manifest.json"
STOP_ORDER = ["s1", "c", "s3", "nwC", "nwS3", "L", "e0", "e4"]
STOP_ORDER_T1 = STOP_ORDER[:3]
CHUNK = 12


def plan_rooms():
    return {r["name"]: r for f in ("slam_out/spatial/plan.json", "slam_out/v6/e1/plan_proc.json")
            for r in json.loads((ROOT / f).read_text())["dev"]}


def est(n_points, rays=1_000_000, solves=1):
    return solves * (np.ceil(n_points / CHUNK) * (0.06 * CHUNK * rays / 1e6 + 1.0))


def save(name, key, meta, arrays):
    f = CACHE / f"{name}.npz"
    tmp = CACHE / f"{name}.tmp.npz"
    np.savez_compressed(tmp, meta=json.dumps(dict(meta, key=key)), **arrays)
    os.replace(tmp, f)


def done(name, key):
    f = CACHE / f"{name}.npz"
    if not f.is_file():
        return False
    try:
        return json.loads(str(np.load(f)["meta"]))["key"] == key
    except Exception:
        return False


def chunk_for(rays):
    """Points per solve: 12 at 1 M rays, fewer at higher ray counts (GPU memory; 4 M x 12 ran out of memory)."""
    return max(1, int(12 * 1_000_000 / rays))


def trace_chunks(tracer, stop_xy, pts, rays, seed, do_src, do_tx=True):
    """Run trace_stop over point chunks; returns merged rows (inc/out per point), rx, geom, txrx."""
    inc, out, res = [], [], {}
    ch = chunk_for(rays)
    for k in range(0, len(pts), ch):
        o = tracer.trace_stop(stop_xy, pts[k:k + ch], rays, seed, do_src=do_src)
        inc += o["inc"]
        out += o.get("out", [])
        res.update(rx=o["rx"], geom=o["geom"], txrx=o["txrx"], cfr_sionna_abs=o["cfr_sionna_abs"])
        if do_src:
            res["src"] = o["src"]
    res["inc"], res["out"] = inc, out
    return res


def arrays_of(r, with_inc=True, with_out=True):
    a = {"rx": r["rx"], "txrx": r["txrx"], "cfr_sionna_abs": r["cfr_sionna_abs"], "geom": json.dumps(r["geom"])}
    if with_inc:
        for q, x in enumerate(r["inc"]):
            a[f"inc/{q}"] = x
    if with_out and r["out"]:
        a["src"] = r["src"]
        for q, x in enumerate(r["out"]):
            a[f"out/{q}"] = x
    return a


def plate_obj(path, centre, normal, size=1.5, z0=0.25):
    """Vertical square plate (two triangles) facing `normal` (xy)."""
    t = np.array([-normal[1], normal[0], 0.0])
    c = np.array([centre[0], centre[1], z0 + size / 2])
    v = [c + sx * t * size / 2 + np.array([0, 0, sz * size / 2]) for sx, sz in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
    path.write_text("".join(f"v {p[0]} {p[1]} {p[2]}\n" for p in v) + "f 1 2 3\nf 1 3 4\n")
    return c


def main():
    CACHE.mkdir(parents=True, exist_ok=True)
    PROG.parent.mkdir(parents=True, exist_ok=True)
    man = json.loads(MAN.read_text())
    rooms = {r["room"]: r for r in man["rooms"]}
    plan = plan_rooms()
    prog = dict(started=time.strftime("%F %T"), done=[], skipped=[], stopped=None, timings=[])
    rays1 = 1_000_000

    def rec(name, t, n):
        prog["done"].append(name)
        prog["timings"].append(dict(job=name, s=round(t, 2), points=n))
        PROG.write_text(json.dumps(prog, indent=1))

    try:
        with Budget("GPU-A extraction queue", 120) as bud:
            import sionna.rt as srt
            # ---------------------------------------------------------------- 1. G1 plate
            for rn in ("proc_01", "dev_21"):
                R = rooms[rn]
                name = f"G1plate_{rn}"
                key = HP.cache_key(kind="G1", room=rn, stop=R["stops"]["c"], pos=R["positions_world"][0], rays=rays1, seed=1)
                if done(name, key):
                    continue
                bud.check(est(3, solves=4) + 8)
                t0 = time.time()
                with TemporaryDirectory(prefix="gpua_", dir="D:/kiroshi_cache") as md:
                    tr = HP.RoomTracer(rn, plan[rn], "robot_side", md)
                    stop = np.asarray(R["stops"]["c"], float)
                    pc = np.asarray(R["positions_world"][0], float)
                    nrm = (stop - pc) / np.linalg.norm(stop - pc)
                    centre = plate_obj(Path(md) / "plate.obj", pc, nrm)
                    ref = np.array([centre])
                    emp = tr.trace_stop(stop, ref, rays1, 1, do_src=True)           # empty: paths to the plate centre
                    mat = srt.RadioMaterial(name="plate_tissue", relative_permittivity=52.7, conductivity=1.74, thickness=0.2)
                    tr.sc.scene.edit(add=[srt.SceneObject(fname=str(Path(md) / "plate.obj"), name="plate", radio_material=mat)])
                    p = HP.solve(tr.sc, rays1, 1)
                    Rn, Tn = list(tr.sc.scene.receivers), list(tr.sc.scene.transmitters)
                    with_plate = HP.rows_of(p, Rn.index("rx"), Tn.index("tx"))
                save(name, key, dict(room=rn, plate_centre=centre.tolist(), plate_normal=nrm.tolist(), size=1.5),
                     dict(empty_txrx=emp["txrx"], plate_txrx=with_plate, inc0=emp["inc"][0], out0=emp["out"][0], rx=emp["rx"]))
                rec(name, time.time() - t0, 1)
            # ---------------------------------------------------------------- 2. G4 line
            rn = "proc_15"
            R = rooms[rn]
            p0 = np.asarray(R["positions_world"][0], float)
            u = np.asarray(R["u"], float)        # plan axis (rounded, |u| = 1 +- 5e-4): the G4 line points are recorded in
            line = [p0 + s * u for s in np.arange(0, 1.0001, 0.05)]   # world coordinates; kept so the cache key is unchanged
            pts = HP.body_points(line)
            name = f"G4line_{rn}"
            key = HP.cache_key(kind="G4", room=rn, stop=R["stops"]["c"], pts=pts, rays=rays1, seed=1)
            if not done(name, key):
                bud.check(est(len(pts), solves=2) + 8)
                t0 = time.time()
                with TemporaryDirectory(prefix="gpua_", dir="D:/kiroshi_cache") as md:
                    tr = HP.RoomTracer(rn, plan[rn], "robot_side", md)
                    r = trace_chunks(tr, np.asarray(R["stops"]["c"], float), pts, rays1, 1, True)
                save(name, key, dict(room=rn, line_world=np.array(line).tolist(), step_m=0.05), arrays_of(r))
                rec(name, time.time() - t0, len(pts))
            # ---------------------------------------------------------------- 3. G5 convergence
            conv = [(rn, rays, seed, 8) for rn in ("proc_01", "proc_15", "dev_21", "dev_00") for rays, seed in ((rays1, 2), (2 * rays1, 1))]
            conv += [(rn, 4 * rays1, 3, 4) for rn in ("proc_01", "dev_21")]
            for rn, rays, seed, npos in conv:
                R = rooms[rn]
                pts = HP.body_points(R["positions_world"][:npos])
                name = f"G5_{rn}_r{rays // 1000}k_s{seed}"
                key = HP.cache_key(kind="G5", room=rn, stop=R["stops"]["c"], pts=pts, rays=rays, seed=seed)
                if done(name, key):
                    continue
                bud.check(est(len(pts), rays, 2) + 8)
                t0 = time.time()
                with TemporaryDirectory(prefix="gpua_", dir="D:/kiroshi_cache") as md:
                    tr = HP.RoomTracer(rn, plan[rn], "robot_side", md)
                    r = trace_chunks(tr, np.asarray(R["stops"]["c"], float), pts, rays, seed, True)
                save(name, key, dict(room=rn, rays=rays, seed=seed, n_positions=npos), arrays_of(r))
                rec(name, time.time() - t0, len(pts))
            # ---------------------------------------------------------------- 4. main matrix
            for tier in (STOP_ORDER_T1, STOP_ORDER[3:6], STOP_ORDER[6:]):
                for rn, R in rooms.items():
                    stops = [s for s in tier if s in R["stops"]]
                    if not stops:
                        continue
                    npos = len(R["positions_world"]) if tier is STOP_ORDER_T1 else min(16, len(R["positions_world"]))
                    pts = np.array([[x, y, HP.REF_Z[1]] for x, y in R["positions_world"][:npos]])   # torso reference only
                    for tk in ("robot_side", "human_side"):
                        todo = []
                        for s in stops:
                            for kind in (("S", "T") if tk == "robot_side" else ("T",)):
                                name = f"{kind}_{rn}_{tk if kind == 'T' else 'src'}_{s}"
                                key = HP.cache_key(kind=kind, room=rn, tx_key=tk if kind == "T" else None, stop=R["stops"][s], pts=pts,
                                                   rays=rays1, seed=1)
                                if not done(name, key):
                                    todo.append((s, kind, name, key))
                        if not todo:
                            continue
                        bud.check(8 + est(len(pts)))
                        with TemporaryDirectory(prefix="gpua_", dir="D:/kiroshi_cache") as md:
                            tr = HP.RoomTracer(rn, plan[rn], tk, md)
                            for s, kind, name, key in todo:
                                bud.check(est(len(pts)))
                                t0 = time.time()
                                stop = np.asarray(R["stops"][s], float)
                                if kind == "S":
                                    r = trace_src_only(tr, stop, pts, rays1, 1)
                                    save(name, key, dict(room=rn, stop=s, kind="S"), r)
                                else:
                                    r = trace_chunks_tx(tr, stop, pts, rays1, 1)
                                    save(name, key, dict(room=rn, stop=s, kind="T", tx_key=tk), r)
                                rec(name, time.time() - t0, len(pts))
    except BudgetExceeded as e:
        prog["stopped"] = str(e)
    prog["finished"] = time.strftime("%F %T")
    PROG.write_text(json.dumps(prog, indent=1))
    print("done", len(prog["done"]), "stopped:", prog["stopped"], flush=True)


def trace_chunks_tx(tracer, stop, pts, rays, seed):
    """T solve only (Tx -> rx + body points), chunked; arrays for saving."""
    srt, scene = tracer.srt, tracer.sc.scene
    rx, geom = tracer.geometry_check(stop)
    a = {"rx": rx, "geom": json.dumps(geom)}
    for k in range(0, len(pts), CHUNK):
        names = [f"pt{q}" for q in range(k, min(k + CHUNK, len(pts)))]
        for n, p in zip(names, pts[k:k + CHUNK]):
            scene.add(srt.Receiver(name=n, position=[float(v) for v in p]))
        try:
            pT = HP.solve(tracer.sc, rays, seed)
            R, T = list(scene.receivers), list(scene.transmitters)
            it = T.index("tx")
            if k == 0:
                a["txrx"] = HP.rows_of(pT, R.index("rx"), it)
            for n in names:
                a[f"inc/{n[2:]}"] = HP.rows_of(pT, R.index(n), it)
        finally:
            for n in names:
                scene.remove(n)
    return a


def trace_src_only(tracer, stop, pts, rays, seed):
    """S solve only (source exactly at the receiver; tx and rx removed), chunked."""
    srt, scene = tracer.srt, tracer.sc.scene
    rx, geom = tracer.geometry_check(stop)
    scene.remove("tx")
    scene.remove("rx")
    scene.add(srt.Transmitter(name="src", position=[float(v) for v in rx]))
    src = HP.device_pos(scene, "src")
    assert np.array_equal(src, rx)
    a = {"rx": rx, "src": src, "geom": json.dumps(geom)}
    try:
        for k in range(0, len(pts), CHUNK):
            names = [f"pt{q}" for q in range(k, min(k + CHUNK, len(pts)))]
            for n, p in zip(names, pts[k:k + CHUNK]):
                scene.add(srt.Receiver(name=n, position=[float(v) for v in p]))
            try:
                pS = HP.solve(tracer.sc, rays, seed)
                R, T = list(scene.receivers), list(scene.transmitters)
                for n in names:
                    a[f"out/{n[2:]}"] = HP.rows_of(pS, R.index(n), T.index("src"))
            finally:
                for n in names:
                    scene.remove(n)
    finally:
        scene.remove("src")
        scene.add(srt.Transmitter(name="tx", position=[float(v) for v in tracer.tx_pos]))
        scene.add(srt.Receiver(name="rx", position=[float(v) for v in rx]))
    return a


if __name__ == "__main__":
    main()
