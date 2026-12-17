"""GPU-A corrective experiment extraction (Phases 1-2). Frozen design: slam_out/v6_next/GPU_A_PILOT_FROZEN.md.
Cumulative phase cap 2,210.5 GPU s (710.5 used before + 1,500 approved), hard watchdog, resumable, atomic writes.
Conservative per-job estimates from observed timings: 17 s per 12-point chunk-solve at 1 M rays; receiver-only 6 s.

    python simulation/v6next/gpua_pilot_extract.py
"""
import json
import sys
import time
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "simulation/robot_testing"), str(ROOT / "simulation/v6next")]
import gpu_budget as GB  # noqa: E402
import h4po_paths as HP  # noqa: E402
import gpua_extract as GX  # noqa: E402

GB.PHASE_CAP_S = 710.5 + 1500.0
PIL = json.loads((ROOT / "slam_out/v6_next/04_dataset_design/pilot_frozen.json").read_text())
MAN = {r["room"]: r for r in json.loads(GX.MAN.read_text())["rooms"]}
PROG = ROOT / "slam_out/v6_next/gpua/pilot_progress.json"
CH = 17.0


def est_pts(n, rays=1_000_000, solves=1):
    return solves * np.ceil(n / GX.chunk_for(rays)) * CH * rays / 1e6 + 2


def rx_only(tracer, stop, rays, seed):
    rx, geom = tracer.geometry_check(stop)
    p = HP.solve(tracer.sc, rays, seed)
    R, T = list(tracer.sc.scene.receivers), list(tracer.sc.scene.transmitters)
    return {"rx": rx, "geom": json.dumps(geom), "txrx": HP.rows_of(p, R.index("rx"), T.index("tx"))}


def main():
    plan = GX.plan_rooms()
    prog = dict(started=time.strftime("%F %T"), done=[], timings=[], stopped=None)

    def rec(name, t, n):
        prog["done"].append(name); prog["timings"].append(dict(job=name, s=round(t, 2), points=n))
        PROG.write_text(json.dumps(prog, indent=1))
    jobs = []                                    # (priority, room, kind, stop, name, npts)
    for rn in ("proc_01", "proc_15", "dev_00"):
        jobs.append(("G5", rn, "G5", "c", f"G5_{rn}_r1000k_s1", 24))
    for rn in PIL["positions"]:
        need = sorted({s for d in PIL["designs"][rn] for s in MAN[rn]["designs"][d]["stops"]}, key=GX.STOP_ORDER.index)
        for s in need:
            if rn == "dev_21" and s in ("s1", "c", "s3"):
                continue                         # existing 32-position caches are reused
            jobs.append(("core" if s in ("s1", "c", "s3") else "extra", rn, "S", s, f"PS_{rn}_{s}", 16))
            if s == "c":
                jobs.append(("core", rn, "T", s, f"PT_{rn}_c", 16))
            else:
                jobs.append(("core" if s in ("s1", "s3") else "extra", rn, "E", s, f"PE_{rn}_{s}", 0))
    jobs.append(("check", "proc_15", "T", "s1", "PT_proc_15_s1", 16))
    order = {"G5": 0, "core": 1, "extra": 2, "check": 3}
    jobs.sort(key=lambda j: order[j[0]])
    try:
        with GB.Budget("GPU-A corrective (G5 + pilot)", 60) as bud:
            bud.watchdog()
            cur = None
            md_ctx = None
            for pri, rn, kind, s, name, npts in jobs:
                R = MAN[rn]
                if kind == "G5":
                    pts = HP.body_points(R["positions_world"][:8])
                    key = HP.cache_key(kind="G5", room=rn, stop=R["stops"]["c"], pts=pts, rays=1_000_000, seed=1)
                else:
                    pts = np.array([[x, y, HP.REF_Z[1]] for x, y in PIL["positions_world"][rn]]) if npts else np.zeros((0, 3))
                    key = HP.cache_key(kind="pilot_" + kind, room=rn, stop=R["stops"][s], pts=pts, rays=1_000_000, seed=1)
                if GX.done(name, key):
                    continue
                e = est_pts(len(pts), solves=1) if len(pts) else 6.0
                if kind == "G5":
                    e = est_pts(len(pts), solves=2)
                bud.check(e + (12 if cur != rn else 0))
                if cur != rn:
                    if md_ctx:
                        md_ctx.cleanup()
                    md_ctx = TemporaryDirectory(prefix="gpua_p_", dir="D:/kiroshi_cache")
                    tr = HP.RoomTracer(rn, plan[rn], "robot_side", md_ctx.name)
                    cur = rn
                t0 = time.time()
                stop = np.asarray(R["stops"][s], float)
                if kind == "G5":
                    r = GX.trace_chunks(tr, stop, pts, 1_000_000, 1, True)
                    GX.save(name, key, dict(room=rn, rays=1_000_000, seed=1, n_positions=8), GX.arrays_of(r))
                elif kind == "S":
                    GX.save(name, key, dict(room=rn, stop=s, kind="S", n=len(pts)), GX.trace_src_only(tr, stop, pts, 1_000_000, 1))
                elif kind == "T":
                    GX.save(name, key, dict(room=rn, stop=s, kind="T", n=len(pts)), GX.trace_chunks_tx(tr, stop, pts, 1_000_000, 1))
                else:
                    GX.save(name, key, dict(room=rn, stop=s, kind="E"), rx_only(tr, stop, 1_000_000, 1))
                rec(name, time.time() - t0, len(pts))
            if md_ctx:
                md_ctx.cleanup()
    except GB.BudgetExceeded as ex:
        prog["stopped"] = str(ex)
    prog["finished"] = time.strftime("%F %T")
    PROG.write_text(json.dumps(prog, indent=1))
    print("done", len(prog["done"]), "of", len(jobs), "stopped:", prog["stopped"], flush=True)


if __name__ == "__main__":
    main()
