"""GPU-A debug 1 (budget-guarded): free-space raw coefficient vs geometry; solve memory/timing vs number of points."""
import json, sys, time
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "simulation/robot_testing"), str(ROOT / "simulation/v6next")]
from gpu_budget import Budget
import gpua_preflight as PF, h4po_paths as HP, h4po_dataset as D
out = {}
with Budget("debug1 free-space coefficient + chunk timing", 150) as b:
    ft = PF.FreeSpaceTracer([2.5, 2.0, 1.3], [0, 3, 0.8])
    import sionna.rt as srt
    pt = np.array([0.0, 0.0, 1.10])
    ft.sc.scene.add(srt.Receiver(name="pt", position=[float(v) for v in pt]))
    p = HP.solve(ft.sc, 1_000_000, 1)
    R, T = list(ft.sc.scene.receivers), list(ft.sc.scene.transmitters)
    for nm, dst in (("pt", pt), ("rx", np.array([0, 3, 0.8]))):
        r = HP.rows_of(p, R.index(nm), T.index("tx"))
        d = np.linalg.norm(dst - np.array([2.5, 2.0, 1.3]))
        out[nm] = dict(n=len(r), a=[complex(r[0, 0], r[0, 1]).real, r[0, 1]], friis=D.H.LAM / (4 * np.pi * d), tau_c=r[0, 2] * D.C0, d=d,
                       k=r[0, 3:6].tolist(), k_geo=((dst - np.array([2.5, 2.0, 1.3])) / d).tolist())
    print(json.dumps(out, indent=1), flush=True)
    man = json.loads((ROOT / "slam_out/v6_next/04_dataset_design/gpua_manifest.json").read_text())
    room = next(r for r in man["rooms"] if r["room"] == "proc_01")
    plan = {r["name"]: r for f in ("slam_out/spatial/plan.json", "slam_out/v6/e1/plan_proc.json") for r in json.loads((ROOT / f).read_text())["dev"]}
    with TemporaryDirectory(prefix="gpua_dbg_", dir="D:/kiroshi_cache") as md:
        rt_ = HP.RoomTracer("proc_01", plan["proc_01"], "robot_side", md)
        pts = HP.body_points(room["positions_world"])
        for n in (3, 12, 24):
            b.check(40)
            t0 = time.time()
            o = rt_.trace_stop(np.asarray(room["stops"]["c"], float), pts[:n], 1_000_000, 1, do_src=True)
            out[f"points{n}"] = dict(s=round(time.time() - t0, 2), inc=[len(x) for x in o["inc"]][:6], out=[len(x) for x in o["out"]][:6])
            print(n, out[f"points{n}"], flush=True)
(ROOT / "slam_out/v6_next/gpua/debug1.json").write_text(json.dumps(out, indent=1, default=str))
