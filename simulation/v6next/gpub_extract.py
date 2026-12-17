"""GPU-B-lite path extraction (GPU; new ledger GPU_B_LEDGER.jsonl, cumulative cap 110 GPU min incl. training, hard
watchdog, resumable). Frozen design: 04_dataset_design/gpub_frozen.json. Per room: S (source at each stop of its
design, 32 torso points), T at c (Tx -> receiver + points; incoming paths shared by all stops), receiver-only T at
the other stops (empty CFR). Order: test rooms, validation rooms, training rooms (a budget stop shrinks training).
    python simulation/v6next/gpub_extract.py"""
import json, sys, time
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "simulation/robot_testing"), str(ROOT / "simulation/v6next")]
import gpu_budget as GB  # noqa: E402
GB.LEDGER = ROOT / "slam_out/v6_next/GPU_B_LEDGER.jsonl"
GB.HEART = ROOT / "slam_out/v6_next/.gpu_b_heartbeat.json"
GB.CAP_S = 110 * 60.0
import h4po_paths as HP  # noqa: E402
import gpua_extract as GX  # noqa: E402
import gpua_pilot_extract as GPX  # noqa: E402
GB.PHASE_CAP_S = None          # FIX: importing gpua_pilot_extract set the GPU-A corrective cap (2,210.5 s) on GB
GX.CACHE = Path("D:/kiroshi_cache/v6_next/gpub"); GX.CACHE.mkdir(parents=True, exist_ok=True)
FZ = json.loads((ROOT / "slam_out/v6_next/04_dataset_design/gpub_frozen.json").read_text())
ALL = json.loads((ROOT / "slam_out/v6_next/04_dataset_design/gpub_all_rooms.json").read_text())
PROG = ROOT / "slam_out/v6_next/gpub/extract_progress.json"


def main():
    PROG.parent.mkdir(parents=True, exist_ok=True)
    plan = GX.plan_rooms()
    old = json.loads(PROG.read_text()) if PROG.is_file() else {}
    prog = dict(started=time.strftime("%F %T"), done=old.get("done", []), timings=old.get("timings", []), stopped=None,
                room_s=old.get("room_s", {}), previous_stop=old.get("stopped"))
    order = FZ["split"]["test"] + FZ["split"]["val"] + FZ["split"]["train"][:10]       # addendum R2
    try:
        with GB.Budget("GPU-B-lite extraction", 60) as bud:
            bud.watchdog()
            for rn in order:
                meta = FZ["rooms"][rn]; R = ALL[rn]
                pts = np.array([[x, y, HP.REF_Z[1]] for x, y in R["positions_world"][:meta["n_pos"]]])
                jobs = []
                for s in meta["stops"]:
                    jobs.append(("S", s))
                    jobs.append(("T", s) if s == "c" else ("E", s))
                todo = []
                for kind, s in jobs:
                    name = f"{kind}_{rn}_{s}"
                    key = HP.cache_key(kind="gpub_" + kind, room=rn, stop=R["stops"][s], pts=pts if kind != "E" else None, rays=1_000_000, seed=1)
                    if not GX.done(name, key):
                        todo.append((kind, s, name, key))
                if not todo:
                    continue
                bud.check(60)
                t_room = time.time()
                with TemporaryDirectory(prefix="gpub_", dir="D:/kiroshi_cache") as md:
                    tr = HP.RoomTracer(rn, plan[rn], "robot_side", md)
                    for kind, s, name, key in todo:
                        bud.check(30)
                        t0 = time.time()
                        stop = np.asarray(R["stops"][s], float)
                        if kind == "S":
                            GX.save(name, key, dict(room=rn, stop=s, kind="S", n=len(pts)), GX.trace_src_only(tr, stop, pts, 1_000_000, 1))
                        elif kind == "T":
                            GX.save(name, key, dict(room=rn, stop=s, kind="T", n=len(pts)), GX.trace_chunks_tx(tr, stop, pts, 1_000_000, 1))
                        else:
                            GX.save(name, key, dict(room=rn, stop=s, kind="E"), GPX.rx_only(tr, stop, 1_000_000, 1))
                        prog["timings"].append(dict(job=name, s=round(time.time() - t0, 2)))
                prog["done"].append(rn); prog["room_s"] = prog.get("room_s", {}); prog["room_s"][rn] = round(time.time() - t_room, 1)
                PROG.write_text(json.dumps(prog, indent=1))
    except GB.BudgetExceeded as e:
        prog["stopped"] = str(e)
    prog["finished"] = time.strftime("%F %T")
    PROG.write_text(json.dumps(prog, indent=1))
    print("rooms done", len(prog["done"]), "stopped", prog["stopped"], flush=True)


if __name__ == "__main__":
    main()
