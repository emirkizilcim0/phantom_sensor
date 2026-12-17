"""transfer_02 path extraction (GPU). Ledger slam_out/v6_next/transfer_02/gpu.jsonl: total cap 65 min; this phase is
capped at 20 GPU min cumulative (phase B used 0 s). Per room: S at every stop used by any route, T (Tx -> receiver +
torso points) at c, receiver-only T at the other stops. Fresh process per call (Dr.Jit memory degrades over time).
    python simulation/v6next/t2_extract.py"""
import json, sys, time
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "simulation"), str(ROOT / "simulation/robot_testing"), str(ROOT / "simulation/v6next")]
import gpu_budget as GB  # noqa: E402
import h4po_paths as HP  # noqa: E402
import gpua_extract as GX  # noqa: E402
import gpua_pilot_extract as GPX  # noqa: E402
import gpua_plan as GP  # noqa: E402
import t2_plan as T2  # noqa: E402
GB.LEDGER = T2.OUT / "gpu.jsonl"; GB.HEART = T2.OUT / ".heartbeat.json"; GB.CAP_S = 65 * 60.0; GB.PHASE_CAP_S = 35 * 60.0  # D1: phase B unused 15 min moved to extraction
GX.CACHE = T2.CACHE / "paths"; GX.CACHE.mkdir(parents=True, exist_ok=True)
assert GB.CAP_S == 3900 and GB.PHASE_CAP_S == 2100 and GB.LEDGER.parent.name == "transfer_02"


def plans():
    p = GP.load_rooms()
    new = {}
    f = T2.OUT / "plan_new.json"
    if f.is_file():
        new = json.loads(f.read_text())
    else:
        for n in T2.NEW:
            r = T2.plan_new_room(n)
            if r:
                new[r["name"]] = r
        f.write_text(json.dumps(new, indent=1))
    p.update(new)
    return p


def main():
    man = json.loads((T2.OUT / "manifest.json").read_text())
    plan = plans()
    for rn, R in man["rooms"].items():               # deterministic re-plan must reproduce the manifest stops
        assert np.allclose(plan[rn]["stops"][1], R["stops_world"]["c"]), rn
    order = [r for r in man["rooms"] if man["rooms"][r]["part"] == "test"] + [r for r in man["rooms"] if man["rooms"][r]["part"] == "val"] + \
            [r for r in man["rooms"] if man["rooms"][r]["part"] == "train"]
    prog = T2.OUT / "extract_progress.json"
    done = json.loads(prog.read_text()) if prog.is_file() else {}
    with GB.Budget("transfer_02 extraction", 60) as bud:
        bud.watchdog()
        todo = [r for r in order if r not in done]
        print("remaining", len(todo), flush=True)
        for rn in todo:
            R = man["rooms"][rn]
            pts = np.array([[x, y, HP.REF_Z[1]] for x, y in R["positions_world"]])
            stops = sorted({s for r in R["routes"].values() for s in r["stops"]})
            bud.check(40)
            t0 = time.time()
            with TemporaryDirectory(prefix="t2_", dir="D:/kiroshi_cache") as md:
                tr = HP.RoomTracer(rn, plan[rn], "robot_side", md)
                for s in stops:
                    stop = np.asarray(R["stops_world"][s], float)
                    GX.save(f"S_{rn}_{s}", "t2", dict(room=rn, stop=s, kind="S"), GX.trace_src_only(tr, stop, pts, 1_000_000, 1))
                    if s == "c":
                        GX.save(f"T_{rn}_c", "t2", dict(room=rn, stop=s, kind="T"), GX.trace_chunks_tx(tr, stop, pts, 1_000_000, 1))
                    else:
                        GX.save(f"E_{rn}_{s}", "t2", dict(room=rn, stop=s, kind="E"), GPX.rx_only(tr, stop, 1_000_000, 1))
            done[rn] = round(time.time() - t0, 1)
            prog.write_text(json.dumps(done, indent=1))
            print(rn, done[rn], "s left", round(bud.left()), flush=True)
            if "--one" in sys.argv:
                break


if __name__ == "__main__":
    main()
