"""E2 pilots Phase 2 (GPU): render the NEW positions of POSITION_MANIFEST.json at the locked Stage-1 settings
(configuration E unless PILOT_DESIGN_FROZEN's body rule selected G). Resumable; per-mission budget check; never
overwrites. Output: D:/kiroshi_cache/v6_e2p/pos_<cfg>/<pid>.npz (cfr [3, 1000, 52] complex64 + meta).

    python simulation/robot_testing/e2p_render.py E
"""
import json, sys, time
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "simulation/robot_testing")]
import e2p_body as B  # noqa: E402  (ledger helpers)


def main():
    import v6_geometry_audit as g
    from simulation.robot_testing import sionna_robot_experiment as rt
    from e1_missions import motion_track
    from e1_render import check_cfg
    body = sys.argv[1]
    assert body == "E", "only configuration E is implemented for Phase 2 (body rule)"
    cfg = check_cfg(g)                                      # locked Stage-1 settings (asserted)
    M = json.loads((B.OUT / "POSITION_MANIFEST.json").read_text())
    todo = [(ro, p) for ro in M["rooms"] for p in ro["positions"] if p["origin"] == "new"]
    out = Path(f"D:/kiroshi_cache/v6_e2p/pos_E_{g.RADIO_GEOMETRY_VERSION}_r{cfg['rays']}_s1_seg{cfg['seg']}")
    out.mkdir(parents=True, exist_ok=True)
    B.start_ledger(f"phase2 render {body} ({len(todo)} missions)", 60)
    plan = {r["name"]: r for f in ("slam_out/spatial/plan.json", "slam_out/v6/e1/plan_proc.json")
            for r in json.loads((ROOT / f).read_text())["dev"]}
    log = open(B.OUT / "render_phase2.jsonl", "a")
    by_room = {}
    for ro, p in todo:
        by_room.setdefault(ro["room"], (ro, []))[1].append(p)
    for r, (ro, ps) in by_room.items():
        ps = [p for p in ps if not (out / f"{p['pid']}.npz").is_file()]
        if not ps:
            continue
        if B.left() < 60:
            print("BUDGET STOP before room", r, flush=True); break
        room = plan[r]
        tb = time.time()
        with TemporaryDirectory(prefix="e2prend_", dir="D:/kiroshi_cache") as md:
            sc = g.Scene6(rt, dict(room=r, tx_key="robot_side", room_dict=room), cfg, md)
            build = time.time() - tb
            for p in ps:
                if B.left() < 45:
                    print("BUDGET STOP before", p["pid"], flush=True); return
                t0 = time.time()
                n = max(w["packets"][1] for w in ro["windows"]) + 20
                track = motion_track(p["motion"], n, p["seed"])
                cfr = []
                for w in ro["windows"]:
                    a, b = w["packets"]
                    sc.move_receiver(room["stops"][w["stop"]])
                    cfr.append(sc.observe(p["world"], track, 1, k0=a, n=b - a, seg=cfg["seg"])[0])
                cfr = np.stack(cfr).astype(np.complex64)
                meta = dict(pilot="e2_pilots phase2", pid=p["pid"], room=r, position=p, cfg=cfg, version=g.RADIO_GEOMETRY_VERSION,
                            windows=ro["windows"], ray_seed=1)
                np.savez_compressed(out / f"{p['pid']}.npz", cfr=cfr, meta=json.dumps(meta))
                rec = dict(pid=p["pid"], room=r, seconds=round(time.time() - t0, 1), build_s=round(build, 1))
                log.write(json.dumps(rec) + "\n"); log.flush()
                print(rec, f"(left {B.left():.0f} s)", flush=True)
    print("RENDER_DONE", flush=True)


if __name__ == "__main__":
    main()
