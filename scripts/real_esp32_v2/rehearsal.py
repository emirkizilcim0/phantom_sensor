"""Hardware-free end-to-end rehearsal of the pilot v2 pipeline (CPU; synthetic data; ENGINEERING CHECKS ONLY).

    python scripts/real_esp32_v2/pilot.py rehearsal --root D:/kiroshi_study_v2_rehearsal [--epochs 60]

Two synthetic studies x two rooms (different 'buildings', different mark layouts), rehearsal scale (8 marks x 2 routes x
3 blocks + 6 negatives per room):
  cue    hidden person carries a planted, position-dependent CSI cue (positive control)
  noise  the same modulation with random depth unrelated to position (independent noise-only control)
Faults in cue/R01: T001 0.3 s CSI gap, T002 abort, T003 1.2 s LiDAR gap -> each fails QC and is retried (attempt a02).
Checks: QC of every attempt (parallel), no processed file for failed attempts, stale-file guard, retry grouping (first
passing attempt), input whitelist, deliberately leaking split rejected, metadata-only shortcut test, full evaluation.
"""
import argparse, json, shutil, sys, time
from multiprocessing import Pool
from pathlib import Path
import numpy as np

from .common import write_json, read_json
from . import plan as P

ROOMS = {"R01": dict(building="SYN-B01", marks=[[-2.2, -2.0], [-0.8, -2.2], [0.8, -2.0], [2.2, -2.3], [-2.0, -3.6], [-0.6, -3.8], [0.9, -3.5], [2.3, -3.9]],
                     tx=[3.0, 1.0], seed=2101),
         "R02": dict(building="SYN-B02", marks=[[-2.4, -2.4], [-1.0, -1.9], [0.6, -2.6], [2.0, -1.9], [-1.6, -3.9], [-0.2, -3.3], [1.4, -4.0], [2.5, -3.2]],
                     tx=[-2.5, 1.5], seed=2102)}
FAULTS = {"T001": "csi_gap", "T002": "abort", "T003": "lidar_gap"}


def _synth(job):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from real_esp32_v2 import record as RC, synth as S
    study, room_id, trial, cue, fault, seed = job
    room = read_json(Path(study) / "rooms" / room_id / "room.json")
    w = RC.AttemptWriter(study, room_id, trial["trial"], dict(operator="SYNTH", participant="SYNTH", synthetic=True, cue=cue, fault=fault))
    S.synth_attempt(w, room, trial, cue, np.random.default_rng(seed), fault)
    return w.attempt


def _qc(job):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from real_esp32_v2.qc import qc
    study, room_id, attempt = job
    r = qc(study, room_id, attempt)
    return room_id, attempt, r["pass"], r["problems"][:3]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--root", required=True); ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--procs", type=int, default=6)
    a = ap.parse_args()
    root = Path(a.root)
    if root.exists():
        raise SystemExit(f"{root} exists - rehearsal output is never overwritten; choose a new --root")
    log = dict(started=time.strftime("%Y-%m-%d %H:%M:%S"), steps=[])
    t_all = time.time()
    for cue in ("planted", "none"):
        study = root / ("study_cue" if cue == "planted" else "study_noise")
        jobs = []
        for room_id, spec in ROOMS.items():
            room = dict(room=room_id, building=spec["building"], leg_m=1.2, channel=11, wall_material="plasterboard (synthetic)",
                        tx_route={"TX1": spec["tx"]}, tx_used="TX1", firmware="SYNTHETIC",
                        positions_route={f"P{i + 1}": p for i, p in enumerate(spec["marks"])})
            write_json(study / "rooms" / room_id / "room.json", room)
            plan = P.make_plan(room, spec["seed"], "rehearsal")
            write_json(study / "rooms" / room_id / "plan.json", plan)
            for j, t in enumerate(plan["trials"]):
                fault = FAULTS.get(t["trial"]) if (cue == "planted" and room_id == "R01") else None
                jobs.append((str(study), room_id, t, cue, fault, 1000 * j + (1 if room_id == "R01" else 2)))
        t0 = time.time()
        with Pool(a.procs) as pool:
            attempts = pool.map(_synth, jobs)
            retries = [(s, r, t, c, None, seed + 7) for (s, r, t, c, f, seed) in jobs if f]
            attempts += pool.map(_synth, retries)            # a02 for every faulted trial (numbered after a01 exists)
            log["steps"].append(dict(study=study.name, synthesized=len(attempts), retries=len(retries), seconds=round(time.time() - t0)))
            t0 = time.time()
            qres = pool.map(_qc, [(str(study), j[1], att) for j, att in zip(jobs + retries, attempts)])
        fails = [(rm, att, pr) for rm, att, ok, pr in qres if not ok]
        no_processed = all(not (study / "processed" / rm / f"{att}.npz").is_file() for rm, att, _ in fails)
        log["steps"].append(dict(study=study.name, qc_attempts=len(qres), qc_failed=fails, failed_have_no_processed_file=no_processed,
                                 seconds=round(time.time() - t0)))
        print(study.name, "QC failures:", fails, flush=True)
        # stale-file guard: plant a fake processed file for a failed attempt, re-run QC, it must be removed
        if fails:
            frm, fa = fails[0][0], fails[0][1]
            fake = study / "processed" / frm / f"{fa}.npz"
            fake.write_bytes(b"stale")
            sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
            from real_esp32_v2.qc import qc
            qc(str(study), frm, fa)
            log["steps"].append(dict(study=study.name, stale_guard_removed_fake_processed=not fake.exists()))
        from .dataset import build, INPUT_KEYS
        out = build(str(study), list(ROOMS), "main")
        idx = read_json(out / "index.json")
        sel = {t: idx["rooms"]["R01"]["selected"].get(t) for t in FAULTS}
        keys = set(np.load(out / "inputs.npz").files)
        log["steps"].append(dict(study=study.name, dataset_samples=len(read_json(out / "labels.json")), retry_selection=sel,
                                 input_keys=sorted(keys), input_whitelist_ok=keys == set(INPUT_KEYS)))
        # deliberately leaking split must be rejected
        from .evaluate import check_split, LeakError, run_all
        lab = read_json(out / "labels.json")
        occ = [i for i, l in enumerate(lab) if l["room"] == "R01" and l["kind"] == "occupied"]
        te = [i for i in occ if lab[i]["position"] == "P1"]
        leak_tr = [i for i in occ if lab[i]["position"] != "P1"][:10] + [te[0]]      # one P1 trial leaks into training
        try:
            check_split(lab, leak_tr, [], te[1:], "lopo"); rejected = False
        except LeakError:
            rejected = True
        log["steps"].append(dict(study=study.name, leaking_split_rejected=rejected))
        t0 = time.time()
        res = run_all(str(study), "main", "results", epochs=a.epochs)
        log["steps"].append(dict(study=study.name, evaluation_seconds=round(time.time() - t0), decision=res["decision"]["verdict"],
                                 lopo_full={r: res["lopo"][r]["models"]["full"]["median_m"] for r in ROOMS},
                                 lopo_geomap={r: res["lopo"][r]["models"]["geomap"]["median_m"] for r in ROOMS},
                                 lopo_prior={r: res["lopo"][r]["baselines"]["training_position_prior"]["median_m"] for r in ROOMS},
                                 metadata_only={r: res["metadata_only"][r]["median_m"] for r in ROOMS},
                                 swap_toward={r: res["swap"][r]["fraction_toward_donor"]["estimate"] for r in ROOMS},
                                 swap_shift={r: res["swap"][r]["mean_shift_m"] for r in ROOMS},
                                 transfer={k: v["full"]["median_m"] for k, v in res["transfer"].items()}))
    log["total_seconds"] = round(time.time() - t_all)
    write_json(root / "REHEARSAL_LOG.json", log)
    print(json.dumps(log, indent=1, default=str))


if __name__ == "__main__":
    main()
