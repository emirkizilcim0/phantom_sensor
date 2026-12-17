"""Pilot v2 dataset builder: groups attempts by planned trial, applies the FROZEN selection rule (first chronological
attempt whose latest QC passed), verifies processed files against raw hashes (no stale windows), and writes three
SEPARATE stores:
  dataset/<name>/index.json    attempts, QC status, selection, exclusions (ledger)
  dataset/<name>/labels.json   ground truth + design metadata (labels/audit only; NEVER model input)
  dataset/<name>/inputs.npz    model inputs ONLY (whitelisted keys): CSI amplitude, measured stop poses, causal maps,
                               optional Tx pose (only if --tx-known)
    python -m scripts.real_esp32_v2.dataset --study D:/kiroshi_study_v2 --rooms R01 R02 --name main [--tx-known]
"""
from __future__ import annotations

import argparse, json, time
from pathlib import Path
import numpy as np

from .common import read_json, write_json

INPUT_KEYS = ("sample_id", "amp", "stop_poses", "maps", "tx_route", "tx_known", "room_index")   # room_index: grouping only
FORBIDDEN_IN_INPUTS = ("position", "target", "trial", "block", "activity", "participant", "session", "time", "disturbance", "kind")


def build(study, rooms, name, tx_known=False):
    study = Path(study)
    index, labels, X = dict(created=time.strftime("%Y-%m-%d %H:%M:%S"), rooms={}, tx_known=tx_known), [], dict(amp=[], stop_poses=[], maps=[], tx=[], room=[])
    for ri, room_id in enumerate(rooms):
        plan = read_json(study / "rooms" / room_id / "plan.json")
        room = read_json(study / "rooms" / room_id / "room.json")
        attempts = sorted((study / "raw" / room_id).glob("T*__a*"), key=lambda p: (p.name.split("__")[0], int(p.name.split("__a")[1][:2])))
        rec = dict(selected={}, missing=[], attempts={})
        by_trial = {}
        for a in attempts:
            by_trial.setdefault(a.name.split("__")[0], []).append(a)
        for t in plan["trials"]:
            tid = t["trial"]
            chosen = None
            hist = []
            for a in by_trial.get(tid, []):
                q = study / "qc" / room_id / f"{a.name}.json"
                qres = read_json(q) if q.is_file() else None
                passed = bool(qres and qres["pass"])
                hist.append(dict(attempt=a.name, qc=("missing" if qres is None else "pass" if passed else "fail"),
                                 problems=(qres or {}).get("problems", [])[:3]))
                if passed and chosen is None:
                    p = study / "processed" / room_id / f"{a.name}.npz"
                    if not p.is_file():
                        raise RuntimeError(f"{a.name}: QC pass but processed file missing")
                    z = np.load(p, allow_pickle=False)
                    if str(z["attempt"]) != a.name or json.loads(str(z["raw_sha256"])) != read_json(a / "RAW_SHA256.json"):
                        raise RuntimeError(f"{a.name}: processed file does not match raw evidence (stale)")
                    chosen = (a.name, z)
            rec["attempts"][tid] = hist
            if chosen is None:
                rec["missing"].append(tid); continue
            aname, z = chosen
            rec["selected"][tid] = aname
            amp = np.abs(z["cfr"]).reshape(3, 250, 4, 52).mean(2).astype(np.float16)
            X["amp"].append(amp); X["stop_poses"].append(z["stop_poses_route"]); X["maps"].append(z["maps"])
            X["tx"].append(room["tx_route"].get(room.get("tx_used", "TX1"), [np.nan, np.nan])); X["room"].append(ri)
            tgt = room["positions_route"][t["position"]] if t["kind"] == "occupied" else [np.nan, np.nan]
            labels.append(dict(sample_id=len(labels), room=room_id, building=room["building"], trial=tid, attempt=aname, kind=t["kind"],
                               position=t["position"], target=tgt, activity=t["activity"], route=t["route"], block=t["block"],
                               disturbance=t["disturbance"]))
        index["rooms"][room_id] = rec
    out = study / "dataset" / name
    out.mkdir(parents=True, exist_ok=False)
    inputs = dict(sample_id=np.arange(len(labels)), amp=np.stack(X["amp"]), stop_poses=np.stack(X["stop_poses"]).astype(np.float32),
                  maps=np.stack(X["maps"]), tx_route=np.array(X["tx"], np.float32), tx_known=np.array(tx_known), room_index=np.array(X["room"]))
    assert set(inputs) == set(INPUT_KEYS) and not any(f in k for k in inputs for f in FORBIDDEN_IN_INPUTS)
    np.savez_compressed(out / "inputs.npz", **inputs)
    write_json(out / "labels.json", labels)
    write_json(out / "index.json", index)
    print(f"dataset {name}: {len(labels)} samples; missing trials " + str({r: len(v['missing']) for r, v in index['rooms'].items()}))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--study", required=True); ap.add_argument("--rooms", nargs="+", required=True); ap.add_argument("--name", required=True)
    ap.add_argument("--tx-known", action="store_true")
    a = ap.parse_args()
    build(a.study, a.rooms, a.name, a.tx_known)


if __name__ == "__main__":
    main()
