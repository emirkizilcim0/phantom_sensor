"""Operator helpers: QC every un-checked attempt; show progress (passed / failed / remaining trials, next trial)."""
import argparse, json
from pathlib import Path

from .common import read_json


def qc_all():
    from .qc import qc
    ap = argparse.ArgumentParser(); ap.add_argument("--study", required=True); ap.add_argument("--room", required=True)
    a = ap.parse_args()
    raw = Path(a.study) / "raw" / a.room
    for att in sorted(raw.glob("T*__a*")):
        if not (Path(a.study) / "qc" / a.room / f"{att.name}.json").is_file():
            r = qc(a.study, a.room, att.name)
            print(f"{att.name}: {'PASS' if r['pass'] else 'FAIL'} {r['problems'][:3]}")


def status():
    ap = argparse.ArgumentParser(); ap.add_argument("--study", required=True); ap.add_argument("--room", required=True)
    a = ap.parse_args()
    s = Path(a.study)
    plan = read_json(s / "rooms" / a.room / "plan.json")
    done, failed = {}, {}
    for att in sorted((s / "raw" / a.room).glob("T*__a*")):
        q = s / "qc" / a.room / f"{att.name}.json"
        tid = att.name.split("__")[0]
        if q.is_file() and read_json(q)["pass"]:
            done.setdefault(tid, att.name)
        elif q.is_file():
            failed.setdefault(tid, []).append(att.name)
    todo = [t for t in plan["trials"] if t["trial"] not in done]
    print(f"{a.room}: {len(done)}/{len(plan['trials'])} trials passed QC; {sum(map(len, failed.values()))} failed attempts")
    if todo:
        t = todo[0]
        print(f"NEXT: {t['trial']} block {t['block']} | {t['kind']} | mark {t['position']} | activity {t['activity']} ({t['posture']}) | "
              f"route {t['route']} | disturbance {t['disturbance']}" + ("  [RETRY: previous attempt failed QC]" if t['trial'] in failed else ""))
