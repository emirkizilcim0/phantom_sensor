"""Round 2 vs installed multi-person system on exactly the same unseen test runs (6 Dec evening).

    python -m models.compare_mp slam_out/eval_mp_v2_a.json slam_out/eval_mp_v2_b.json

Reads the v1 runs from slam_out/eval_mp.json ("new" = installed multi-person system) and the v2 runs from the
given files (their "new" = round-2 networks); only run keys present in both are compared. Writes
slam_out/compare_mp_v2.json and prints one line per group and condition.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

from models.eval_mp import Tally


def summed(runs, keys, system):
    t = Tally()
    for k in keys:
        r = runs[k]
        for q, v in r["counts"][system].items():
            t.c[q] = t.c.get(q, 0) + v
        t.err_seen += r["errs"][system][0]
        t.err_hidden += r["errs"][system][1]
    return t.summary()


def main():
    v1 = {}                                   # baseline: COMPARE_BASE (comma-separated), default the v1 runs
    for f in os.environ.get("COMPARE_BASE", "slam_out/eval_mp.json").split(","):
        v1.update(json.loads(Path(f).read_text())["runs"])
    v2 = {}
    for f in sys.argv[1:]:
        v2.update(json.loads(Path(f).read_text())["runs"])
    common = sorted(set(v1) & set(v2))
    print(f"{len(common)} runs in both", flush=True)
    groups = {"all": lambda r: True, "single person": lambda r: r["people"] == 1, "2-4 people": lambda r: r["people"] > 1}
    conds = sorted({(v1[k]["cond"], v1[k]["wifi"]) for k in common})
    out = {}
    show = ("found", "false", "count_exact", "people_found", "seen_found", "hidden_found", "precision", "hidden_err")
    for g, pick in groups.items():
        for c, w in conds:
            keys = [k for k in common if pick(v1[k]) and v1[k]["cond"] == c and v1[k]["wifi"] == w]
            if not keys:
                continue
            a, b = summed(v1, keys, "new"), summed(v2, keys, "new")
            out[f"{g}|{c}|{w}"] = dict(v1=a, v2=b, runs=len(keys))
            print(f"{g:14s} {c:17s} {w:6s} " + "  ".join(f"{q} {a[q]}->{b[q]}" for q in show), flush=True)
    Path(os.environ.get("COMPARE_OUT", "slam_out/compare_mp_v2.json")).write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
