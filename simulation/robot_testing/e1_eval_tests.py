"""Regression tests for e1_eval (v6, 14 Dec 2026). Synthetic data only - never reads E1 predictions.
    python simulation/robot_testing/e1_eval_tests.py   (exit 1 on any failure)"""
import json
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "simulation/robot_testing")]
import e1_eval as ev  # noqa: E402


def unit_verdicts():
    cases = [  # (acc, improvement, ci_lower, halfwidth) -> expected
        ((0.70, 0.20, 0.10, 0.06), "PASS"),
        ((0.60, 0.05, 0.001, 0.10), "PASS"),               # boundaries: >= 0.60, >= 0.05, > 0, half-width == 0.10 allowed
        ((0.70, 0.20, -0.01, 0.06), "INCONCLUSIVE"),       # point estimates OK, CI includes 0
        ((0.70, 0.20, 0.05, 0.11), "INCONCLUSIVE"),        # wide CI with a good point estimate
        ((0.52, 0.01, -0.10, 0.12), "INCONCLUSIVE"),       # wide CI with a bad point estimate (frozen: wide = inconclusive)
        ((0.59, 0.20, 0.10, 0.06), "FAIL"),                # accuracy below 0.60, narrow
        ((0.70, 0.04, 0.01, 0.03), "FAIL"),                # improvement below 0.05, narrow
        ((0.50, 0.00, -0.05, 0.05), "FAIL"),               # null, narrow
    ]
    bad = [(c, e, ev.verdict(*c)) for c, e in cases if ev.verdict(*c) != e]
    return len(cases), bad


def fake_meta(rng):
    from e1_render import stage1_missions, key
    folds = json.loads((ROOT / "slam_out/v6/e1/folds.json").read_text())
    cl_of = {r: c["cluster"] for c in folds["clusters"] for r in c["rooms"]}
    M = {}
    for src, i, s in stage1_missions():
        occ = s["kind"] != "empty"
        t = [float(rng.uniform(0.8, 2) * (1 if s["label"] == 1 else -1)), float(rng.uniform(1, 4))] if occ else [np.nan, np.nan]
        M[key(src, i, s)] = dict(key=key(src, i, s), source=src, room=s["room"], tx_key=s["tx_key"], kind=s["kind"],
                                 motion=s["motion"], label=s["label"], approach=s["windows"][0]["packets"][0] > 0,
                                 cluster=cl_of[s["room"]], target=t)
    return M


def integration(scenario, rng):
    M = fake_meta(rng)
    keys = np.array(list(M))
    lab = np.array([M[k]["label"] if M[k]["label"] is not None else 0 for k in keys])
    cl = np.array([M[k]["cluster"] for k in keys])
    with tempfile.TemporaryDirectory() as d:
        ev.RES, ev.B = Path(d), 400
        ev.load_meta = lambda: M
        for v in ("main", "map_only", "shuffled_csi", "shuffled_pose"):
            if scenario == "pass" and v == "main":
                side = np.clip(0.5 + 0.25 * (2 * lab - 1) + rng.normal(0, 0.15, len(keys)), 0, 1)
            elif scenario == "wide" and v == "main":     # each cluster entirely right or entirely wrong -> wide CI
                good = {c: rng.random() < 0.6 for c in np.unique(cl)}
                side = np.array([0.9 if (lab[i] == 1) == good[cl[i]] else 0.1 for i in range(len(keys))])
            else:
                side = rng.uniform(0, 1, len(keys))
            heat = rng.dirichlet(np.ones(4096), len(keys)).astype(np.float16)
            pres = rng.random(len(keys))
            folds = json.loads((ROOT / "slam_out/v6/e1/folds.json").read_text())["room_fold"]
            fk = np.array([folds[M[k]["room"]] for k in keys])
            for f in range(5):                                # one file per frozen fold, as training writes them
                ix = fk == f
                np.savez(ev.RES / f"pred_{v}_fold{f}_seed0.npz", keys=keys[ix], heat=heat[ix], side=side[ix], pres=pres[ix])
        ev.main()
        return json.loads((ev.RES / "evaluation.json").read_text())["primary_along_route"]["pooled"]


def main():
    n, bad = unit_verdicts()
    print(f"unit verdict cases: {n}, failures: {bad}")
    rng = np.random.default_rng(3)
    got = {sc: integration(sc, rng) for sc in ("pass", "null", "wide")}
    exp = {"pass": "PASS", "null": "FAIL", "wide": "INCONCLUSIVE"}
    ok_int = all(got[k]["verdict"] == v for k, v in exp.items())
    for k, r in got.items():
        print(f"integration {k}: verdict {r['verdict']} (expected {exp[k]}), acc {r['balanced_accuracy']['main']:.3f}, "
              f"half-width {r['main_minus_' + r['strongest_control']]['halfwidth']:.3f}")
    sys.exit(0 if not bad and ok_int else 1)


if __name__ == "__main__":
    main()
