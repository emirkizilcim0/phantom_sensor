"""Keep-the-best gate for the "falling vote" rule (fewer false alarms right after a person leaves).

Most false alarms come in the first seconds after someone leaves: the networks' memory keeps P(someone) high
for a while, but it is already falling. The rule lowers the vote while it is falling:

    v'(t) = v(t) - a * max(0, max(v(t-k+1 .. t)) - v(t))        (a = 0: rule off)

i.e. a vote that is below its own recent peak (last k scans) counts as weaker evidence. k and a (and the
alarm threshold) are chosen on the validation missions only, then tested once against the installed system
(slam_out/post_filter.json) on the held-out runs and the unseen building, with the same rule as
models/post_gate.py. Installed (drop_k / drop_a / threshold added to slam_out/post_filter.json) only if better.

    python -m models.drop_gate          -> slam_out/drop_gate.json / .md
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from models import post_gate as g
from models.benchmark import CK, METRICS, available
from models.benchmark_unseen import UNSEEN
from models.final_gate import MAIN
from models.post_filter import drop_adjust, network_outputs
from models.tracking_common import DEVICE_STOPS, TEST, VALIDATION, load

KS = (3, 6, 11, 17, 28)            # 0.5, 1, 2, 3, 5 s of scans
AS = (0.5, 1.0, 2.0, 4.0)


def with_rule(runs, k, a):
    return [dict(r, p=drop_adjust(r["p"], k, a)) for r in runs]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    torch.set_num_threads(8)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rng = np.random.default_rng(0)
    t0 = time.time()
    inst = json.loads((CK / "post_filter.json").read_text())
    g.make_sets([], None, None, inst)
    cfg = ("installed", "installed", (float(inst["lam"]), float(inst["blur_cells"])), float(inst["radius_m"]), float(inst["ema"]))
    paths = [str(p) for p in g.LOC_SETS["installed"]], [str(p) for p in g.PRES_SETS["installed"]]

    val = load(VALIDATION, devices=DEVICE_STOPS)
    base_runs = g.build_runs(val, *network_outputs(val, *paths, device), cfg)
    print(f"validation ready ({time.time() - t0:.0f} s)", flush=True)
    table = []
    for k, a in [(1, 0.0)] + [(k, a) for k in KS for a in AS]:
        runs = with_rule(base_runs, k, a)
        rule = g.rule_search(runs)
        if rule is None:
            continue
        s = g.metrics(runs, rule, VALIDATION, rng)
        table.append(dict(k=k, a=a, rule=rule, score=round(s["found"]["mean"] - 0.1 * s["nlos_err"]["mean"], 4),
                          found=s["found"]["mean"], false=s["false"]["mean"], false_settled=s["false_settled"]["mean"]))
    base, best = table[0], max(table, key=lambda r: r["score"])
    for r in sorted(table, key=lambda r: -r["score"])[:8] + [base]:
        print(f"  k={r['k']} a={r['a']}: score {r['score']:.4f} found {r['found']:.3f} false {r['false']:.3f} "
              f"settled {r['false_settled']:.3f} th {r['rule']['threshold']}", flush=True)
    strict = {f: g.rule_search(with_rule(base_runs, best["k"], best["a"]), f) for f in (0.06, 0.08)}
    report = dict(selection=sorted(table, key=lambda r: -r["score"]), baseline_validation=base, chosen_validation=best)

    base_rule = dict(threshold=inst["threshold"], visible_report=inst["visible_report"])
    sets = {"held-out, no device": (available(TEST), 0.0), "held-out, device at every stop": (available(TEST), 1.0),
            "unseen building (Area_6)": (available(UNSEEN), 0.0)}
    res, curve = {}, {}
    for label, (names, dev) in sets.items():
        ms = load(names, devices=dev)
        runs = g.build_runs(ms, *network_outputs(ms, *paths, device), cfg)
        new = with_rule(runs, best["k"], best["a"])
        res[label] = dict(current=g.metrics(runs, base_rule, names, rng), new=g.metrics(new, best["rule"], names, rng))
        curve[label] = {f"validation false <= {int(100 * f)}%": {k: g.metrics(new, r, names, rng)[k]["mean"]
                                                                 for k in ("found", "false", "false_settled")}
                        for f, r in strict.items() if r}
        print(label, json.dumps({w: {k: res[label][w][k]["mean"] for k in ("found", "false", "false_settled", "status_macro")}
                                 for w in ("current", "new")}), json.dumps(curve[label]), f"({time.time() - t0:.0f} s)", flush=True)
    worse, gain = [], 0.0
    for label, r in res.items():
        for k, sign in MAIN:
            d = sign * (r["new"][k]["mean"] - r["current"][k]["mean"])
            gain += d if k != "nlos_err" else d / 5
            if d < (-0.10 if k == "nlos_err" else -0.02):
                worse.append(f"{label}: {k} {r['current'][k]['mean']:.3f} -> {r['new'][k]['mean']:.3f}")
    install = gain > 0 and not worse and best is not base
    report.update(test=res, stricter_operating_points=curve, total_gain=round(gain, 4), worse=worse,
                  decision="install falling-vote rule" if install else "keep current system")
    print(json.dumps(dict(total_gain=gain, worse=worse, decision=report["decision"]), indent=1), flush=True)
    if install and not args.dry_run:
        (CK / "post_filter_before_drop_gate.json").write_text(json.dumps(inst, indent=2) + "\n", encoding="utf-8")
        inst.update(drop_k=best["k"], drop_a=best["a"], threshold=best["rule"]["threshold"],
                    visible_report=best["rule"]["visible_report"])
        (CK / "post_filter.json").write_text(json.dumps(inst, indent=2) + "\n", encoding="utf-8")
        print("installed:", inst, flush=True)
    rows = ["| Set | Metric | Installed system | With falling-vote rule |", "|---|---|---|---|"]
    for label, r in res.items():
        for k, txt, _ in METRICS + [("false_settled", "False report, person gone >= 4 s", False)]:
            f = (lambda v: f"{v:.2f} m") if k in ("los_err", "nlos_err") else (lambda v: f"{100 * v:.1f}%")
            rows.append(f"| {label} | {txt} | {f(r['current'][k]['mean'])} | {f(r['new'][k]['mean'])} |")
    rows += ["", f"Chosen on validation: k={best['k']}, a={best['a']}, rule {best['rule']}",
             f"Decision: **{report['decision']}** (total gain {gain:+.3f}; worse: {worse or 'none'})"]
    (CK / "drop_gate.md").write_text("\n".join(rows) + "\n", encoding="utf-8")
    (CK / "drop_gate.json").write_text(json.dumps(report, indent=2, default=float) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
