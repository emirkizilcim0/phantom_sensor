"""Domain shift: the final models in a building never used for anything (S3DIS Area_6), against the
held-out windows of the training buildings. Same metrics as models/benchmark.py, no devices.

    python -m models.benchmark_unseen        -> slam_out/benchmark_unseen.json and .md
"""
from __future__ import annotations

import json

import numpy as np
import torch

from models.benchmark import CK, METRICS, available, nets, outputs, run_metrics, summary
from models.presence_vote import decide
from models.tracking_common import TEST, load

UNSEEN = ["area6_a_u91", "area6_b_u92", "area6_c_u93", "area6_d_u94"]


def score(names, pres, loc, rule, device, rng):
    outs = outputs(load(names), pres, loc, device)
    runs = {o["name"]: run_metrics(o, decide(0.5 * (o["p_pres"] + o["p_loc"]), o["vis"], rule["threshold"],
                                             rule["visible_report"])) for o in outs}
    return summary(runs, names, rng), runs


def main():
    torch.set_num_threads(8)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rng = np.random.default_rng(0)
    pres, loc, _ = nets(dict(dir=CK, loc="human_localization_net.pt"), device)
    rule = json.loads((CK / "presence_fusion.json").read_text(encoding="utf-8"))
    seen, unseen = available(TEST), available(UNSEEN)
    report = dict(rule=rule, seen_buildings=seen, unseen_building=unseen)
    report["held-out windows, training buildings"], _ = score(seen, pres, loc, rule, device, rng)
    report["unseen building (Area_6)"], report["unseen_runs"] = score(unseen, pres, loc, rule, device, rng)
    (CK / "benchmark_unseen.json").write_text(json.dumps(report, indent=2, default=float) + "\n", encoding="utf-8")
    lines = [f"Domain shift: {2 * len(seen)} runs in held-out windows of the training buildings vs "
             f"{2 * len(unseen)} runs in an unseen building (Area_6); mean [95% interval]", "",
             "| Metric | Training buildings, held-out windows | Unseen building (Area_6) |", "|---|---|---|"]
    for k, label, up in METRICS:
        cells = []
        for key in ("held-out windows, training buildings", "unseen building (Area_6)"):
            s = report[key][k]
            pct = k not in ("los_err", "nlos_err")
            f = (lambda x: f"{100 * x:.0f}%") if pct else (lambda x: f"{x:.2f} m")
            cells.append(f"{f(s['mean'])} [{f(s['ci95'][0])}-{f(s['ci95'][1])}]")
        lines.append(f"| {label} ({'higher' if up else 'lower'} is better) | " + " | ".join(cells) + " |")
    (CK / "benchmark_unseen.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
