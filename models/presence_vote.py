"""Presence decision of the runtime: the two decision networks vote.

P(someone) = mean of the human presence network's 1 - P(nobody) and the human localization network's
1 - P(nobody). A person is reported when that is at least a threshold, or (if it helps on validation)
when the localization network is sure the person is visible at its most likely position. Both the
threshold and that rule are chosen on the validation missions only (at most 10% of the time with nobody
there reported as a person), then tested on the test missions.

    python -m models.presence_vote

Writes slam_out/presence_fusion.json (read by slam/person_fusion.py) and
slam_out/presence_fusion.evaluation.json.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from models.human_localization_net import HumanLocalization, positions
from models.human_presence_net import HumanPresence, probabilities
from models.tracking_common import TEST, VALIDATION, load

CK = Path("slam_out")
MAX_FALSE = 0.10
VISIBLE_OPTIONS = (1.01, 0.97, 0.93, 0.9)          # 1.01 = rule off
TH_PRES = TH_LOC = 0.5                             # each network's own threshold (set on load)


def outputs(missions, device):
    global TH_PRES, TH_LOC
    a, b = HumanPresence(CK / "human_presence_net.pt"), HumanLocalization(CK / "human_localization_net.pt")
    TH_PRES, TH_LOC = a.threshold, b.threshold
    pres, loc = a.net.to(device), b.net.to(device)
    out = []
    for m in missions:
        p_pres = 1 - probabilities(pres, m, device)[:, 0]
        _, _, vis, p_loc = positions(loc, m, device)
        out.append((m.name, 0.5 * (p_pres + p_loc), vis, m.cls, p_pres, p_loc))
    return out


def rates(say, cls):
    truth = cls > 0
    found = float(np.mean(say[truth])) if truth.any() else float("nan")
    false = float(np.mean(say[~truth])) if (~truth).any() else float("nan")
    return dict(person_found_when_present=round(found, 4), person_reported_when_nobody=round(false, 4),
                balanced_accuracy=round(0.5 * (found + 1 - false), 4),
                los_reported_when_los=round(float(np.mean(say[cls == 1])), 4) if (cls == 1).any() else None,
                nlos_reported_when_nlos=round(float(np.mean(say[cls == 2])), 4) if (cls == 2).any() else None)


def decide(p, vis, threshold, visible):
    return (p >= threshold) | (vis >= visible)


def main():
    torch.set_num_threads(8)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    val = outputs(load(VALIDATION), device)
    p, vis, cls = (np.concatenate([o[i] for o in val]) for i in (1, 2, 3))
    best = None
    for visible in VISIBLE_OPTIONS:
        for th in np.round(np.arange(0.05, 0.996, 0.005), 3):
            r = rates(decide(p, vis, th, visible), cls)
            if r["person_reported_when_nobody"] <= MAX_FALSE and (best is None or r["person_found_when_present"] >
                                                                   best[2]["person_found_when_present"]):
                best = (float(th), float(visible), r)
    threshold, visible, r = best
    rule = dict(threshold=threshold, visible_report=visible, max_false_reports_validation=MAX_FALSE,
                validation=r, note="P(someone) = mean of both decision networks; visible_report 1.01 = off")
    (CK / "presence_fusion.json").write_text(json.dumps(rule, indent=2) + "\n", encoding="utf-8")
    print("rule (validation):", json.dumps(rule), flush=True)
    report = dict(rule=rule, results={})
    for name, pm, vs, c, pp, pl in val + outputs(load(TEST), device):
        report["results"][name] = dict(
            ensemble=rates(decide(pm, vs, threshold, visible), c),
            presence_net_alone=rates(pp >= TH_PRES, c), localization_net_alone=rates(pl >= TH_LOC, c))
        print(name, json.dumps(report["results"][name]["ensemble"]), flush=True)
    (CK / "presence_fusion.evaluation.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print("saved slam_out/presence_fusion.json and slam_out/presence_fusion.evaluation.json")


if __name__ == "__main__":
    main()
