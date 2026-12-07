"""Sensor ablation: how much does each sensor add?

Run once per variant, with the environment variable KIROSHI_MASK telling models/tracking_common.py which sensor
the networks do not get:
    (unset)         both sensors (the installed system)
    wifi            no Wi-Fi (CSI vector and link channel zero; LiDAR, map and person detector stay)
    lidar_person    no LiDAR person sensing (current scan and DR-SPAAM person channels zero; the robot's own
                    map stays, since SLAM needs the LiDAR anyway; Wi-Fi stays)
Two kinds of variant:
    test-time only  the installed networks with the sensor removed (how much the system leans on it now)
    retrained       networks fine-tuned with the sensor removed (what the other sensor can do on its own)
Every variant gets the installed tracking filter and its own alarm threshold chosen on validation (false
alarms <= 10%), then is measured once on the held-out runs and the unseen building.

    KIROSHI_MASK=wifi python -m models.ablation --tag nowifi_tt
    python -m models.ablation --summary     -> slam_out/ablation.md
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from models import post_gate as g
from models.benchmark import CK, available
from models.benchmark_unseen import UNSEEN
from models.post_filter import network_outputs
from models.tracking_common import DEVICE_STOPS, SENSOR_MASK, TEST, VALIDATION, load

KEYS = ("found", "false", "false_settled", "balanced", "status_macro", "los_reported", "los_err", "nlos_err",
        "nlos_2m", "losnlos_acc", "hidden_los", "nlos_room", "present_room")
LABELS = {"found": "Person found", "false": "False alarm", "false_settled": "False alarm, gone >= 4 s",
          "balanced": "Presence balanced accuracy", "status_macro": "Status correct", "los_reported": "Visible person reported",
          "los_err": "Visible person error (m)", "nlos_err": "Hidden person error (m)", "nlos_2m": "Hidden within 2 m",
          "losnlos_acc": "LoS/NLoS correct", "hidden_los": "Hidden called visible", "nlos_room": "Hidden person right room",
          "present_room": "Any person right room"}
ORDER = [("full", "Both sensors (installed)"), ("nowifi_tt", "No Wi-Fi, same networks"),
         ("nolidar_tt", "No LiDAR person sensing, same networks"), ("nowifi_ft", "No Wi-Fi, retrained"),
         ("nolidar_ft", "No LiDAR person sensing, retrained")]


def pick(s):
    return {k: s[k]["mean"] for k in KEYS}


def run(args):
    torch.set_num_threads(8)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rng = np.random.default_rng(0)
    t0 = time.time()
    inst = json.loads((CK / "post_filter.json").read_text())
    if args.loc:
        inst = dict(inst, localization=[str(p) for p in args.loc])
    if args.pres:
        inst = dict(inst, presence=[str(p) for p in args.pres])
    g.make_sets([], None, None, inst)
    cfg = ("installed", "installed", (float(inst["lam"]), float(inst["blur_cells"])), float(inst["radius_m"]), float(inst["ema"]))
    paths = [str(p) for p in g.LOC_SETS["installed"]], [str(p) for p in g.PRES_SETS["installed"]]
    print("mask:", SENSOR_MASK or "none", "| localization:", paths[0], "| presence:", paths[1], flush=True)
    val = load(VALIDATION, devices=DEVICE_STOPS)
    runs = g.build_runs(val, *network_outputs(val, *paths, device), cfg)
    rule = g.rule_search(runs) or dict(threshold=0.99, visible_report=1.01)
    out = dict(mask=SENSOR_MASK or "none", localization=paths[0], presence=paths[1], rule=rule,
               validation=pick(g.metrics(runs, rule, VALIDATION, rng)), test={})
    del val, runs
    sets = {"held-out, no device": (available(TEST), 0.0), "held-out, device at every stop": (available(TEST), 1.0),
            "unseen building (Area_6)": (available(UNSEEN), 0.0)}
    for label, (names, dev) in sets.items():
        ms = load(names, devices=dev)
        runs = g.build_runs(ms, *network_outputs(ms, *paths, device), cfg)
        out["test"][label] = pick(g.metrics(runs, rule, names, rng))
        print(label, json.dumps({k: out["test"][label][k] for k in ("found", "false", "nlos_err", "nlos_room")}),
              f"({time.time() - t0:.0f} s)", flush=True)
    (CK / f"ablation_{args.tag}.json").write_text(json.dumps(out, indent=2, default=float) + "\n", encoding="utf-8")


def summary():
    rows = {tag: json.loads((CK / f"ablation_{tag}.json").read_text()) for tag, _ in ORDER if (CK / f"ablation_{tag}.json").is_file()}
    lines = []
    for label in ("held-out, no device", "held-out, device at every stop", "unseen building (Area_6)"):
        lines += [f"### {label}", "", "| Measure | " + " | ".join(t for tag, t in ORDER if tag in rows) + " |",
                  "|---|" + "---|" * len(rows)]
        for k in KEYS:
            f = (lambda v: f"{v:.2f} m") if k in ("los_err", "nlos_err") else (lambda v: f"{100 * v:.0f}%")
            lines.append(f"| {LABELS[k]} | " + " | ".join(f(rows[tag]['test'][label][k]) for tag, _ in ORDER if tag in rows) + " |")
        lines.append("")
    lines.append("Alarm threshold of each variant chosen on validation (false alarms <= 10%): " +
                 ", ".join(f"{tag} {rows[tag]['rule']['threshold']}" for tag, _ in ORDER if tag in rows))
    (CK / "ablation.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag")
    ap.add_argument("--loc", type=Path, nargs="+")
    ap.add_argument("--pres", type=Path, nargs="+")
    ap.add_argument("--summary", action="store_true")
    a = ap.parse_args()
    summary() if a.summary else run(a)
