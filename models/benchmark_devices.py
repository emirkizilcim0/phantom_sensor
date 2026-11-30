"""Benchmark with and without devices: the system before frequency-band separation against after.

    python -m models.benchmark_devices

Same 14 held-out runs as models/benchmark.py (7 test missions x 2 LiDAR person models). Each runs twice:
* no device: as recorded;
* device at every stop: a simulated motor, fan, oscillating fan or moving machine runs during each
  stop where the Wi-Fi senses. The device at a stop is fixed by the mission, the person model and the
  stop, so both versions see exactly the same device. A device is never a person: labels do not change.

Versions:
* before: Wi-Fi network v2 (time domain only) + the decision networks trained on it, with the shipped
  presence rule (slam_out/backup_v3_final);
* after: Wi-Fi network v3 (Butterworth band-pass bank + spectrum branch) + the decision networks
  fine-tuned on it with devices at 35% of the training stops; presence rule chosen on validation
  (also with devices at 35% of the stops).

Writes slam_out/benchmark_devices.json and .md.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from models.benchmark import CK, METRICS, available, choose_rule, nets, outputs, run_metrics, summary
from models.csi_presence_free import ReferenceFreeCSIv2
from models.presence_vote import decide
from models.tracking_common import DEVICE_STOPS, TEST, VALIDATION, load

BEFORE = CK / "backup_v3_final"
VERSIONS = {
    "before (v2 Wi-Fi, no bands)": dict(dir=BEFORE, loc="human_localization_net.pt", csi="v2"),
    "after (v3 Wi-Fi, frequency bands)": dict(dir=CK, loc="human_localization_net.pt", csi="v3"),
}
CONDITIONS = {"no device": 0.0, "device at every stop": 1.0}
EXTRA = [("found_while_sensing", "Person found while the Wi-Fi senses", True),
         ("false_while_sensing", "Reported when nobody is there, while the Wi-Fi senses", False)]


def sensing_metrics(o, present):
    """The same rates restricted to scans where the Wi-Fi streams (where a device can matter)."""
    on, truth = o["streaming"], o["cls"] > 0
    m = lambda mask: float(np.mean(present[mask])) if mask.any() else np.nan
    return dict(found_while_sensing=m(on & truth), false_while_sensing=m(on & ~truth))


def main():
    torch.set_num_threads(8)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    test_names = available(TEST)
    rng = np.random.default_rng(0)
    report = dict(test_missions=test_names, conditions=CONDITIONS, versions={})
    for name, spec in VERSIONS.items():
        pres, loc, _ = nets(spec, device)
        kw = dict(csi_model=ReferenceFreeCSIv2(BEFORE / "csi_presence_free.pt"), csi_tag="_v2") \
            if spec["csi"] == "v2" else {}
        if spec["csi"] == "v2":
            rule = json.loads((BEFORE / "presence_fusion.json").read_text(encoding="utf-8"))
        else:
            rule = choose_rule(outputs(load(VALIDATION, devices=DEVICE_STOPS, **kw), pres, loc, device))
        report["versions"][name] = dict(rule={k: rule[k] for k in ("threshold", "visible_report")}, conditions={})
        for cond, share in CONDITIONS.items():
            missions = load(test_names, devices=share, **kw)
            outs = outputs(missions, pres, loc, device)
            runs = {}
            for o, m in zip(outs, missions):
                o["streaming"] = m.vec[:, 0] > 0
                present = decide(0.5 * (o["p_pres"] + o["p_loc"]), o["vis"], rule["threshold"], rule["visible_report"])
                runs[o["name"]] = {**run_metrics(o, present), **sensing_metrics(o, present)}
            summ = summary(runs, test_names, rng)
            for key, *_ in EXTRA:
                arr = np.array([r[key] for r in runs.values()])
                summ[key] = dict(mean=round(float(np.nanmean(arr)), 4))
            report["versions"][name]["conditions"][cond] = dict(summary=summ, runs=runs)
            print(name, "|", cond, json.dumps({k: v["mean"] for k, v in summ.items()}), flush=True)
    (CK / "benchmark_devices.json").write_text(json.dumps(report, indent=2, default=float) + "\n", encoding="utf-8")
    cols = [(v, c) for v in VERSIONS for c in CONDITIONS]
    lines = [f"Benchmark with devices: {2 * len(test_names)} held-out runs; mean [95% interval]", "",
             "| Metric | " + " | ".join(f"{v}, {c}" for v, c in cols) + " |", "|---" * (len(cols) + 1) + "|"]
    for k, label, up in EXTRA + METRICS:
        cells = []
        for v, c in cols:
            s = report["versions"][v]["conditions"][c]["summary"][k]
            pct = k not in ("los_err", "nlos_err")
            f = (lambda x: f"{100 * x:.0f}%") if pct else (lambda x: f"{x:.2f} m")
            cells.append(f(s["mean"]) + (f" [{f(s['ci95'][0])}-{f(s['ci95'][1])}]" if "ci95" in s else ""))
        lines.append(f"| {label} ({'higher' if up else 'lower'} is better) | " + " | ".join(cells) + " |")
    (CK / "benchmark_devices.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
