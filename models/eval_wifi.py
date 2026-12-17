"""The Wi-Fi network on its own, on data it never trained on (6 Dec): installed version vs the retrained one.

    simulated unseen rooms   held-out windows of Areas 1 / 5, Area_6, new procedural buildings (1 to 4 people)
    measured 3DO day 3       real ESP32, people and empty room, another day than training
    measured HALOC file 5    real ESP32, a person walking a corridor (only "person" windows: recall)
each as recorded, with a device (fan / motor / machine) added to every window, and on a "bad Wi-Fi day"
(packet-loss bursts, interference spikes, gain jumps). Each network uses its own threshold (chosen on its
validation data when it was trained).

    python -m models.eval_wifi --new slam_out/csi_presence_free_v4.pt
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch

from models import csi_presence_free as cf


def predict_bad(net, ws, device, seed=3):
    rng = np.random.default_rng(seed)
    probs = []
    with torch.no_grad():
        for i in range(0, len(ws), 512):
            w = np.stack([cf.bad_wifi(ws.window(k), rng) for k in range(i, min(len(ws), i + 512))])
            b, s = cf.preprocess_batch(w)
            probs.append(torch.sigmoid(net(torch.from_numpy(b).to(device), torch.from_numpy(s).to(device))[0]).cpu().numpy())
    return np.concatenate(probs)


def matched_recall(prob, y, fa=0.05):
    """Share of person windows found when the threshold lets through exactly ``fa`` of the empty windows
    (diagnostic: compares networks at the same false-alarm rate instead of at their own thresholds)."""
    th = np.quantile(prob[~y], 1 - fa)
    return round(float(np.mean(prob[y] > th)), 4)


def choose(args):
    """Validation only (no test data): the network with the higher worst-case F1 over simulated validation stops
    (as recorded and with a device), 3DO day-1 validation and HALOC file 4 wins; the choice is written to
    slam_out/mp_wifi_choice.txt for the multi-person system. The installed system keeps its own network."""
    from models.tracking_common_names import VALIDATION
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    jobs = json.loads(Path("slam_out/multi_missions.json").read_text())
    sim_val = cf.mission_windows(VALIDATION + [j["name"] for j in jobs if j["role"] == "validation"])
    real_val = cf.merge(cf.windows_3do("val", stride=100), cf.windows_haloc(["4"], stride=200))
    out = {}
    for name, path in (("installed", args.old), ("new", args.new)):
        if not path.is_file():
            continue
        model = cf.ReferenceFreeCSI(path)
        net = model.net.to(device)
        f = [cf.best_f1(cf.predict(net, sim_val, device)[0], sim_val),
             cf.best_f1(cf.predict(net, sim_val, device, device_kind="any", seed=5)[0], sim_val),
             cf.best_f1(cf.predict(net, real_val, device)[0], real_val),
             cf.best_f1(predict_bad(net, sim_val, device), sim_val)]
        out[name] = dict(path=str(path), simulated=f[0], with_device=f[1], measured=f[2], bad_wifi=f[3], worst=min(f))
        print(name, json.dumps(out[name]), flush=True)
    win = max(out, key=lambda k: out[k]["worst"])
    Path("slam_out/mp_wifi_choice.txt").write_text(out[win]["path"] + "\n")
    Path("slam_out/mp_wifi_choice.json").write_text(json.dumps(dict(choice=win, validation=out), indent=1) + "\n")
    print("multi-person system uses:", win, out[win]["path"], flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--old", type=Path, default=Path("slam_out/csi_presence_free.pt"))
    ap.add_argument("--new", type=Path, default=Path("slam_out/csi_presence_free_v4.pt"))
    ap.add_argument("--out", default=None)
    ap.add_argument("--choose", action="store_true", help="pick the network for the multi-person system (validation)")
    args = ap.parse_args()
    if args.choose:
        return choose(args)
    from models.tracking_common_names import TEST, UNSEEN
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    jobs = json.loads(Path("slam_out/multi_missions.json").read_text())
    multi_test = [j["name"] for j in jobs if j["role"].startswith("test")]
    models = {k: cf.ReferenceFreeCSI(p) for k, p in (("installed", args.old), ("new", args.new)) if p.is_file()}
    sim = cf.mission_windows(TEST + UNSEEN + multi_test)        # simulated CSI: no byte layout involved
    real = {}                                                   # measured CSI, parsed the way each network learned it
    for layout in sorted({m.layout for m in models.values()}):
        os.environ["KIROSHI_CSI_LAYOUT"] = layout
        real[layout] = {"3DO day 3 (measured)": cf.windows_3do("test_d3", stride=100),
                        "HALOC file 5 (measured, all person)": cf.windows_haloc(["5"], stride=100)}
    names = ["simulated unseen rooms", "3DO day 3 (measured)", "HALOC file 5 (measured, all person)"]
    report = {}
    for sname in names:
        for mname, model in models.items():
            ws = sim if sname == names[0] else real[model.layout][sname]
            net = model.net.to(device)
            p, _ = cf.predict(net, ws, device)
            pd, _ = cf.predict(net, ws, device, device_kind="any", seed=7)
            pb = predict_bad(net, ws, device)
            th = model.threshold
            row = {}
            for cond, prob in (("as recorded", p), ("device running", pd), ("bad Wi-Fi day", pb)):
                r = cf.scores(prob, ws.y, ws.detour, th)
                row[cond] = dict(f1=r["f1"], person_found=r["recall"], false_alarm=r["false_alarm_when_nobody"])
                if (~ws.y).any():                                # same false-alarm rate for both networks
                    row[cond]["person_found_at_5pct_false_alarm"] = matched_recall(prob, ws.y, 0.05)
            row["csi_layout"] = model.layout
            report.setdefault(sname, {})[mname] = row
            print(sname, mname, json.dumps(row), flush=True)
    out = Path(args.out) if args.out else Path("slam_out/eval_wifi.json")
    out.write_text(json.dumps(report, indent=2) + "\n")
    print("saved", out)


if __name__ == "__main__":
    main()
