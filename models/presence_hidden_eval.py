"""Wi-Fi-led presence on a test set (12 Dec 2026): how often each system says "someone there"
  * when ONLY hidden people are present and the robot stands still (Wi-Fi on), and
  * when nobody is there and the robot stands still (false alarms),
plus the same while driving. Each system runs in its own process with its own Wi-Fi network and networks.

    KIROSHI_STEP2=1 python -m models.presence_hidden_eval step2_test
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

SYSTEMS = {
    "v4 (installed)": dict(csi="slam_out/csi_presence_free_v4.pt", presence="slam_out/presence_mp.pt",
                           localization="slam_out/localization_mp.pt", fusion="slam_out/fusion_mp.pt"),
    "v6 (step 2)": dict(csi="slam_out/step2/csi_presence_free_v5.pt", presence="slam_out/step2/presence_mp.pt",
                        localization="slam_out/step2/localization_mp.pt", fusion="slam_out/step2/fusion_mp.pt"),
}


def one(cfg, role):
    import numpy as np
    import torch
    from models.multi_person_nets import BURN, JOINT, FusionMP, fusion_logits, fusion_sequences, load_net, load_set
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    f = torch.load(cfg["fusion"], map_location="cpu", weights_only=True)
    net = FusionMP(int(f.get("hidden", 48)))
    net.load_state_dict(f["weights"])
    net = net.to(dev).eval()
    seqs = fusion_sequences(load_set(role, devices=0.35), load_net("presence", cfg["presence"]).to(dev),
                            load_net("localization", cfg["localization"]).to(dev), dev)
    vis = np.array([JOINT[k][0] for k in range(len(JOINT))])
    hid = np.array([JOINT[k][1] for k in range(len(JOINT))])
    out = {}
    for lg, (x, y, name) in zip(fusion_logits(net, seqs, dev), seqs):
        lg = lg.clone()
        lg[:, 0] += float(f["nobody_bias"])
        pred, y, still = lg.argmax(-1).numpy()[BURN:], y[BURN:], x[BURN:, 27] > 0
        for g, m in (("only hidden people", (vis[y] == 0) & (hid[y] > 0)), ("nobody (false alarm)", y == 0)):
            for mode, mm in (("standing", m & still), ("driving", m & ~still)):
                d = out.setdefault(f"{g} | {mode}", [0, 0])
                d[0] += int((pred[mm] > 0).sum())
                d[1] += int(mm.sum())
    return {k: dict(says_someone=round(a / max(b, 1), 4), scans=b) for k, (a, b) in out.items()}


def main():
    if sys.argv[1] == "--one":
        print(json.dumps(one(json.loads(sys.argv[2]), sys.argv[3])))
        return
    role = sys.argv[1]
    res = {}
    for name, cfg in SYSTEMS.items():
        env = dict(os.environ, KIROSHI_MP_CSI=cfg["csi"])
        p = subprocess.run([sys.executable, "-m", "models.presence_hidden_eval", "--one", json.dumps(cfg), role],
                           env=env, capture_output=True, text=True)
        res[name] = json.loads(p.stdout.strip().splitlines()[-1])
        print(name, json.dumps(res[name], indent=1), flush=True)
    Path(f"slam_out/step2/presence_hidden_{role}.json").write_text(json.dumps(res, indent=1) + "\n")


if __name__ == "__main__":
    main()
