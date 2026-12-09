"""Two multi-person systems on the validation missions, each at its DEPLOYED operating point (7 Dec 2026).

The training gate compares fusion scores at the raw setting (nobody bias 0). A deployed system uses the
"nobody" bias chosen on validation (at most 10% false alarms), so a more careful network can look worse at
bias 0 than it is in use. This compares both at their own bias, on validation data only.

    python -m models.compare_validation
(env per system: each system reads its own build folder and detector, see SYSTEMS)
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

SYSTEMS = {
    "installed (6 Dec)": dict(cache="D:/kiroshi_cache/mp", detector="slam_out/lidar_person.pt",
                             presence="slam_out/presence_mp.pt", localization="slam_out/localization_mp.pt",
                             fusion="slam_out/fusion_mp.pt"),
    "v3 (smoke-trained detector)": dict(cache="D:/kiroshi_cache/mp_det2", detector="slam_out/det_smoke/lidar_person.pt",
                                        presence="slam_out/mp_v3/presence_mp.pt",
                                        localization="slam_out/mp_v3/localization_mp.pt",
                                        fusion="slam_out/mp_v3/fusion_mp.pt"),
    "v3.1 (fusion on all 95 missions, picked as deployed)": dict(
        cache="D:/kiroshi_cache/mp_det2", detector="slam_out/det_smoke/lidar_person.pt",
        presence="slam_out/mp_v3/presence_mp.pt", localization="slam_out/mp_v3/localization_mp.pt",
        fusion="slam_out/mp_v31/fusion_mp.pt"),
    "v3.2 (as v3.1, 400-scan training sequences)": dict(
        cache="D:/kiroshi_cache/mp_det2", detector="slam_out/det_smoke/lidar_person.pt",
        presence="slam_out/mp_v3/presence_mp.pt", localization="slam_out/mp_v3/localization_mp.pt",
        fusion="slam_out/mp_v32/fusion_mp.pt"),
}


def one(cfg):
    """Runs in a child process with the system's build folder set before the modules load."""
    import torch
    from models.multi_person_nets import FusionMP, fusion_sequences, fusion_validate, load_net, load_set
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    f = torch.load(cfg["fusion"], map_location="cpu", weights_only=True)
    net = FusionMP(int(f.get("hidden", 48)))
    net.load_state_dict(f["weights"])
    net = net.to(device).eval()
    va = fusion_sequences(load_set("validation", devices=0.35), load_net("presence", cfg["presence"]).to(device),
                          load_net("localization", cfg["localization"]).to(device), device)
    out = dict(raw=fusion_validate(net, va, device, 0.0), deployed=fusion_validate(net, va, device, float(f["nobody_bias"])),
               nobody_bias=float(f["nobody_bias"]))
    return {k: ({q: round(float(x), 4) for q, x in v.items()} if isinstance(v, dict) else v) for k, v in out.items()}


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "--one":
        print(json.dumps(one(json.loads(sys.argv[2]))))
        return
    res = {}
    only = os.environ.get("COMPARE_SYSTEMS")          # e.g. "v3,v3.1": names starting with these
    for name, cfg in SYSTEMS.items():
        if only and not any(name.startswith(o + " ") for o in only.split(",")):
            continue
        env = dict(os.environ, KIROSHI_MP_CACHE=cfg["cache"], KIROSHI_DETECTOR=cfg["detector"])
        p = subprocess.run([sys.executable, "-m", "models.compare_validation", "--one", json.dumps(cfg)], env=env,
                           capture_output=True, text=True)
        res[name] = json.loads(p.stdout.strip().splitlines()[-1])
        print(name, json.dumps(res[name]), flush=True)
    Path(os.environ.get("COMPARE_VAL_OUT", "slam_out/mp_v3/validation_deployed.json")).write_text(json.dumps(res, indent=1) + "\n")


if __name__ == "__main__":
    main()
