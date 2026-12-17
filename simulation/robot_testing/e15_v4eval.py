"""E1.5 Phase 6 reference (CPU inference only): installed Wi-Fi v4 and candidate v5e on the E1 Stage-1 missions.

Same missions, ESP32 draws (numpy esp32_impair at the cached seeds 16..23, 100 Hz), observation time and the
validation-calibrated threshold rule as the E1.5 presence models. Window: 4 s, hop 0.25 s within each 10 s stop.
Mission score = max over windows of the three stops (primary), mean (secondary).
LIMITATION (frozen in advance): v4 / v5e were trained on the old box-wall simulator incl. S3DIS Area_1/2/4/5 missions
(possible environment overlap with E1's S3DIS rooms) and on 3DO real data; reference numbers, not a fair head-to-head.
    python simulation/robot_testing/e15_v4eval.py  -> slam_out/v6/e1_5/presence_v4_v5e_scores.npz
"""
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "simulation/robot_testing")]
import e15_lab as L  # noqa: E402
from complex_csi_study import esp32_impair  # noqa: E402
from e1_data import stable_seed  # noqa: E402
from models.csi_presence_free import ReferenceFreeCSI  # noqa: E402

CKPT = {"v4": ROOT / "slam_out/csi_presence_free_v4.pt", "v5e": ROOT / "slam_out/csi_fix/csi_presence_free_v5e.pt"}


def main():
    torch.set_num_threads(4)
    D = L.load()
    nets = {k: ReferenceFreeCSI(p) for k, p in CKPT.items()}
    n = len(D["meta"])
    ends = np.arange(400, 1001, 25)
    out = {f"{k}_{agg}": np.zeros((n, 8), np.float32) for k in nets for agg in ("max", "mean")}
    for j, m in enumerate(D["meta"]):
        cfr = np.asarray(D["cfr"][j])
        for d in range(16, 24):
            rng = np.random.default_rng([stable_seed(m["key"]), d, 2026])        # identical to e1_data's cached draws
            amp = [np.abs(esp32_impair(cfr[w], rng)) for w in range(3)]
            wins = np.stack([a[e - 400:e] for a in amp for e in ends])
            for k, net in nets.items():
                p = net.batch(list(wins))[0]
                out[f"{k}_max"][j, d - 16] = p.max()
                out[f"{k}_mean"][j, d - 16] = p.mean()
        if j % 50 == 0:
            print(j, flush=True)
    np.savez(L.OUT / "presence_v4_v5e_scores.npz", **out, thresholds_ckpt={k: v.threshold for k, v in nets.items()})
    print("done")


if __name__ == "__main__":
    main()
