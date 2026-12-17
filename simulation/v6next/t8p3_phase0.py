"""Transfer 08 phase 3, Phase 0: full controls for designs A and B on the existing 163 walking missions; leak checks;
Tx dependence; D CSI-only vs full. CPU only. -> slam_out/v6_next/transfer_08_phase3/phase0.json
    python simulation/v6next/t8p3_phase0.py"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "simulation/v6next")]
import t8p3_lib as L  # noqa: E402
import t8p2_learn as P2  # noqa: E402


def main():
    torch.set_num_threads(6)
    rows = P2.build("walk12")
    res = dict(missions=len(rows), buildings=len(set(r["room"] for r in rows)))
    recs = {}
    for d in "AB":
        for kind in ("natural", "planted", "geometry_only", "shuffled_csi", "no_person", "nuisance", "no_tx"):
            res[f"{d}_{kind}"], recs[(d, kind)] = L.run(rows, d, kind)
            print(d, kind, round(res[f"{d}_{kind}"]["mean"], 3), [round(c, 3) for c in res[f"{d}_{kind}"]["ci"]], flush=True)
    for kind in ("natural", "csi_only"):
        res[f"D_{kind}"], recs[("D", kind)] = L.run(rows, "D", kind)
        print("D", kind, round(res[f"D_{kind}"]["mean"], 3), flush=True)
    res["note_A_B_poses"] = "A and B listen only at s0: receiver displacement is zero, so CSI-only and shuffled-poses equal natural by construction"
    for a, b in (("A_natural", "B_natural"), ("A_natural", "A_shuffled_csi"), ("A_natural", "A_nuisance"), ("A_natural", "A_no_tx"),
                 ("B_natural", "B_shuffled_csi"), ("B_natural", "B_nuisance"), ("D_csi_only", "D_natural"), ("A_natural", "D_natural")):
        res[f"{a}_minus_{b}"] = L.diff(res[a], res[b])
    # leak checks on A natural pairs
    sig = np.array([max(float(c.std(0).mean() / c.mean()) for c in r["clean"]["A"]) for r in rows])
    zero = sig < 1e-6
    sp = np.array([np.linalg.norm(np.diff(r["traj"][700:], axis=0), axis=1).mean() * 100 for r in rows])
    hd = np.array([np.arctan2(*(r["traj"][-1] - r["traj"][-100])[::-1]) for r in rows])
    R = recs[("A", "natural")]
    res["leak_zero_signal_pairs"] = L.summarise(R, keep=lambda a, b: zero[a] and zero[b])
    res["signal_both_pairs"] = L.summarise(R, keep=lambda a, b: not zero[a] and not zero[b])
    res["one_signal_pairs"] = L.summarise(R, keep=lambda a, b: zero[a] != zero[b])
    res["speed_matched_pairs"] = L.summarise(R, keep=lambda a, b: abs(sp[a] - sp[b]) < .1)
    res["heading_matched_pairs"] = L.summarise(R, keep=lambda a, b: abs(np.angle(np.exp(1j * (hd[a] - hd[b])))) < np.pi / 4)
    res["zero_signal_missions"] = dict(count=int(zero.sum()), fraction=float(zero.mean()))
    A = res
    res["walking_cue_rule"] = dict(
        natural_ge_60_ci_gt_50=A["A_natural"]["mean"] >= .60 and A["A_natural"]["ci"][0] > .50,
        beats_shuffled=A["A_natural_minus_A_shuffled_csi"]["ci"][0] > 0, beats_nuisance=A["A_natural_minus_A_nuisance"]["ci"][0] > 0,
        no_person_chance=.45 <= A["A_no_person"]["mean"] <= .55, geometry_chance=.45 <= A["A_geometry_only"]["mean"] <= .55,
        zero_signal_chance=(A["leak_zero_signal_pairs"]["ci"] is None or A["leak_zero_signal_pairs"]["ci"][0] <= .5 <= A["leak_zero_signal_pairs"]["ci"][1]),
        planted_ge_80=A["A_planted"]["mean"] >= .80)
    res["walking_cue_passed_descriptor"] = bool(all(res["walking_cue_rule"].values()))
    (L.OUT / "phase0.json").write_text(json.dumps(res, indent=1, default=float))
    for k, v in res.items():
        if k.endswith(("_minus_A_shuffled_csi", "_minus_A_nuisance", "_minus_A_no_tx", "_minus_B_natural", "_minus_D_natural", "_minus_B_shuffled_csi", "_minus_B_nuisance")):
            print(k, round(v["mean"], 3), [round(c, 3) for c in v["ci"]])
    for k in ("leak_zero_signal_pairs", "signal_both_pairs", "one_signal_pairs", "speed_matched_pairs", "heading_matched_pairs"):
        v = res[k]; print(k, v["mean"] and round(v["mean"], 3), v["ci"] and [round(c, 3) for c in v["ci"]], v["pairs"], v["buildings"])
    print(res["zero_signal_missions"], res["walking_cue_rule"])


if __name__ == "__main__":
    main()
