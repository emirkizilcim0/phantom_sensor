"""E1.5 Phase 0: reproduce the independent reviewer's findings from the saved E1 predictions (CPU, read-only)."""
import json, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "simulation/robot_testing")]
import e1_eval as E

def main():
    out = {}
    feats = {}
    from e1_data import FEAT
    for f in FEAT.glob("*_moving.npz"):
        z = np.load(f); m = json.loads(str(z["meta"])); feats[m["key"]] = (m, float(z["side"]), float(z["presence"]))
    P = E.load_preds("main")
    pairs = {}
    for k, (m, side, pres) in feats.items():
        if m["kind"] == "matched":
            pairs.setdefault((m["room"], m["tx_key"], m["motion"]), {})[m["label"]] = k
    pairs = [d for d in pairs.values() if 0 in d and 1 in d]
    lab_ok = all(feats[d[1]][1] == 1.0 and feats[d[0]][1] == 0.0 for d in pairs)
    both_c = both_w = same = 0
    for d in pairs:
        a, b = P[d[1]][1] > 0.5, P[d[0]][1] > 0.5        # ahead (side 1), behind (side 0)
        if a == b: same += 1
        elif a and not b: both_c += 1
        else: both_w += 1
    out["pairs"] = dict(n=len(pairs), label_equals_side=lab_ok, both_correct=both_c, both_incorrect=both_w, same_decision=same,
                        same_frac=same / len(pairs), predicted_ahead_rate=float(np.mean([P[d[i]][1] > 0.5 for d in pairs for i in (0, 1)])))
    # Wi-Fi-only presence by Tx placement, validation-calibrated thresholds (same rule as e1_eval)
    cal = {}
    for f in E.complete_seed_files("csi_only"):
        z = np.load(f); fold = int(str(f).split("fold")[1][0])
        cal.setdefault(fold, []).append(z)
    # reuse e1_eval's own functions where possible
    res = E.presence_validation_calibrated if hasattr(E, "presence_validation_calibrated") else None
    Pc = E.load_preds("csi_only")
    keys = [k for k in feats]
    # per-fold threshold: 95th pct of validation empties, seed-averaged val predictions (as in e1_eval)
    thr = {}
    for fold, zs in cal.items():
        vk = [str(k) for k in zs[0]["val_keys"]]
        vp = np.mean([z["val_pres"] for z in zs], 0)
        emp = [p for k, p in zip(vk, vp) if feats[k][0]["kind"] == "empty"]
        thr[fold] = float(np.percentile(emp, 95))
    folds = json.loads((ROOT / "slam_out/v6/e1/folds.json").read_text())["room_fold"]
    by = {}
    for k in keys:
        m, _, pres = feats[k]
        fired = Pc[k][2] > thr[folds[m["room"]]]
        by.setdefault(m["tx_key"], []).append((pres, fired))
    out["csi_only_presence_by_tx_calibrated"] = {tk: dict(recall=float(np.mean([f for p, f in v if p == 1])), false_alarm=float(np.mean([f for p, f in v if p == 0])),
                                                         occupied=int(sum(p == 1 for p, _ in v)), empty=int(sum(p == 0 for p, _ in v))) for tk, v in by.items()}
    emp = np.array([Pc[k][2] for k in keys if feats[k][2] == 0]); occ = np.array([Pc[k][2] for k in keys if feats[k][2] == 1])
    t = np.percentile(emp, 95)
    out["csi_only_descriptive"] = dict(threshold=float(t), recall=float((occ > t).mean()), false_alarm=float((emp > t).mean()))
    (ROOT / "slam_out/v6/e1_5/audit/reviewer_findings.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))

if __name__ == "__main__":
    main()
