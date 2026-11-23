"""Evaluate locked multidomain detectors on the measured 3DO day-three recordings.

    python -m models.evaluate_domain_presence_3do

The first eight seconds of day-three b1 supply an empty reference. That prefix
is excluded from scoring. Online feature statistics reset at recording boundaries.
Scores here are from the multidomain detectors alone, before temporal fusion.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from models.csi_datasets import CLASS_NAMES, KIND_TO_CLASS, find_sequences, official_split
from models.domain_presence import NO_ROBOT, ROOT_3DO, DomainPresence, windows
from models.train_physics_3do import read_sequence
from models.transfer_room_detector import HISTORY, HOP, group_metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-3do", type=Path, default=ROOT_3DO)
    parser.add_argument("--models-dir", type=Path, default=Path("slam_out"))
    parser.add_argument("--out", type=Path, default=Path("slam_out/domain_presence_3do_day3.json"))
    args = parser.parse_args()
    torch.set_num_threads(1)
    held = official_split(find_sequences(str(args.data_3do)))["test_d3"]
    background = next(s for s in held if s.kind == "b" and s.idx == 1)
    a, y, _ = read_sequence(background)
    calibration_end = 2 * HISTORY
    if len(a) < calibration_end or y[:calibration_end].any():
        parser.error("Expected an eight-second empty prefix in day-three b1")
    models = {name: DomainPresence(args.models_dir / f"{checkpoint}.pt", a[:calibration_end], bool(mode),
                                   tta_mode=mode or "class")
              for checkpoint, prefix in (("domain_presence_erm", "erm"), ("domain_presence", "adversarial"))
              for name, mode in ((prefix, None), (prefix + "_tta", "class"))}
    models["adversarial_datta"] = DomainPresence(args.models_dir / "domain_presence.pt", a[:calibration_end],
                                                 True, tta_mode="marginal")
    pose = args.models_dir / "domain_presence_pose_erm.pt"
    if pose.is_file():
        # 3DO has no robot, so the SLAM pose input is the "no robot" value; geometry is unused then.
        models["pose_erm"] = DomainPresence(pose, a[:calibration_end], False, geometry=np.eye(3, 2))
    metrics = {}
    all_truth, all_scores = [], {name: [] for name in models}
    by_activity = []
    for sequence in held:
        a, labels, _ = read_sequence(sequence)
        start = calibration_end if sequence.path == background.path else 0
        ends = np.arange(start + HISTORY, len(a) + 1, HOP)
        # Features depend only on the current and previous packets in this sequence.
        values = windows(a, ends, models["erm"].reference)
        changes = np.r_[0, np.cumsum(labels[1:] != labels[:-1])]
        clean = changes[ends - 1] == changes[ends - HISTORY]
        truth = labels[ends[clean] - 1].astype(int)
        all_truth.append(truth)
        by_activity.extend([CLASS_NAMES[KIND_TO_CLASS[sequence.kind]]] * len(truth))
        record = {}
        for name, model in models.items():
            model.reset()
            rows = np.hstack([values, np.tile(NO_ROBOT, (len(values), 1))]) if model.pose else values
            probs = np.array([model.predict_features(row) for row in rows])
            decision = probs[clean] >= model.threshold
            record[name] = group_metrics(truth, decision)
            all_scores[name].append(decision)
        metrics[sequence.name] = record
        n_called = record["adversarial"]["tp"] + record["adversarial"]["fp"]
        print(f"{sequence.name}  {len(truth)} windows  adversarial called human {n_called / len(truth):.1%}",
              flush=True)
    truth = np.concatenate(all_truth)
    activity = np.asarray(by_activity)
    pooled, rates = {}, {}
    for name, decisions in all_scores.items():
        d = np.concatenate(decisions)
        pooled[name] = group_metrics(truth, d)
        rates[name] = {kind: float(d[activity == kind].mean()) for kind in np.unique(activity)}
    report = dict(day=3, task="binary human presence; measured 3DO contains no robot-only runs",
                  calibration=background.name, calibration_packets=calibration_end, hop_packets=HOP,
                  reset="at each independent recording", pooled=pooled, called_human_by_activity=rates,
                  recordings=metrics)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {args.out}", pooled, flush=True)


if __name__ == "__main__":
    main()
