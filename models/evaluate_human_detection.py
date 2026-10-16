"""
evaluate_human_detector.py: test a trained human detector on held-out data of the 3DO dataset.

    python evaluate_human_detector.py --ckpt human_detector.pt --data data/3DO
    python evaluate_human_detector.py --ckpt human_detector.pt --data data/3DO --far 0.05 --smooth 5 --json results.json

What it reports (per split: val, test_d1 = same day / unseen recordings, test_d2, test_d3 = OTHER DAYS):
    AUC            threshold-free quality of the person-vs-empty score
    recall         share of windows WITH a person that are detected          (at the chosen threshold)
    false alarms   share of EMPTY-room windows wrongly flagged                (the number that decides if it is usable)
    recall per activity: walking / sitting / lying  (still people are much harder than walking ones)
Threshold: saved with the checkpoint (max-F1 on validation), or --far X picks the threshold that gives at most X false
alarms on the VALIDATION empty windows. The threshold is never tuned on test data.
--smooth K averages the last K window scores inside each recording (what the real-time wrapper does).
"""

from __future__ import annotations

import argparse
import json
from typing import Dict, List

import numpy as np
import torch
from torch.utils.data import DataLoader

from csi_datasets import WindowDataset, find_sequences, load_sequence, official_split
from human_detector import (binary_report, load_checkpoint, multiclass_report, predict, smooth_per_sequence,
                            threshold_at_far)

KIND_NAMES = {0: "walking", 1: "sitting", 2: "lying"}


def score_split(model, cfg, seqs, device, batch: int = 64, workers: int = 0, stride: int = 100, smooth: int = 1):
    """Returns (person_score, labels_presence, dataset, probs) for all windows of the given recordings."""
    for s in seqs:
        if s.amp is None:
            load_sequence(s)
    ds = WindowDataset(seqs, cfg["window"], stride, cfg["task"], cfg["norm"], cfg.get("stats"))
    loader = DataLoader(ds, batch_size=batch, shuffle=False, num_workers=workers)
    probs, _ = predict(model, loader, device)
    score = smooth_per_sequence(1.0 - probs[:, 0], ds.seq_ids, smooth)
    return score, (ds.labels > 0).astype(int), ds, probs


def evaluate_split(model, cfg, threshold: float, seqs, device, batch=64, workers=0, stride=100, smooth=1) -> Dict:
    score, y, ds, probs = score_split(model, cfg, seqs, device, batch, workers, stride, smooth)
    rep = binary_report(y, score, threshold)
    for k, name in KIND_NAMES.items():
        m = ds.kinds == k
        rep[f"recall_{name}"] = float((score[m] >= threshold).mean()) if m.any() else float("nan")
    if cfg["task"] == "activity":
        rep["activity"] = multiclass_report(ds.labels, probs.argmax(1), 4)
    return rep


def print_table(results: Dict[str, Dict]) -> None:
    head = f"{'split':9s} {'windows':>8s} {'AUC':>6s} {'recall':>7s} {'false-alarm':>11s} {'F1':>6s} {'bal.acc':>8s} {'walk':>6s} {'sit':>6s} {'lie':>6s}"
    print(head)
    print("-" * len(head))
    for name, r in results.items():
        print(f"{name:9s} {r['n']:8d} {r['auc']:6.3f} {r['recall']:7.3f} {r['false_alarm_rate']:11.3f} {r['f1']:6.3f} "
              f"{r['balanced_acc']:8.3f} {r['recall_walking']:6.2f} {r['recall_sitting']:6.2f} {r['recall_lying']:6.2f}")


def run_evaluation(model, cfg, threshold: float, data_root: str, device, splits: List[str], far: float = 0.0,
                   smooth: int = 1, batch: int = 64, workers: int = 0, stride: int = 100) -> Dict[str, Dict]:
    split_seqs = official_split(find_sequences(data_root))
    if far > 0:                                                    # threshold from VALIDATION empty windows only
        score, y, _, _ = score_split(model, cfg, split_seqs["val"], device, batch, workers, stride, smooth)
        threshold = threshold_at_far(y, score, far)
        print(f"[eval] threshold for <= {far:.0%} false alarms on validation: {threshold:.3f}")
    results = {}
    for name in splits:
        if not split_seqs.get(name):
            print(f"[eval] split '{name}' has no recordings in this folder, skipped")
            continue
        results[name] = evaluate_split(model, cfg, threshold, split_seqs[name], device, batch, workers, stride, smooth)
    print_table(results)
    if cfg["task"] == "activity":
        for name, r in results.items():
            print(f"[{name}] activity accuracy {r['activity']['accuracy']:.3f}, macro-F1 {r['activity']['macro_f1']:.3f}, "
                  f"per-class recall {np.round(r['activity']['per_class_recall'], 2).tolist()}")
    return results


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--data", required=True, help="folder containing d1, d2, d3")
    ap.add_argument("--splits", nargs="*", default=["val", "test_d1", "test_d2", "test_d3"])
    ap.add_argument("--threshold", type=float, default=None, help="override the saved threshold")
    ap.add_argument("--far", type=float, default=0.0, help="pick the threshold for this false-alarm rate on validation")
    ap.add_argument("--smooth", type=int, default=1)
    ap.add_argument("--stride", type=int, default=100)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--json", help="write the results to this file")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, cfg, threshold = load_checkpoint(args.ckpt, device)
    if args.threshold is not None:
        threshold = args.threshold
    print(f"[eval] task={cfg['task']} window={cfg['window']} norm={cfg['norm']} threshold={threshold:.3f} smooth={args.smooth}")
    results = run_evaluation(model, cfg, threshold, args.data, device, args.splits, args.far, args.smooth,
                             args.batch, args.workers, args.stride)
    if args.json:
        with open(args.json, "w") as f:
            json.dump(results, f, indent=2)
        print(f"[eval] results -> {args.json}")


if __name__ == "__main__":
    main()