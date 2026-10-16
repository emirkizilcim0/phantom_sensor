"""
train_human_detector.py: train the CSI human detector (person vs empty room) on the 3DO ESP32 through-wall dataset.

    python train_human_detector.py --data data/3DO                       # presence (2 classes), full training
    python train_human_detector.py --data data/3DO --task activity       # background/walking/sitting/lying
    python train_human_detector.py --data data/3DO --epochs 3 --max-steps 50   # quick CPU check
    python train_human_detector.py --fake                                 # offline dry run on generated fake data

Training uses day 1 only (recordings 1-3 + b1); recording 4 + b2 of day 1 is the validation set that chooses the best epoch and
the decision threshold; everything else (day 1 recording 5, days 2 and 3) is only used by evaluate_human_detector.py,
which this script also runs once at the end.
"""

from __future__ import annotations

import argparse
import os
import tempfile
import time

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from csi_datasets import (WindowDataset, compute_global_stats, find_sequences, load_sequence, make_fake_3do,
                          official_split)
from evaluate_human_detection import run_evaluation
from human_detector import HumanDetector, best_threshold, binary_report, multiclass_report, predict, roc_auc, save_checkpoint


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", help="folder containing d1, d2, d3 (the extracted 3DO dataset)")
    ap.add_argument("--fake", action="store_true", help="generate a tiny fake 3DO-shaped dataset and use it")
    ap.add_argument("--task", choices=["presence", "activity"], default="presence")
    ap.add_argument("--norm", choices=["rel", "global", "none"], default="rel")
    ap.add_argument("--window", type=int, default=200, help="packets per window (~2 s at 100 packets/s)")
    ap.add_argument("--stride", type=int, default=25, help="training window stride")
    ap.add_argument("--eval-stride", type=int, default=100)
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--max-steps", type=int, default=0, help="limit batches per epoch (0 = all)")
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="human_detector.pt")
    ap.add_argument("--skip-test", action="store_true", help="do not run the final evaluation")
    args = ap.parse_args()

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    root = args.data
    if args.fake:
        root = tempfile.mkdtemp(prefix="fake3do_")
        make_fake_3do(root, n=args.window * 4)
        print(f"[data] fake dataset in {root}")
    if not root:
        ap.error("give --data <folder with d1,d2,d3> (or --fake)")

    split = official_split(find_sequences(root))
    train_seqs, val_seqs = split["train"], split["val"]
    for s in train_seqs + val_seqs:
        load_sequence(s)
    stats = compute_global_stats(train_seqs) if args.norm == "global" else None

    ds_tr = WindowDataset(train_seqs, args.window, args.stride, args.task, args.norm, stats, augment=True)
    ds_va = WindowDataset(val_seqs, args.window, args.eval_stride, args.task, args.norm, stats)
    counts = np.bincount(ds_tr.labels, minlength=ds_tr.n_classes)
    print(f"[data] train windows {len(ds_tr)} (class counts {counts.tolist()}), val windows {len(ds_va)}")
    weights = counts.sum() / (ds_tr.n_classes * np.maximum(counts, 1))          # balance empty vs person windows

    loader_tr = DataLoader(ds_tr, batch_size=args.batch, shuffle=True, num_workers=args.workers, drop_last=True)
    loader_va = DataLoader(ds_va, batch_size=args.batch, shuffle=False, num_workers=args.workers)
    steps = min(len(loader_tr), args.max_steps) if args.max_steps else len(loader_tr)

    model = HumanDetector(ds_tr.n_classes, in_channels=1).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=args.epochs * steps)
    crit = nn.CrossEntropyLoss(weight=torch.tensor(weights, dtype=torch.float32, device=device))
    print(f"[model] {sum(p.numel() for p in model.parameters()):,} parameters on {device}")

    config = {"window": args.window, "stride": args.stride, "task": args.task, "norm": args.norm,
              "n_classes": ds_tr.n_classes, "seed": args.seed, "stats": stats}
    best_metric, best_thr = -np.inf, 0.5
    y_val_pres = (ds_va.labels > 0).astype(int)

    for epoch in range(1, args.epochs + 1):
        model.train()
        t0, total = time.time(), 0.0
        for step, (x, y) in enumerate(loader_tr):
            if step >= steps:
                break
            x, y = x.to(device), y.to(device)
            loss = crit(model(x), y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            sched.step()
            total += float(loss)

        probs, _ = predict(model, loader_va, device)
        score = 1.0 - probs[:, 0]                                   # P(person)
        auc = roc_auc(y_val_pres, score)
        thr = best_threshold(y_val_pres, score)
        rep = binary_report(y_val_pres, score, thr)
        metric = auc if args.task == "presence" else multiclass_report(ds_va.labels, probs.argmax(1), 4)["macro_f1"]
        print(f"epoch {epoch:02d} | {time.time() - t0:5.0f}s | loss {total / steps:.3f} | val AUC {auc:.3f} "
              f"recall {rep['recall']:.3f} false-alarm {rep['false_alarm_rate']:.3f} F1 {rep['f1']:.3f} (thr {thr:.2f})")
        if np.nan_to_num(metric, nan=-1.0) > best_metric:
            best_metric, best_thr = float(np.nan_to_num(metric, nan=-1.0)), thr
            save_checkpoint(args.out, model, config, thr)
            print(f"          saved best -> {args.out}")

    print(f"[train] best validation metric {best_metric:.3f}, threshold {best_thr:.2f}")
    if not args.skip_test:
        from human_detector import load_checkpoint
        model, cfg, thr = load_checkpoint(args.out, device)
        print("\n[test] held-out evaluation (test_d2 / test_d3 are OTHER days: the honest numbers)")
        run_evaluation(model, cfg, thr, root, device, ["val", "test_d1", "test_d2", "test_d3"], batch=args.batch,
                       workers=args.workers, stride=args.eval_stride)


if __name__ == "__main__":
    main()