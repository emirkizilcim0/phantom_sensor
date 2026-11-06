"""
train_human_detector.py: train the CSI human detector on the 3DO dataset.
Includes hard negative training (device interference) and safe 1D augmentations.
"""

from __future__ import annotations
import argparse
import os
import tempfile
import time
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import ConcatDataset, DataLoader, Subset

from csi_datasets import (
    WindowDataset as BaseWindowDataset, compute_global_stats, find_sequences, 
    load_sequence, official_split, N_SC, normalize_window
)
from evaluate_human_detection import run_evaluation
from human_detector import HumanDetector, best_threshold, binary_report, multiclass_report, predict, roc_auc, save_checkpoint


class SafeAugmentedDataset(BaseWindowDataset):
    """Applies safe 1D augmentations AFTER normalization to simulate domain shifts."""
    def __init__(self, *args, **kwargs):
        # Pop the seed so it doesn't get passed to the parent WindowDataset
        self.seed = kwargs.pop("seed", 0)
        self.epoch = 0
        super().__init__(*args, **kwargs)

    def set_epoch(self, epoch: int) -> None:
        # Without this, seed + i gave every window the SAME augmentation in every epoch.
        self.epoch = epoch

    def __getitem__(self, i: int):
        si, st = self.index[i]
        w = self.seqs[si].amp[st:st + self.window]
        x = normalize_window(w, self.norm, self.stats) # [52, T]
        
        if self.augment:
            # Reproducible per (seed, epoch, window) but different every epoch
            rng = np.random.default_rng([self.seed, self.epoch, i])
            
            # 1. randomAmplitude (Global Gain) - explicitly cast to float32
            x = x * np.float32(rng.uniform(0.8, 1.2))
            
            # 2. randomContrast (Per-subcarrier scaling) - explicitly cast to float32
            x = x * rng.uniform(0.85, 1.15, size=(N_SC, 1)).astype(np.float32)
            
            # 3. Safe Time Shift (Edge padding instead of np.roll)
            shift = rng.integers(-20, 21)
            if shift > 0:
                x = np.pad(x, ((0, 0), (shift, 0)), mode='edge')[:, :self.window]
            elif shift < 0:
                x = np.pad(x, ((0, 0), (0, -shift)), mode='edge')[:, -self.window:]
                
            # 4. Additive Noise
            x = x + rng.normal(0, 0.03, x.shape).astype(np.float32)
            
            # 5. Subcarrier Dropout
            if rng.random() < 0.2:
                x[rng.integers(0, N_SC), :] = 0.0
                
        # --- FIX: Force the final array to be float32 ---
        x = x.astype(np.float32)
        x = x[None] # [1, 52, T]
        
        y = int(self.labels[i])
        return (torch.from_numpy(x), y) if torch is not None else (x, y)


def hard_negative_windows(ds, hn_names, window: int, frac: float, gap: int):
    """Split window indices of `ds` into (train_ok, held_out).
    Windows from hard-negative sequences that start in the last `frac` of the recording are held out for
    validation; windows that would overlap that region (within `gap` packets) are dropped from training."""
    index = np.asarray(ds.index)
    train_ok, held = [], []
    for i, (si, st) in enumerate(index):
        seq = ds.seqs[int(si)]
        if frac > 0 and seq.name in hn_names:
            cut = int(len(seq.amp) * (1.0 - frac))
            if st >= cut:
                held.append(i)
                continue
            if st + window > cut - gap:
                continue
        train_ok.append(i)
    return np.asarray(train_ok, dtype=np.int64), np.asarray(held, dtype=np.int64)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="folder containing d1, d2, d3")
    ap.add_argument("--task", choices=["presence", "activity"], default="presence")
    ap.add_argument("--norm", choices=["rel", "global", "none"], default="rel")
    ap.add_argument("--window", type=int, default=200)
    ap.add_argument("--stride", type=int, default=25)
    ap.add_argument("--eval-stride", type=int, default=100)
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--hard-negatives", nargs="*", default=["d2/b2", "d3/b2"],
                    help="device-interference recordings; must match the localizer's --hard-negatives")
    ap.add_argument("--hn-val-frac", type=float, default=0.2,
                    help="last fraction of each hard negative held out for validation/threshold (0 = train on all)")
    ap.add_argument("--out", default="human_detector.pt")
    args = ap.parse_args()

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    all_seqs = find_sequences(args.data)
    seqs_by_name = {s.name: s for s in all_seqs}
    
    # 1. Get the official split
    split = official_split(all_seqs)
    train_seqs = list(split["train"])
    val_seqs = list(split["val"])
    
    # 2. Inject Hard Negatives into Training (Domain Adaptation)
    hard_negatives = list(args.hard_negatives or [])
    for hn in hard_negatives:
        if hn in seqs_by_name:
            print(f"[data] Adding hard negative to training: {hn}")
            train_seqs.append(seqs_by_name[hn])
            
    print(f"[data] Training on {len(train_seqs)} sequences. Validation on {len(val_seqs)}.")
    hn_set = set(hard_negatives)
    test_seqs = [s for s in split["test_d2"] + split["test_d3"] if s.name not in hn_set]
    print(f"[test] Unseen sequences remaining for evaluation: {len(test_seqs)} "
          f"(hard negatives excluded; make sure evaluate_human_detection excludes them too)")

    for s in train_seqs + val_seqs:
        load_sequence(s)
    stats = compute_global_stats(train_seqs) if args.norm == "global" else None

    # 3. Use custom safe dataset
    ds_tr = SafeAugmentedDataset(train_seqs, args.window, args.stride, args.task, args.norm, stats, augment=True, seed=args.seed)
    ds_va = BaseWindowDataset(val_seqs, args.window, args.eval_stride, args.task, args.norm, stats)

    # 4. Hard negatives: train on the early part, validate (and pick the threshold) on the late part,
    #    so the operating threshold is chosen on data that actually contains device interference.
    hn_used = {n for n in hard_negatives if n in seqs_by_name}
    train_idx, hn_held = hard_negative_windows(ds_tr, hn_used, args.window, args.hn_val_frac, gap=args.window)
    ds_hn = BaseWindowDataset([seqs_by_name[n] for n in sorted(hn_used)], args.window, args.eval_stride, args.task, args.norm, stats) if hn_used else None
    hn_val_idx = np.asarray([], dtype=np.int64)
    if ds_hn is not None and args.hn_val_frac > 0:
        hn_val_idx = np.asarray([i for i, (si, st) in enumerate(np.asarray(ds_hn.index))
                                 if st >= int(len(ds_hn.seqs[int(si)].amp) * (1.0 - args.hn_val_frac))], dtype=np.int64)
    train_set = Subset(ds_tr, train_idx)
    if len(hn_val_idx):
        val_set = ConcatDataset([ds_va, Subset(ds_hn, hn_val_idx)])
        val_labels = np.concatenate([np.asarray(ds_va.labels), np.asarray(ds_hn.labels)[hn_val_idx]])
    else:
        val_set, val_labels = ds_va, np.asarray(ds_va.labels)
    print(f"[data] hard negatives {sorted(hn_used)}: {len(hn_held)} windows held out of train, {len(hn_val_idx)} added to validation")

    train_labels = np.asarray(ds_tr.labels)[train_idx]
    counts = np.bincount(train_labels, minlength=ds_tr.n_classes)
    print(f"[data] train windows {len(train_set)} (class counts {counts.tolist()}), val windows {len(val_set)}")
    weights = counts.sum() / (ds_tr.n_classes * np.maximum(counts, 1))

    loader_tr = DataLoader(train_set, batch_size=args.batch, shuffle=True, num_workers=args.workers, drop_last=True)
    loader_va = DataLoader(val_set, batch_size=args.batch, shuffle=False, num_workers=args.workers)
    steps = len(loader_tr)

    model = HumanDetector(ds_tr.n_classes, in_channels=1).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=args.epochs * steps)
    crit = nn.CrossEntropyLoss(weight=torch.tensor(weights, dtype=torch.float32, device=device))
    print(f"[model] {sum(p.numel() for p in model.parameters()):,} parameters on {device}")

    config = {"window": args.window, "stride": args.stride, "task": args.task, "norm": args.norm,
              "n_classes": ds_tr.n_classes, "seed": args.seed, "stats": stats,
              "hard_negatives": sorted(hn_used), "hn_val_frac": args.hn_val_frac}
    best_metric, best_thr = -np.inf, 0.5
    y_val_pres = (val_labels > 0).astype(int)

    for epoch in range(1, args.epochs + 1):
        ds_tr.set_epoch(epoch)
        model.train()
        t0, total = time.time(), 0.0
        for step, (x, y) in enumerate(loader_tr):
            x, y = x.to(device), y.to(device)
            loss = crit(model(x), y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            sched.step()
            total += float(loss)

        probs, _ = predict(model, loader_va, device)
        score = 1.0 - probs[:, 0]
        auc = roc_auc(y_val_pres, score)
        thr = best_threshold(y_val_pres, score)
        rep = binary_report(y_val_pres, score, thr)
        metric = auc if args.task == "presence" else multiclass_report(val_labels, probs.argmax(1), 4)["macro_f1"]
        
        print(f"epoch {epoch:02d} | {time.time() - t0:5.0f}s | loss {total / steps:.3f} | val AUC {auc:.3f} "
              f"recall {rep['recall']:.3f} false-alarm {rep['false_alarm_rate']:.3f} F1 {rep['f1']:.3f} (thr {thr:.2f})")
        
        if np.nan_to_num(metric, nan=-1.0) > best_metric:
            best_metric, best_thr = float(np.nan_to_num(metric, nan=-1.0)), thr
            save_checkpoint(args.out, model, config, thr)
            print(f"          saved best -> {args.out}")

    print(f"[train] best validation metric {best_metric:.3f}, threshold {best_thr:.2f}")

if __name__ == "__main__":
    main()