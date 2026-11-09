"""
train_dat_offline.py: Domain-Adaptive Training of the HumanDetector and CsiLocalizer on Sionna data.

Fixes vs. the previous version:
  * shuffled mini-batches (it trained batch-size 1 on data sorted 200 empties -> 240 humans, which drifts the
    weights and the BatchNorm statistics to "always present" at the end of every epoch);
  * detector uses its own checkpoint's window/norm/stats (it hard-coded 100 / 'rel' while the detector is trained on 200);
  * (52, T) layout handled through sionna_common (the old (T, 52) assumption silently swapped the axes);
  * train / val / test split by position, so you can see real generalisation;
  * the operating thresholds are RE-CALIBRATED on validation data and written into the checkpoints
    (before, the stale 3DO thresholds were carried over, or dropped);
  * checkpoints are tagged domain='sionna' so the simulator knows the localizer already outputs Sionna coordinates.
"""
import argparse
import copy
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

root_dir = Path(__file__).resolve().parent.parent
sys.path.append(str(root_dir))
sys.path.append(str(root_dir / "models"))

from models.train_localization import (CsiLocalizer, Frame, best_threshold, csi_features, decode, error_stats,
                                       localization_loss, presence_report, roc_auc)
from simulation.sionna_common import NNDetector, amplitude_report, fit_adapter, load_ckpt, load_sionna, split_indices


def batches(idx, bs, rng=None):
    idx = rng.permutation(idx) if rng is not None else np.asarray(idx)
    for b in range(0, len(idx), bs):
        chunk = idx[b:b + bs]
        if len(chunk) >= 2:          # BatchNorm in train mode wants >1 sample
            yield chunk


def train_detector(args, device, csi_rx, presence, splits, adapter, rng):
    det = NNDetector(args.det_ckpt, device)
    model = det.model
    feats = lambda idx: np.stack([det.features(adapter.adapt(csi_rx[i], det.window)) for i in idx])

    def score(idx):
        model.eval()
        return np.concatenate([det.prob(feats(c)) for c in batches_all(idx, 64)])

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr_det, weight_decay=1e-4)
    crit = nn.CrossEntropyLoss()
    va, best_auc, best_state, best_thr = splits["val"], -1.0, None, 0.5
    for ep in range(1, args.epochs + 1):
        model.train()
        tot, n = 0.0, 0
        for idx in batches(splits["train"], args.batch, rng):
            x = torch.from_numpy(feats(idx)).to(device)
            y = torch.from_numpy(presence[idx]).long().to(device)
            loss = crit(model(x), y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            tot += loss.item() * len(idx); n += len(idx)
        s = score(va)
        auc, thr = roc_auc(presence[va], s), best_threshold(presence[va], s)
        r = presence_report(presence[va], s, thr)
        print(f"[det] epoch {ep:02d} loss {tot / max(n, 1):.3f} | val AUC {auc:.3f} recall {r['recall']:.2f} false-alarm {r['false_alarm']:.2f} (thr {thr:.2f})")
        if np.nan_to_num(auc, nan=-1) > best_auc:
            best_auc, best_thr, best_state = float(np.nan_to_num(auc, nan=-1)), thr, copy.deepcopy(model.state_dict())
    model.load_state_dict(best_state)
    te = splits["test"]
    s = score(te)
    r = presence_report(presence[te], s, best_thr)
    print(f"[det] TEST AUC {r['auc']:.3f} recall {r['recall']:.3f} false-alarm {r['false_alarm']:.3f} at thr {best_thr:.2f}")

    cfg = {**det.ck["config"], "threshold": best_thr, "domain": "sionna"}
    out = {**det.ck, "model": best_state, "config": cfg, "threshold": best_thr}   # keep any other keys the repo's loader expects
    for k in ("thr", "best_threshold"):
        if k in out:
            out[k] = best_thr
    torch.save(out, args.det_out)
    print(f"[det] saved {args.det_out}")


def batches_all(idx, bs):
    idx = np.asarray(idx)
    for b in range(0, len(idx), bs):
        yield idx[b:b + bs]


def train_localizer(args, device, csi_rx, presence, xy_true, splits, adapter, bg, rng):
    ck = load_ckpt(args.loc_ckpt, device)
    window = int(ck["config"]["window"])
    frame = Frame(args.cx, args.cy, args.half, 64)
    net = CsiLocalizer(frame.grid).to(device)
    if not args.scratch:
        net.load_state_dict(ck["model"])
    feats = lambda idx: np.stack([csi_features(adapter.adapt(csi_rx[i], window), bg) for i in idx])

    @torch.no_grad()
    def predict(idx):
        net.eval()
        probs, xys = [], []
        for c in batches_all(idx, 64):
            logits, pres = net(torch.from_numpy(feats(c)).to(device))
            probs.append(torch.sigmoid(pres).cpu().numpy()); xys.append(decode(logits, frame))
        return np.concatenate(probs), np.concatenate(xys)

    tr = splits["train"]
    n_pos, n_neg = int(presence[tr].sum()), int((1 - presence[tr]).sum())
    pos_weight = min(n_neg / max(n_pos, 1), 5.0)
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr_loc, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    va, best, best_state, best_thr = splits["val"], float("inf"), None, 0.5
    for ep in range(1, args.epochs + 1):
        net.train()
        tot, n = 0.0, 0
        for idx in batches(tr, args.batch, rng):
            x = torch.from_numpy(feats(idx)).to(device)
            present = torch.from_numpy(presence[idx].astype(np.float32)).to(device)
            xy = torch.from_numpy(xy_true[idx]).to(device)
            logits, pres = net(x)
            loss, _ = localization_loss(logits, pres, present, xy, frame, args.sigma, pos_weight)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 5.0)
            opt.step()
            tot += loss.item() * len(idx); n += len(idx)
        sched.step()
        p, xy_hat = predict(va)
        pm = presence[va] == 1
        err = np.linalg.norm(xy_hat - xy_true[va], axis=1)[pm]
        auc, thr = roc_auc(presence[va], p), best_threshold(presence[va], p)
        med = float(np.median(err)) if len(err) else float("inf")
        print(f"[loc] epoch {ep:02d} loss {tot / max(n, 1):.3f} | val presence AUC {auc:.3f} | val position error median {med:.2f} m")
        score = med if np.nan_to_num(auc, nan=0) > 0.9 else med + 10
        if score < best:
            best, best_thr, best_state = score, thr, copy.deepcopy(net.state_dict())
    net.load_state_dict(best_state)
    te = splits["test"]
    p, xy_hat = predict(te)
    pm = presence[te] == 1
    r = presence_report(presence[te], p, best_thr)
    e = error_stats(np.linalg.norm(xy_hat - xy_true[te], axis=1)[pm])
    base = error_stats(np.linalg.norm(xy_true[te][pm] - xy_true[tr][presence[tr] == 1].mean(0), axis=1))
    print(f"[loc] TEST presence AUC {r['auc']:.3f} recall {r['recall']:.3f} false-alarm {r['false_alarm']:.3f}")
    print(f"[loc] TEST position error median {e['median']:.2f} m mean {e['mean']:.2f} m p90 {e['p90']:.2f} m "
          f"| always-predict-the-mean baseline: median {base['median']:.2f} m")
    cfg = {**ck["config"], "frame": frame.to_dict(), "threshold": float(best_thr), "domain": "sionna"}
    torch.save({"model": best_state, "config": cfg}, args.loc_out)
    print(f"[loc] saved {args.loc_out}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="datasets/sionna_results/synthetic_csi_dataset.npz")
    ap.add_argument("--det-ckpt", default="human_detector_rba.pt")
    ap.add_argument("--loc-ckpt", default="localization_3do_rba.pt")
    ap.add_argument("--det-out", default="human_detector_sionna_dat.pt")
    ap.add_argument("--loc-out", default="localization_sionna_dat.pt")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr-det", type=float, default=1e-4)
    ap.add_argument("--lr-loc", type=float, default=3e-4)
    ap.add_argument("--sigma", type=float, default=0.5)
    ap.add_argument("--cx", type=float, default=4.0); ap.add_argument("--cy", type=float, default=3.0)
    ap.add_argument("--half", type=float, default=4.0)
    ap.add_argument("--scratch", action="store_true", help="re-initialise the localizer (the room geometry is very different from 3DO)")
    ap.add_argument("--rx", type=int, default=0)
    ap.add_argument("--only", choices=["both", "det", "loc"], default="both")
    ap.add_argument("--noise", type=float, default=0.02); ap.add_argument("--agc", type=float, default=0.01)
    ap.add_argument("--strength", type=float, default=1.0, help="scale of the simulated person's effect")
    ap.add_argument("--hop", type=int, default=50, help="packets between training windows")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    csi_rx, presence, xy_true, groups = load_sionna(args.data, args.rx, args.strength, hop=args.hop, return_groups=True)
    amplitude_report(csi_rx, presence)
    splits = split_indices(presence, xy_true, args.seed, groups=groups)
    print({k: f"{len(v)} (present {int(presence[v].sum())})" for k, v in splits.items()})
    adapter, bg = fit_adapter(csi_rx, presence, splits, noise=args.noise, agc=args.agc, seed=args.seed)

    if args.only in ("both", "det"):
        train_detector(args, device, csi_rx, presence, splits, adapter, rng)
    if args.only in ("both", "loc"):
        train_localizer(args, device, csi_rx, presence, xy_true, splits, adapter, bg, rng)


if __name__ == "__main__":
    main()