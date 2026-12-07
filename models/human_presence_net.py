"""Human presence network: is someone in the area?

Input every LiDAR scan: the frame described in models/tracking_common.py (a live map from the robot's
own scans, what the LiDAR sees now, the DR-SPAAM network's person candidates, robot, Tx and link, plus
the reference-free Wi-Fi features while the robot is still). Nothing about the building is known
beforehand. A convolutional encoder and a ConvGRU memory (the same
idea as Deep Tracking, Ondruska & Posner 2016) keep what was seen before. Global average and max
pooling of both the memory and the current frame's features feed a small classifier with three
outputs:

    P(nobody)   P(person LoS: LiDAR can see them)   P(person NLoS: behind a wall or obstacle)

Decision (made by the network's probabilities): a person is reported when 1 - P(nobody) is at least the
threshold chosen on the validation missions (the most people found while at most 10% of the time with
nobody there is reported as a person). The LoS / NLoS outputs are trained as a helper task; at run time
LoS or NLoS is decided by the localization network at the person's position.

    python -m models.human_presence_net train
    python -m models.human_presence_net evaluate
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from models.tracking_common import (DEVICE_STOPS, SCAN_S, TEST, TRAIN, VALIDATION, VEC_DIM, Recurrent, adapt_wifi_only,
                                    just_left, load, run_sequence, sample_batch)

CHECKPOINT = Path("slam_out/human_presence_net.pt")
KIND = "human_presence_net_v4"
BURN_IN = 16                     # first steps of a training span have no memory yet: no loss there


class PresenceNet(nn.Module):
    def __init__(self, width=32, vec_dim=VEC_DIM):
        super().__init__()
        self.rec = Recurrent(width, vec_dim)
        self.head = nn.Sequential(nn.Linear(4 * width + vec_dim, 64), nn.ReLU(), nn.Dropout(0.2), nn.Linear(64, 3))

    def forward(self, grids, vecs, h=None):
        now, mem = [], []
        for t in range(grids.shape[1]):                      # current-frame features and the memory
            x = self.rec.encoder(grids[:, t], vecs[:, t])
            h = self.rec.gru(x, h)
            now.append(torch.cat([x.mean((-1, -2)), x.amax((-1, -2))], -1))
            mem.append(torch.cat([h.mean((-1, -2)), h.amax((-1, -2))], -1))
        pooled = torch.cat([torch.stack(now, 1), torch.stack(mem, 1), vecs], -1)
        return self.head(pooled), h

    @staticmethod
    def crop(out, *_):
        return out


class HumanPresence:
    """Runtime wrapper: one step per LiDAR scan, memory kept between calls."""

    def __init__(self, checkpoint=CHECKPOINT):
        cfg = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if cfg.get("kind") != KIND:
            raise ValueError(f"{checkpoint} is not a presence-network checkpoint")
        self.net = PresenceNet(cfg["width"]).eval()
        self.net.load_state_dict(cfg["weights"])
        self.threshold = float(cfg["threshold"])
        self.state = None

    def reset(self):
        self.state = None

    @torch.no_grad()
    def step(self, grid, vec):
        """grid [10, H, W] (already placed in a canvas), vec [12] -> probabilities (nobody, LoS, NLoS)."""
        logits, self.state = self.net(torch.from_numpy(grid)[None, None], torch.from_numpy(vec)[None, None], self.state)
        return logits[0, 0].softmax(-1).numpy()

    def decide(self, probs):
        """True when a person is reported."""
        return bool(1 - probs[0] >= self.threshold)


# --------------------------------------------------------------------------- training / evaluation
def probabilities(net, mission, device, prior=0):
    return run_sequence(net, mission, device, prior).float().softmax(-1).numpy()


MAX_FALSE_REPORTS = 0.10       # operating point: at most 10% of nobody-time reported as a person (validation)


def best_threshold(probs, cls, max_false=None):
    """Balanced accuracy (checkpoint choice), or with ``max_false``: the threshold that finds the most
    people while reporting a person in at most that share of the time nobody is there."""
    grid = np.round(np.arange(0.05, 0.996, 0.005), 3)
    rows = [scores(probs, cls, th) for th in grid]
    if max_false is not None:
        ok = [i for i, r in enumerate(rows) if r["person_reported_when_nobody"] <= max_false]
        if ok:
            return float(grid[max(ok, key=lambda i: rows[i]["person_found_when_present"])])
    return float(grid[int(np.argmax([r["balanced_accuracy"] for r in rows]))])


def selection(probs, cls):
    """Presence balanced accuracy at the mission's best threshold (the checkpoint uses the worst mission)."""
    return scores(probs, cls, best_threshold(probs, cls))["balanced_accuracy"]


def scores(probs, cls, threshold):
    present = 1 - probs[:, 0] >= threshold
    los = probs[:, 1] >= probs[:, 2]
    truth = cls > 0

    def rate(mask, cond):
        return round(float(np.mean(cond[mask])), 4) if mask.any() else None
    return dict(steps=len(cls), person_found_when_present=rate(truth, present),
                person_reported_when_nobody=rate(~truth, present),
                balanced_accuracy=round(0.5 * (np.mean(present[truth]) + np.mean(~present[~truth])), 4)
                if truth.any() and (~truth).any() else None,
                los_called_when_los=rate((cls == 1) & present, los), nlos_called_when_nlos=rate((cls == 2) & present, ~los),
                nlos_reported_when_nlos=rate(cls == 2, present & ~los), los_reported_when_los=rate(cls == 1, present & los))


def train(args):
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_set, val_set = load(TRAIN, devices=DEVICE_STOPS), load(VALIDATION, devices=DEVICE_STOPS)
    print("training missions:", [m.name for m in train_set], "| validation:", [m.name for m in val_set], flush=True)
    counts = np.bincount(np.concatenate([m.cls for m in train_set]), minlength=3).astype(float)
    weight = torch.tensor(np.sqrt(counts.sum() / (3 * counts)), dtype=torch.float32, device=device)  # soft re-weighting
    print("class shares (nobody, LoS, NLoS):", np.round(counts / counts.sum(), 3).tolist(), flush=True)
    net = PresenceNet(args.width).to(device)
    best, t0 = None, time.time()
    if args.resume:                        # continue an earlier run; it stays the answer unless validation improves
        net.load_state_dict(torch.load(args.resume, map_location="cpu", weights_only=True)["weights"])
        net.eval()
        score = float(min(selection(p, c) for p, c in [(probabilities(net, m, device), m.cls) for m in val_set]))
        best = (score, {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}, 0)
        print(f"resumed {args.resume}: worst validation balanced accuracy {score:.3f}", flush=True)
    if args.adapt_wifi:              # also the classifier's direct Wi-Fi inputs (the last VEC_DIM columns)
        lin = net.head[0]
        cols = lin.weight.shape[1]
        opt = torch.optim.AdamW(adapt_wifi_only(net, [(lin.weight, cols - VEC_DIM, cols - 1)]), lr=args.lr,
                                weight_decay=0.0)
        print("training only the Wi-Fi input weights", flush=True)
    elif args.train_memory:              # the sensor-reading encoder stays as it is; memory and outputs learn
        for p in net.rec.encoder.parameters():
            p.requires_grad_(False)
        opt = torch.optim.AdamW([p for p in net.parameters() if p.requires_grad], lr=args.lr, weight_decay=1e-3)
        print("training only the memory (ConvGRU) and the output head", flush=True)
    else:
        opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=args.steps,
                                                pct_start=0.1 if args.resume else 0.3)
    for step in range(args.steps):
        net.train()
        grids, vecs, cls, *_ = sample_batch(train_set, rng, args.batch, args.length * args.chunks)
        h, L = None, args.length
        opt.zero_grad()
        for c in range(args.chunks):                       # long memory: carried across consecutive spans
            sl = slice(c * L, (c + 1) * L)
            burn = BURN_IN if c == 0 else 0
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                logits, h = net(grids[:, sl].to(device), vecs[:, sl].to(device), h)
            c_ = cls[:, sl].to(device)
            # frames right after the person left weigh --left-weight times more (1 = plain weighted cross-entropy)
            fw = 1 + (args.left_weight - 1) * just_left(c_, round(args.left_seconds / SCAN_S)).float()
            ce = nn.functional.cross_entropy(logits.float().flatten(0, 1), c_.flatten(), weight=weight,
                                             reduction="none").view_as(fw)
            loss = (ce[:, burn:] * fw[:, burn:]).sum() / (weight[c_][:, burn:] * fw[:, burn:]).sum()
            (loss / args.chunks).backward()
            h = h.detach()
        nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        sched.step()
        if (step + 1) % args.eval_every == 0 or step == args.steps - 1:
            net.eval()
            val = [(probabilities(net, m, device), m.cls) for m in val_set]
            score = float(min(selection(p, c) for p, c in val))
            print(f"  step {step + 1:5d}  train loss {loss.item():.3f}  worst validation mission: balanced "
                  f"presence accuracy {score:.3f}  ({time.time() - t0:.0f} s)", flush=True)
            if best is None or score > best[0]:
                best = (score, {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}, step + 1)
    net.load_state_dict(best[1])
    net.eval()
    val = [(probabilities(net, m, device), m.cls) for m in val_set]
    probs, cls = np.concatenate([p for p, _ in val]), np.concatenate([c for _, c in val])
    threshold = best_threshold(probs, cls, MAX_FALSE_REPORTS)
    args.checkpoint.parent.mkdir(parents=True, exist_ok=True)
    torch.save(dict(kind=KIND, width=args.width, weights=best[1], threshold=threshold, best_step=best[2],
                    train=TRAIN, validation=VALIDATION), args.checkpoint)
    print(f"saved {args.checkpoint} (step {best[2]}), threshold {threshold}; validation:",
          scores(probs, cls, threshold), flush=True)


def evaluate(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = HumanPresence(args.checkpoint)
    net = model.net.to(device)
    report = dict(checkpoint=str(args.checkpoint), threshold=model.threshold,
                  note="True patrol poses, SLAM mapping-run map; the full replay (slam/robot_rx_slam.py) uses SLAM poses.",
                  results={})
    for m in load(VALIDATION + TEST):
        report["results"][m.name] = scores(probabilities(net, m, device), m.cls, model.threshold)
        print(m.name, report["results"][m.name], flush=True)
    out = args.checkpoint.with_suffix(".evaluation.json")
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"saved {out}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("mode", choices=("train", "evaluate"))
    parser.add_argument("--checkpoint", type=Path, default=CHECKPOINT)
    parser.add_argument("--steps", type=int, default=3000)
    parser.add_argument("--batch", type=int, default=3)
    parser.add_argument("--length", type=int, default=96, help="steps per training span (5.5 steps per second)")
    parser.add_argument("--width", type=int, default=32)
    parser.add_argument("--eval-every", type=int, default=250)
    parser.add_argument("--resume", type=Path, help="continue training from this checkpoint")
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--seed", type=int, default=3)
    parser.add_argument("--adapt-wifi", action="store_true", help="with --resume: train only the Wi-Fi input weights")
    parser.add_argument("--chunks", type=int, default=1, help="consecutive spans per example, memory carried across")
    parser.add_argument("--train-memory", action="store_true", help="freeze the encoder; train memory and outputs")
    parser.add_argument("--left-weight", type=float, default=1.0, help="weight of the 'person just left' frames")
    parser.add_argument("--left-seconds", type=float, default=4.0, help="how long after leaving counts as 'just left'")
    args = parser.parse_args()
    torch.set_num_threads(8)
    train(args) if args.mode == "train" else evaluate(args)


if __name__ == "__main__":
    main()
