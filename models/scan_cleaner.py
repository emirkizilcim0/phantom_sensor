"""LiDAR scan cleaner: a small network that decides, beam by beam, whether a return is a real surface / person
or a false one (smoke, fog or dust right in front of the robot, sunlight or interference, a dirty or blocked
sensor, a mirror ghost). False returns are removed before SLAM, the person detector and the decision networks
see the scan, so the map stays clean in smoke.

No hand-made rule decides anything: the network learns it from simulated harsh conditions
(simulation/lidar_conditions.py). Its cues are geometry and time: smoke returns are close, scattered and
change every scan; walls and people are consistent from scan to scan.

Input per beam (360 beams, circular): log range of the current scan and of the two previous scans (rotated by
the robot's turn), the two range changes, and three "no return" flags. A 1D CNN with dilations sees about
+-60 degrees around each beam. Output: P(false return).

Training data: exact scans raycast on the training floor plans along the robots' real routes, with the
mission person plus 0-2 extra people (walking legs), under random conditions; truth per beam from the
simulator. Validation: validation missions under the fixed test conditions.

    python -m models.scan_cleaner_data         # data first (NumPy workers, written to D:/kiroshi_cache)
    python -m models.scan_cleaner train
    python -m models.scan_cleaner evaluate
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from simulation import lidar_conditions as lc

CHECKPOINT = Path("slam_out/scan_cleaner.pt")
KIND = "scan_cleaner_v1"
BEAMS = 360
CH = 8


# --------------------------------------------------------------------------- network
from models.scan_cleaner_data import CH, OUT, align, features  # noqa: E402


class CleanerNet(nn.Module):
    def __init__(self, width=48):
        super().__init__()
        layers, cin = [], CH
        for dil in (1, 2, 4, 8, 1):
            layers += [nn.Conv1d(cin, width, 5, padding=2 * dil, dilation=dil, padding_mode="circular"),
                       nn.GroupNorm(8, width), nn.ReLU()]
            cin = width
        self.net = nn.Sequential(*layers, nn.Conv1d(width, 1, 1))

    def forward(self, x):                      # [B, 8, 360] -> logits [B, 360]
        return self.net(x)[:, 0]


class ScanCleaner:
    """Runtime: call ``clean`` once per scan, in order (keeps the last two scans)."""

    def __init__(self, checkpoint=CHECKPOINT):
        cfg = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if cfg.get("kind") != KIND:
            raise ValueError(f"{checkpoint} is not a {KIND} checkpoint")
        self.net = CleanerNet(cfg["width"]).eval()
        self.net.load_state_dict(cfg["weights"])
        self.threshold = float(cfg["threshold"])
        self.reset()

    def reset(self):
        self.hist = []                         # [(regular scan, heading)]

    @torch.no_grad()
    def p_fake(self, ranges, heading):
        prev = self.hist[-2:] if self.hist else []
        get = lambda k: align(prev[k][0], heading - prev[k][1]) if len(prev) > -k - 1 else ranges
        x = features(ranges, get(-1), get(-2))
        self.hist = (self.hist + [(ranges, heading)])[-2:]
        return torch.sigmoid(self.net(torch.from_numpy(x)[None]))[0].numpy()

    def clean(self, ranges, heading):
        """Regular scan (m) -> (cleaned scan, removed mask, P(false) per beam)."""
        r = np.asarray(ranges, float)
        p = self.p_fake(r, heading)
        removed = (p >= self.threshold) & (r < lc.MAX_RANGE)
        return np.where(removed, lc.MAX_RANGE, r), removed, p


# --------------------------------------------------------------------------- training / evaluation
def beam_metrics(p, truth, threshold):
    live = truth >= 0
    fake = truth > 0
    pred = p >= threshold
    tp = (pred & fake & live).sum()
    return dict(fake_removed=float(tp / max(1, (fake & live).sum())),
                real_kept=float(((~pred) & (~fake) & live).sum() / max(1, ((~fake) & live).sum())),
                precision=float(tp / max(1, (pred & live).sum())))


def predict(net, X, device, bs=1024):
    out = []
    with torch.no_grad():
        for i in range(0, len(X), bs):
            out.append(torch.sigmoid(net(torch.from_numpy(X[i:i + bs]).to(device))).cpu().numpy())
    return np.concatenate(out)


def train(args):
    t0 = time.time()
    with np.load(OUT / "scan_cleaner_train.npz") as d:
        X, Y = d["X"], d["Y"]
    with np.load(OUT / "scan_cleaner_val.npz") as d:
        Xv, Yv = d["X"], d["Y"]
    print(f"data: train {len(X)} samples, validation {len(Xv)}; fake share {np.mean(Y > 0):.3f} ({time.time() - t0:.0f} s)", flush=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(3)
    rng = np.random.default_rng(3)
    net = CleanerNet(args.width).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=2e-3, total_steps=args.steps)
    pos_w = float(np.clip(np.mean(Y == 0) / max(np.mean(Y > 0), 1e-3), 1, 10))
    best, best_state = -1, None
    for step in range(args.steps):
        ids = rng.integers(len(X), size=args.batch)
        x = torch.from_numpy(X[ids]).to(device)
        y = torch.from_numpy(Y[ids].astype(np.int64)).to(device)
        live = y >= 0
        logit = net(x)
        target = (y > 0).float()
        w = torch.where(target > 0, pos_w, 1.0) * live
        loss = (nn.functional.binary_cross_entropy_with_logits(logit, target, reduction="none") * w).sum() / w.sum()
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        if step % 500 == 0 or step == args.steps - 1:
            net.eval()
            m = beam_metrics(predict(net, Xv, device), Yv, 0.5)
            net.train()
            score = m["fake_removed"] + 2 * m["real_kept"]
            if score > best:
                best, best_state = score, {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
            print(f"  step {step:5d} loss {loss.item():.4f} validation: fake removed {m['fake_removed']:.3f}, "
                  f"real kept {m['real_kept']:.4f} ({time.time() - t0:.0f} s)", flush=True)
    net.load_state_dict(best_state)
    net.eval()
    pv = predict(net, Xv, device)
    # threshold on validation: remove as many false returns as possible while keeping >= 99.5% of real ones
    grid = np.round(np.arange(0.3, 0.96, 0.025), 3)
    ok = [(th, beam_metrics(pv, Yv, th)) for th in grid]
    ok = [(th, m) for th, m in ok if m["real_kept"] >= 0.995] or [(0.9, beam_metrics(pv, Yv, 0.9))]
    th, m = max(ok, key=lambda t: t[1]["fake_removed"])
    state = dict(kind=KIND, width=args.width, weights=net.cpu().state_dict(), threshold=float(th), validation=m)
    torch.save(state, args.checkpoint)
    print(f"saved {args.checkpoint}: threshold {th}, validation {m} ({time.time() - t0:.0f} s)", flush=True)


def evaluate(args):
    cleaner = ScanCleaner(args.checkpoint)
    device = torch.device("cpu")
    report = {}
    for name in lc.TEST_CONDITIONS:
        with np.load(OUT / f"scan_cleaner_val_{name}.npz") as d:
            Xv, Yv = d["X"], d["Y"]
        pv = predict(cleaner.net, Xv, device)
        report[name] = dict(beam_metrics(pv, Yv, cleaner.threshold), fake_share=float(np.mean(Yv > 0)))
        print(name, json.dumps(report[name]), flush=True)
    Path("slam_out/scan_cleaner.evaluation.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["train", "evaluate"])
    ap.add_argument("--checkpoint", type=Path, default=CHECKPOINT)
    ap.add_argument("--per-mission", type=int, default=600)
    ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--width", type=int, default=48)
    a = ap.parse_args()
    train(a) if a.cmd == "train" else evaluate(a)
