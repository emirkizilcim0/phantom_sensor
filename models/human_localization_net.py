"""Human localization network: where is the person, and can the LiDAR see them there?

Same input frames as the presence network (models/tracking_common.py): a live map built from the
robot's own scans, the current scan, the DR-SPAAM candidates, robot, Tx and link, and the
reference-free Wi-Fi features. Nothing about the building is known beforehand. A convolutional
encoder and a ConvGRU memory over the grid (Deep Tracking, Ondruska & Posner 2016) learn where a
person who walked out of sight can be. For every 0.25 m cell it outputs:

    a score (softmax over all cells = the heatmap of where the person is)
    a sub-cell offset (dx, dy), so a LiDAR-visible person is placed to a few centimetres
    P(visible): would the LiDAR see a person standing in this cell right now?

plus one "nobody here" score for the whole area (v3), sharing the softmax with the cells: the network
answers "nobody, or in this cell" in one distribution, so presence, position and LoS / NLoS come from
one consistent output. P(person) = 1 - P(nobody).

The position is the most likely cell plus its offset. LoS or NLoS is P(visible) *at that cell*, so a
chair leg somewhere else in the room cannot make a hidden person "LoS". The distance to the robot and
the spread of the heatmap (the "+-") are plain arithmetic on the output.

    python -m models.human_localization_net train
    python -m models.human_localization_net evaluate
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from models.tracking_common import (CELL, DEVICE_STOPS, SCAN_S, TEST, TRAIN, VALIDATION, Recurrent, _conv, adapt_wifi_only,
                                    just_left, load, run_sequence, sample_batch)

CHECKPOINT = Path("slam_out/human_localization_net.pt")
KIND = "human_localization_net_v3"
BURN_IN = 16
SIGMA_CELLS = 1.0                # soft target: the true cell and its neighbours (0.25 m)


class LocalizationNet(nn.Module):
    def __init__(self, width=32, vec_dim=None):
        super().__init__()
        self.rec = Recurrent(width) if vec_dim is None else Recurrent(width, vec_dim)
        self.dec = nn.Sequential(_conv(width, width, 2), _conv(width, width), nn.Conv2d(width, 4, 1))
        self.nobody = nn.Sequential(nn.Linear(3 * width, 64), nn.ReLU(), nn.Linear(64, 1))

    def forward(self, grids, vecs, h=None):
        mem, h = self.rec(grids, vecs, h)
        o = self.dec(mem.flatten(0, 1)).unflatten(0, mem.shape[:2])
        # "nobody" score from the memory pooled over the area and over the cells the heatmap likes most
        heat = o[:, :, 0].float().flatten(2).softmax(-1).unflatten(-1, o.shape[-2:])
        focus = (mem.float() * heat[:, :, None]).sum((-1, -2))
        pooled = torch.cat([mem.float().mean((-1, -2)), mem.float().amax((-1, -2)), focus], -1)
        nobody = self.nobody(pooled)[..., 0]
        return (o[:, :, 0], 0.5 * torch.tanh(o[:, :, 1:3]), o[:, :, 3], nobody), h

    @staticmethod
    def crop(out, top, left, h, w):
        return tuple(x[..., top:top + h, left:left + w] for x in out[:3]) + tuple(out[3:])


def p_person(heat, nobody):
    """1 - P(nobody), with the nobody score sharing the softmax with every cell of the area."""
    allz = torch.cat([torch.as_tensor(heat).float().flatten(), torch.as_tensor(nobody).float().reshape(1)])
    return float(1 - allz.softmax(0)[-1])


def decode(heat, off, vis, grid_origin):
    """heat [H, W] logits, off [2, H, W], vis [H, W] logits ->
    position (x, y), heatmap probabilities [H, W], spread (m), P(visible) at the position."""
    p = torch.as_tensor(heat).float().flatten().softmax(0).numpy().reshape(heat.shape)
    r, c = np.unravel_index(int(np.argmax(p)), p.shape)
    off = np.asarray(off)
    pos = np.asarray(grid_origin) + (np.array([c, r]) + 0.5 + off[:, r, c]) * CELL
    h, w = p.shape
    gx, gy = np.meshgrid(np.asarray(grid_origin)[0] + (np.arange(w) + 0.5) * CELL,
                         np.asarray(grid_origin)[1] + (np.arange(h) + 0.5) * CELL)
    spread = float(np.sqrt(np.sum(p * ((gx - pos[0]) ** 2 + (gy - pos[1]) ** 2))))
    return pos, p, spread, float(1 / (1 + np.exp(-np.asarray(vis)[r, c])))


class HumanLocalization:
    """Runtime wrapper: one step per LiDAR scan, memory kept between calls."""

    def __init__(self, checkpoint=CHECKPOINT):
        cfg = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if cfg.get("kind") != KIND:
            raise ValueError(f"{checkpoint} is not a {KIND} checkpoint: python -m models.human_localization_net train")
        self.net = LocalizationNet(cfg["width"]).eval()
        self.net.load_state_dict(cfg["weights"])
        self.threshold = float(cfg["threshold"])
        self.state = None

    def reset(self):
        self.state = None

    @torch.no_grad()
    def step(self, grid, vec, crop):
        """grid [10, Hc, Wc] canvas, vec [12], crop (top, left, h, w) ->
        heat [h, w], offsets [2, h, w], vis [h, w], P(person)."""
        out, self.state = self.net(torch.from_numpy(grid)[None, None], torch.from_numpy(vec)[None, None], self.state)
        heat, off, vis, nobody = (x[0, 0].numpy() for x in self.net.crop(out, *crop))
        self.last_nobody = float(nobody)
        return heat, off, vis, p_person(heat, nobody)


# --------------------------------------------------------------------------- training / evaluation
def loss_fn(heat, off, vis, nobody, cls, cells, offsets, valid, burn=BURN_IN, left_w=1.0, left_steps=22, nlos_w=1.0):
    """Soft cross-entropy over all cells + "nobody" (steps with and without a person weigh the same), offset
    and visibility at the true cell (LoS and NLoS weigh the same). Optional: "nobody" frames right after the
    person left weigh ``left_w`` times more, and the position of a hidden (NLoS) person ``nlos_w`` times more."""
    b, t, h, w = heat.shape
    fw = 1 + (left_w - 1) * just_left(cls, left_steps).float()
    use = (cls > 0) & valid
    use[:, :burn] = False
    empty = cls == 0
    empty[:, :burn] = False
    allz = torch.cat([heat.float().flatten(2), nobody.float()[..., None]], -1)           # [B, T, H*W + 1]
    nob_loss = ((-allz[empty].log_softmax(1)[:, -1] * fw[empty]).sum() / fw[empty].sum()) if empty.any() else heat.sum() * 0
    if not use.any():
        return nob_loss
    logp = allz[use].log_softmax(1)[:, :-1]                                              # [N, H*W]
    rc = cells[use].float()
    yy, xx = torch.meshgrid(torch.arange(h, device=heat.device), torch.arange(w, device=heat.device), indexing="ij")
    d2 = (yy.flatten()[None] - rc[:, :1]) ** 2 + (xx.flatten()[None] - rc[:, 1:]) ** 2
    target = torch.softmax(-d2 / (2 * SIGMA_CELLS ** 2), 1)
    wn = torch.where(cls[use] == 2, float(nlos_w), 1.0)
    cls_loss = (-(target * logp).sum(1) * wn).sum() / wn.sum()
    idx = cells[use].long()
    n, r, c = torch.arange(len(idx)), idx[:, 0].clamp(0, h - 1), idx[:, 1].clamp(0, w - 1)
    pred = off.float().permute(0, 1, 3, 4, 2)[use][n, r, c]
    vis_logit = vis.float()[use][n, r, c]
    los = (cls[use] == 1).float()
    share = los.mean().clamp(0.05, 0.95)
    weight = torch.where(los > 0, 0.5 / share, 0.5 / (1 - share))
    vis_loss = (nn.functional.binary_cross_entropy_with_logits(vis_logit, los, reduction="none") * weight).mean()
    return cls_loss + nob_loss + 4 * nn.functional.smooth_l1_loss(pred, offsets[use].float(), beta=0.05) + vis_loss


def positions(net, mission, device):
    heat, off, vis, nobody = run_sequence(net, mission, device)
    out = [decode(heat[i], off[i].numpy(), vis[i].numpy(), mission.grid.origin) for i in range(len(heat))]
    person = np.array([p_person(heat[i], nobody[i]) for i in range(len(heat))])
    return np.array([o[0] for o in out]), np.array([o[2] for o in out]), np.array([o[3] for o in out]), person


MAX_FALSE_REPORTS = 0.10       # presence operating point: at most 10% of nobody-time reported (validation)


def presence_scores(person, cls, threshold):
    say, truth = person >= threshold, cls > 0
    found = float(np.mean(say[truth])) if truth.any() else None
    false = float(np.mean(say[~truth])) if (~truth).any() else None
    return dict(person_found_when_present=None if found is None else round(found, 4),
                person_reported_when_nobody=None if false is None else round(false, 4),
                balanced_accuracy=round(0.5 * (found + 1 - false), 4) if found is not None and false is not None else None,
                los_reported_when_los=round(float(np.mean(say[cls == 1])), 4) if (cls == 1).any() else None)


def presence_threshold(person, cls, max_false=MAX_FALSE_REPORTS):
    grid = np.round(np.arange(0.05, 0.996, 0.005), 3)
    rows = [presence_scores(person, cls, th) for th in grid]
    if max_false is None:
        return float(grid[int(np.argmax([r["balanced_accuracy"] for r in rows]))])
    ok = [i for i, r in enumerate(rows) if r["person_reported_when_nobody"] <= max_false]
    return float(grid[max(ok, key=lambda i: rows[i]["person_found_when_present"])] if ok else grid[-1])


def scores(pos, spread, vis, mission):
    err = np.linalg.norm(pos - mission.person, axis=1)
    res = dict(steps=int(len(err)))
    for name, mask in (("person_present", mission.cls > 0), ("LoS", mission.cls == 1), ("NLoS", mission.cls == 2)):
        if mask.any():
            e = err[mask]
            res[name] = dict(steps=int(mask.sum()), median_error_m=round(float(np.median(e)), 3),
                             within_0_5m=round(float(np.mean(e <= 0.5)), 3), within_1m=round(float(np.mean(e <= 1.0)), 3),
                             within_2m=round(float(np.mean(e <= 2.0)), 3),
                             median_spread_m=round(float(np.median(spread[mask])), 3))
    present = mission.cls > 0
    say_los, los = vis[present] >= 0.5, mission.cls[present] == 1
    tp, fp, fn = int((say_los & los).sum()), int((say_los & ~los).sum()), int((~say_los & los).sum())
    tn = int((~say_los & ~los).sum())
    res["los_nlos"] = dict(accuracy=round(float(np.mean(say_los == los)), 4),
                           los_f1=round(2 * tp / max(1, 2 * tp + fp + fn), 4),
                           nlos_f1=round(2 * tn / max(1, 2 * tn + fn + fp), 4),
                           hidden_called_los=round(fp / max(1, fp + tn), 4))
    return res


def validation_score(net, val_set, device):
    """Worst validation mission: median position error (m) + 4 x LoS/NLoS error + 4 x presence error."""
    net.eval()
    worst = []
    for m in val_set:
        pos, spread, vis, person = positions(net, m, device)
        s = scores(pos, spread, vis, m)
        bal = presence_scores(person, m.cls, presence_threshold(person, m.cls, None))["balanced_accuracy"]
        worst.append(s["person_present"]["median_error_m"] + (1 - s["los_nlos"]["accuracy"]) * 4 + (1 - bal) * 4)
    return float(max(worst))


def train(args):
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_set, val_set = load(TRAIN, devices=DEVICE_STOPS), load(VALIDATION, devices=DEVICE_STOPS)
    print("training:", [m.name for m in train_set], "| validation:", [m.name for m in val_set], flush=True)
    net = LocalizationNet(args.width).to(device)
    best, t0, done = None, time.time(), 0
    if args.resume:                        # continue an earlier run; it stays the answer unless validation improves
        cfg = torch.load(args.resume, map_location="cpu", weights_only=True)
        net.load_state_dict(cfg["weights"])
        done = int(cfg.get("total_steps", cfg.get("best_step", 0)))
        score = validation_score(net, val_set, device)
        best = (score, {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}, done)
        print(f"resumed {args.resume} (step {done}): worst validation mission {score:.3f}", flush=True)
    if args.adapt_wifi:
        opt = torch.optim.AdamW(adapt_wifi_only(net), lr=args.lr, weight_decay=0.0)
        print("training only the Wi-Fi input weights", flush=True)
    elif args.train_memory:              # the sensor-reading encoder stays as it is; memory and outputs learn
        for p in net.rec.encoder.parameters():
            p.requires_grad_(False)
        opt = torch.optim.AdamW([p for p in net.parameters() if p.requires_grad], lr=args.lr, weight_decay=1e-4)
        print("training only the memory (ConvGRU) and the output heads", flush=True)
    else:
        opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=args.steps,
                                                pct_start=0.1 if args.resume else 0.3)
    for step in range(args.steps):
        net.train()
        # Long memory: ``chunks`` consecutive spans; the memory is carried (detached) from one span to the
        # next, so the network learns to hold, and to drop, a person over chunks x length scans.
        grids, vecs, cls, cells, offs, valid = sample_batch(train_set, rng, args.batch, args.length * args.chunks)
        h, L = None, args.length
        opt.zero_grad()
        for c in range(args.chunks):
            sl = slice(c * L, (c + 1) * L)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                (heat, off, vis, nobody), h = net(grids[:, sl].to(device), vecs[:, sl].to(device), h)
            loss = loss_fn(heat, off, vis, nobody, cls[:, sl].to(device), cells[:, sl].to(device), offs[:, sl].to(device),
                           valid[:, sl].to(device), burn=BURN_IN if c == 0 else 0, left_w=args.left_weight,
                           left_steps=round(args.left_seconds / SCAN_S), nlos_w=args.nlos_weight)
            (loss / args.chunks).backward()
            h = h.detach()
        nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        sched.step()
        if (step + 1) % args.eval_every == 0 or step == args.steps - 1:
            score = validation_score(net, val_set, device)
            print(f"  step {done + step + 1:5d}  train loss {loss.item():.3f}  worst validation mission "
                  f"{score:.3f} (median error m + 4 x LoS/NLoS error + 4 x presence error)  ({time.time() - t0:.0f} s)", flush=True)
            if best is None or score < best[0]:
                best = (score, {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}, done + step + 1)
    net.load_state_dict(best[1])
    net.eval()
    val = [(positions(net, m, device)[3], m.cls) for m in val_set]
    person, cls = np.concatenate([p for p, _ in val]), np.concatenate([c for _, c in val])
    threshold = presence_threshold(person, cls)
    args.checkpoint.parent.mkdir(parents=True, exist_ok=True)
    torch.save(dict(kind=KIND, width=args.width, weights=best[1], best_step=best[2], threshold=threshold,
                    total_steps=done + args.steps,
                    train=TRAIN, validation=VALIDATION), args.checkpoint)
    print(f"saved {args.checkpoint} (step {best[2]}, worst validation score {best[0]:.3f}), presence threshold "
          f"{threshold}; validation presence: {presence_scores(person, cls, threshold)}", flush=True)


def evaluate(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = HumanLocalization(args.checkpoint)
    net = model.net.to(device)
    report = dict(checkpoint=str(args.checkpoint),
                  note="Every step with a person present (no presence gating). True poses; live map from the "
                       "robot's own scans; reference-free Wi-Fi; no floor plan, mapping run or empty recording.",
                  results={})
    for m in load(VALIDATION + TEST):
        pos, spread, vis, person = positions(net, m, device)
        report["results"][m.name] = scores(pos, spread, vis, m)
        report["results"][m.name]["presence"] = presence_scores(person, m.cls, model.threshold)
        print(m.name, json.dumps(report["results"][m.name]), flush=True)
    out = args.checkpoint.with_suffix(".evaluation.json")
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"saved {out}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("mode", choices=("train", "evaluate"))
    parser.add_argument("--checkpoint", type=Path, default=CHECKPOINT)
    parser.add_argument("--steps", type=int, default=3000)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--length", type=int, default=96)
    parser.add_argument("--width", type=int, default=32)
    parser.add_argument("--eval-every", type=int, default=250)
    parser.add_argument("--resume", type=Path, help="continue training from this checkpoint")
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=5)
    parser.add_argument("--adapt-wifi", action="store_true", help="with --resume: train only the Wi-Fi input weights")
    parser.add_argument("--chunks", type=int, default=1, help="consecutive spans per example, memory carried across")
    parser.add_argument("--train-memory", action="store_true", help="freeze the encoder; train memory and outputs")
    parser.add_argument("--left-weight", type=float, default=1.0, help="weight of the 'person just left' frames")
    parser.add_argument("--left-seconds", type=float, default=4.0, help="how long after leaving counts as 'just left'")
    parser.add_argument("--nlos-weight", type=float, default=1.0, help="weight of the hidden-person position loss")
    args = parser.parse_args()
    torch.set_num_threads(8)
    train(args) if args.mode == "train" else evaluate(args)


if __name__ == "__main__":
    main()
