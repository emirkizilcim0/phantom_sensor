"""Multi-person presence and localization networks (6 Dec), plus the learned fusion that makes the final call.

Both networks read the frames of models/multi_frames.py (11 grid channels + 14 values: the old inputs plus
where the scan cleaner removed false returns and how many beams were removed / lost) and keep a ConvGRU
memory over the grid (people who walked out of sight stay remembered). They start from the installed
single-person networks (same encoder and memory; new input channels start at zero).

Presence network ("how many, and can the LiDAR see them?"): one distribution over the joint counts
(visible, hidden) with at most 4 people = 15 classes. P(nobody) = class (0, 0). Useful on its own: it says
whether anyone is there, how many, and how many are hidden.

Localization network ("where is each person?"): for every 0.25 m cell
    centre score    (sigmoid: a person stands in this cell; one peak per person, CenterNet style)
    offset dx, dy   (sub-cell position, a LiDAR-visible person to a few cm)
    P(visible)      (would the LiDAR see a person here now?)
    displacement    (where this person was one scan ago, in cells: the network itself tracks people,
                     so identities follow its own output instead of a hand-made motion model)
Useful on its own: every peak above its score threshold is a person.

Fusion network (the final decision, learned): a small GRU reads both networks' outputs every scan (the 15
count probabilities, the strongest heatmap peaks with their visibility, scan quality, Wi-Fi flag and
P(person)) and gives the final joint count. The reported people are the strongest peaks, as many as that
count says. No hand-written formula combines the networks; one operating point (how cautious to be about
"nobody") is set on validation, as for any classifier.

    python -m models.multi_person_nets train-presence
    python -m models.multi_person_nets train-localization
    python -m models.multi_person_nets train-fusion
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from models.multi_frames import (CACHE, CELL, DETECTOR, GRID_CH, JOINT, MAXP, OLD_GRID, OLD_VEC, VEC_DIM, MPFrames, names_of,
                                 sample_batch, wifi_vectors)

CK = Path("slam_out")
PRES_CK, LOC_CK, FUSION_CK = CK / "presence_mp.pt", CK / "localization_mp.pt", CK / "fusion_mp.pt"
BURN = 16
NJ = len(JOINT)
TOPK = 6                                    # peaks the fusion network sees
INIT_FROM = CK / "wt_s1"                    # installed single-person networks (weighted training, 6 Dec)


# --------------------------------------------------------------------------- blocks
def _conv(cin, cout, dil=1):
    return nn.Sequential(nn.Conv2d(cin, cout, 3, padding=dil, dilation=dil), nn.GroupNorm(8, cout), nn.ReLU())


class ConvGRU(nn.Module):
    def __init__(self, cin, hid):
        super().__init__()
        self.hid = hid
        self.gates = nn.Conv2d(cin + hid, 2 * hid, 3, padding=1)
        self.cand = nn.Conv2d(cin + hid, hid, 3, padding=1)

    def forward(self, x, h):
        if h is None:
            h = x.new_zeros(x.shape[0], self.hid, *x.shape[2:])
        z, r = torch.sigmoid(self.gates(torch.cat([x, h], 1))).chunk(2, 1)
        n = torch.tanh(self.cand(torch.cat([x, r * h], 1)))
        return (1 - z) * h + z * n


class Encoder(nn.Module):
    def __init__(self, width=32, grid_ch=GRID_CH):
        super().__init__()
        self.grid_ch = grid_ch                          # map layers this network reads (11 before 10 Dec)
        self.net = nn.Sequential(_conv(grid_ch + VEC_DIM, width), _conv(width, width, 2), _conv(width, width, 4))

    def forward(self, grid, vec):
        v = vec[:, :, None, None].expand(-1, -1, *grid.shape[2:])
        return self.net(torch.cat([grid[:, :self.grid_ch], v], 1))


class Recurrent(nn.Module):
    def __init__(self, width=32, grid_ch=GRID_CH):
        super().__init__()
        self.encoder = Encoder(width, grid_ch)
        self.gru = ConvGRU(width, width)


def transfer(net, old_ck):
    """Start from an installed single-person network: same encoder / memory; the old 10 grid channels and 12
    values map to the same inputs, the new ones start at zero."""
    old = torch.load(old_ck, map_location="cpu", weights_only=True)["weights"]
    own = net.state_dict()
    n = 0
    for k, v in old.items():
        if k not in own:
            continue
        if k == "rec.encoder.net.0.0.weight":
            w = torch.zeros_like(own[k])
            w[:, :OLD_GRID] = v[:, :OLD_GRID]
            w[:, GRID_CH:GRID_CH + OLD_VEC] = v[:, OLD_GRID:OLD_GRID + OLD_VEC]
            own[k] = w
            n += 1
        elif own[k].shape == v.shape:
            own[k] = v
            n += 1
        elif k == "dec.2.weight":                     # old outputs: score, dx, dy, visible -> first 4 of 6
            own[k][:4] = v
            n += 1
        elif k == "dec.2.bias":
            own[k][1:4] = v[1:4]
            n += 1
    net.load_state_dict(own)
    return n


# --------------------------------------------------------------------------- networks
class PresenceMP(nn.Module):
    def __init__(self, width=32, grid_ch=GRID_CH):
        super().__init__()
        self.rec = Recurrent(width, grid_ch)
        self.head = nn.Sequential(nn.Linear(4 * width + VEC_DIM, 96), nn.ReLU(), nn.Dropout(0.2), nn.Linear(96, NJ))

    def forward(self, grids, vecs, h=None):
        now, mem = [], []
        for t in range(grids.shape[1]):
            x = self.rec.encoder(grids[:, t], vecs[:, t])
            h = self.rec.gru(x, h)
            now.append(torch.cat([x.mean((-1, -2)), x.amax((-1, -2))], -1))
            mem.append(torch.cat([h.mean((-1, -2)), h.amax((-1, -2))], -1))
        return self.head(torch.cat([torch.stack(now, 1), torch.stack(mem, 1), vecs], -1)), h


class LocalizationMP(nn.Module):
    def __init__(self, width=32, grid_ch=GRID_CH):
        super().__init__()
        self.rec = Recurrent(width, grid_ch)
        self.dec = nn.Sequential(_conv(width, width, 2), _conv(width, width), nn.Conv2d(width, 6, 1))
        with torch.no_grad():
            self.dec[2].bias[0] = -4.0                 # CenterNet prior: almost every cell is empty

    def forward(self, grids, vecs, h=None):
        out = []
        for t in range(grids.shape[1]):
            h = self.rec.gru(self.rec.encoder(grids[:, t], vecs[:, t]), h)
            out.append(self.dec(h))
        o = torch.stack(out, 1)                       # [B, T, 6, H, W]
        return (o[:, :, 0], 0.5 * torch.tanh(o[:, :, 1:3]), o[:, :, 3], 2.0 * torch.tanh(o[:, :, 4:6])), h


class FusionMP(nn.Module):
    IN = NJ + 2 * TOPK + 4

    def __init__(self, hid=48):
        super().__init__()
        self.inp = nn.Sequential(nn.Linear(self.IN, hid), nn.ReLU())
        self.gru = nn.GRU(hid, hid, batch_first=True)
        self.out = nn.Linear(hid, NJ)

    def forward(self, x, h=None):
        y, h = self.gru(self.inp(x), h)
        return self.out(y), h


# --------------------------------------------------------------------------- decoding
def peaks(center, off, vis, disp, origin, k=8, min_score=0.02):
    """Heatmap -> people candidates, strongest first: (x, y, score, P(visible), previous x, previous y).
    A peak is a cell that is the highest in its 3x3 neighbourhood (non-maximum suppression)."""
    c = torch.as_tensor(center).float()
    p = torch.sigmoid(c)
    mx = nn.functional.max_pool2d(p[None, None], 3, 1, 1)[0, 0]
    keep = (p == mx) & (p >= min_score)
    idx = torch.nonzero(keep)
    if not len(idx):
        return np.zeros((0, 6), np.float32)
    sc = p[idx[:, 0], idx[:, 1]]
    order = torch.argsort(sc, descending=True)[:k]
    idx, sc = idx[order].numpy(), sc[order].numpy()
    off, vis, disp = np.asarray(off), np.asarray(vis), np.asarray(disp)
    r, cc = idx[:, 0], idx[:, 1]
    xy = np.asarray(origin) + (np.c_[cc, r] + 0.5 + off[:, r, cc].T) * CELL
    prev = xy + disp[:, r, cc].T * CELL
    pv = 1 / (1 + np.exp(-vis[r, cc]))
    return np.c_[xy, sc, pv, prev].astype(np.float32)


def fusion_features(pres_logits, pk, vec):
    """One scan's fusion input: 15 count probabilities, top-K peak scores and visibilities, scan quality
    (removed / no return), Wi-Fi streaming flag and P(person)."""
    pr = torch.softmax(torch.as_tensor(pres_logits).float(), -1).numpy()
    s = np.zeros(TOPK, np.float32)
    v = np.zeros(TOPK, np.float32)
    s[:min(TOPK, len(pk))] = pk[:TOPK, 2]
    v[:min(TOPK, len(pk))] = pk[:TOPK, 3]
    return np.r_[pr, s, v, vec[12], vec[13], vec[0], vec[1]].astype(np.float32)


# --------------------------------------------------------------------------- data
def load_set(role, conditions=None, csi_ck=None, devices=0.0, wifi_stress=False,
             raw=False, tag=None, cache=None, extra_tags=()):
    """All built missions of a set; ``conditions`` = which LiDAR builds (default: every build there is)."""
    cache = Path(cache or CACHE)
    from simulation.lidar_conditions import TEST_CONDITIONS
    tags = {"t0", "t1", "harsh0", *TEST_CONDITIONS, *extra_tags}   # exact build tags ("area1_mission" must not pick up
    out = []                                          # the files of "area1_mission_s2")
    for n in names_of(role):
        files = sorted(cache.glob(f"lidar_{n}_*.npz"))
        for f in files:
            cname = f.stem[len(f"lidar_{n}_"):]
            if cname.endswith("_raw") != raw:
                continue
            base = cname[:-4] if raw else cname
            if base not in tags:
                continue
            if conditions is not None and base not in conditions:
                continue
            vec, link = wifi_vectors(n, f, csi_ck=csi_ck, devices=devices, wifi_stress=wifi_stress, tag=tag)
            out.append(MPFrames(f, vec, link, name=f"{n}:{cname}"))
    return out


def run_mission(net, m, device, chunk=200):
    """A recurrent network through a whole mission in order (memory carried); outputs cropped to the area."""
    from models.tracking_common import place
    canvas = max(80, int(np.ceil(max(m.grid.shape) / 8) * 8))
    h, w = m.grid.shape
    top, left = (canvas - h) // 2, (canvas - w) // 2
    state, outs = None, []
    with torch.no_grad(), torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
        for s in range(0, m.n, chunk):
            g, v = m.frames(s, min(m.n, s + chunk))
            o, state = net(torch.from_numpy(place(g, canvas, top, left))[None].to(device),
                           torch.from_numpy(v)[None].to(device), state)
            if isinstance(o, tuple):
                o = tuple(x[0, ..., top:top + h, left:left + w].float().cpu() if x.dim() >= 4 else x[0].float().cpu()
                          for x in o)
            else:
                o = o[0].float().cpu()
            outs.append(o)
    if isinstance(outs[0], tuple):
        return tuple(torch.cat(x, 0) for x in zip(*outs))
    return torch.cat(outs, 0)


# --------------------------------------------------------------------------- losses
def presence_loss(logits, joint, left_w=3.0, left_steps=22):
    from models.tracking_common import just_left
    some = (joint > 0).long()
    jl = just_left(some, left_steps).float()
    fw = 1 + (left_w - 1) * jl
    share = some.float()[:, BURN:].mean().clamp(0.05, 0.95)
    cw = torch.where(some > 0, 0.5 / share, 0.5 / (1 - share)) * fw
    ce = nn.functional.cross_entropy(logits.float().flatten(0, 1), joint.flatten(), reduction="none").view_as(joint)
    return (ce[:, BURN:] * cw[:, BURN:]).sum() / cw[:, BURN:].sum()


def localization_loss(center, off, vis, disp, cells, offs, stat, dsp, dvalid):
    """CenterNet focal loss on the people heatmap (Gaussian targets: 0.25 m for seen people, 0.5 m for hidden
    ones, whose position is less certain), offset / visibility / displacement at each person's cell."""
    b, t, h, w = center.shape
    center, off, vis, disp = center[:, BURN:].float(), off[:, BURN:].float(), vis[:, BURN:].float(), disp[:, BURN:].float()
    cells, offs, stat, dsp, dvalid = cells[:, BURN:], offs[:, BURN:], stat[:, BURN:], dsp[:, BURN:], dvalid[:, BURN:]
    present = stat > 0
    yy = torch.arange(h, device=center.device).view(1, 1, 1, h, 1)
    xx = torch.arange(w, device=center.device).view(1, 1, 1, 1, w)
    r = cells[..., 0].clamp(0, h - 1).view(b, -1, MAXP, 1, 1).float()
    c = cells[..., 1].clamp(0, w - 1).view(b, -1, MAXP, 1, 1).float()
    sig = torch.where(stat == 1, 1.0, 2.0).view(b, -1, MAXP, 1, 1)
    g = torch.exp(-((yy - r) ** 2 + (xx - c) ** 2) / (2 * sig ** 2)) * present.view(b, -1, MAXP, 1, 1)
    target = g.amax(2)                                                       # [B, T, H, W]
    p = torch.sigmoid(center).clamp(1e-4, 1 - 1e-4)
    pos = target > 0.999
    hw = float(__import__("os").environ.get("KIROSHI_HIDDEN_W", "1"))       # 10 Dec: weight of hidden people's cells
    pw = torch.ones_like(target)
    if hw != 1:
        hidden_peak = (g * (stat == 2).view(b, -1, MAXP, 1, 1)).amax(2) > 0.999
        pw = torch.where(hidden_peak, hw, 1.0)
    pos_loss = -((1 - p) ** 2 * torch.log(p) * pw)[pos].sum()
    neg_loss = -(((1 - target) ** 4) * p ** 2 * torch.log(1 - p))[~pos].sum()
    focal = (pos_loss + neg_loss) / pos.sum().clamp(min=1)
    if not present.any():
        return focal, {}
    bi, ti, pi = torch.nonzero(present, as_tuple=True)
    rr, cc = cells[bi, ti, pi, 0].clamp(0, h - 1), cells[bi, ti, pi, 1].clamp(0, w - 1)
    po = off[bi, ti, :, rr, cc]
    seen = stat[bi, ti, pi] == 1
    wo = torch.where(seen, 1.0, 0.25)
    off_loss = (nn.functional.smooth_l1_loss(po, offs[bi, ti, pi], beta=0.05, reduction="none").sum(-1) * wo).sum() / wo.sum()
    vl = vis[bi, ti, rr, cc]
    share = seen.float().mean().clamp(0.05, 0.95)
    vw = torch.where(seen, 0.5 / share, 0.5 / (1 - share))
    vis_loss = (nn.functional.binary_cross_entropy_with_logits(vl, seen.float(), reduction="none") * vw).mean()
    dv = dvalid[bi, ti, pi]
    if dv.any():
        pd = disp[bi, ti, :, rr, cc][dv]
        disp_loss = nn.functional.smooth_l1_loss(pd, dsp[bi, ti, pi][dv], beta=0.1)
    else:
        disp_loss = center.sum() * 0
    return focal + off_loss + 0.5 * vis_loss + 0.5 * disp_loss, dict(focal=focal.item(), off=off_loss.item(),
                                                                     vis=vis_loss.item(), disp=float(disp_loss))


# --------------------------------------------------------------------------- quick validation
def match(pred_xy, true_xy, gate):
    """Pairs (pred, true) within ``gate`` metres with the smallest total distance (evaluation only)."""
    from scipy.optimize import linear_sum_assignment
    if not len(pred_xy) or not len(true_xy):
        return []
    d = np.linalg.norm(pred_xy[:, None] - true_xy[None], axis=-1)
    r, c = linear_sum_assignment(d)
    return [(i, j, d[i, j]) for i, j in zip(r, c) if d[i, j] <= gate]


def quick_validate(kind, net, missions, device):
    """Validation score used to keep the best checkpoint during training."""
    if kind == "presence":
        found, false, count_ok, n_some, n_none = 0, 0, 0, 0, 0
        for m in missions:
            logits = run_mission(net, m, device)
            pred = logits.argmax(-1).numpy()[BURN:]
            joint = m.targets(0, m.n)[5][BURN:]
            some, psome = joint > 0, pred > 0
            found += (psome & some).sum(); n_some += some.sum()
            false += (psome & ~some).sum(); n_none += (~some).sum()
            cnt = lambda j: np.array([sum(JOINT[k]) for k in j])
            count_ok += (cnt(pred) == cnt(joint))[some].sum()
        f, fa, ca = found / max(1, n_some), false / max(1, n_none), count_ok / max(1, n_some)
        # balanced "anyone there?" accuracy + half the head-count accuracy when someone is there
        return dict(score=0.5 * (f + 1 - fa) + 0.5 * ca, found=f, false=fa, count_when_present=ca)
    tp, fp, fn, herr = 0, 0, 0, []
    for m in missions:
        center, off, vis, disp = run_mission(net, m, device)
        cells, offs, stat, *_ = m.targets(0, m.n)
        for i in range(BURN, m.n, 3):
            pk = peaks(center[i], off[i], vis[i], disp[i], m.grid.origin)
            pk = pk[pk[:, 2] >= 0.3]
            pres = np.flatnonzero(m.status[i] > 0)
            truth = m.people[i, pres]
            pairs = match(pk[:, :2], truth, 2.5)
            tp += len(pairs); fp += len(pk) - len(pairs); fn += len(truth) - len(pairs)
            herr += [d for a, b, d in pairs if m.status[i, pres[b]] == 2]
    f1 = 2 * tp / max(1, 2 * tp + fp + fn)
    he = float(np.median(herr)) if herr else 3.0
    return dict(score=f1 - 0.1 * he, f1=f1, hidden_err=he, precision=tp / max(1, tp + fp), recall=tp / max(1, tp + fn))


# --------------------------------------------------------------------------- training
def train_net(kind, args):
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t0 = time.time()
    train_set = load_set("train", devices=0.35)
    val_all = load_set("validation", devices=0.35)
    pick = np.random.default_rng(1).permutation(len(val_all))[:args.val_missions]
    val = [val_all[i] for i in sorted(pick)]
    print(f"{kind}: {len(train_set)} training builds, validating on {len(val)} of {len(val_all)} ({time.time() - t0:.0f} s)", flush=True)
    net = (PresenceMP if kind == "presence" else LocalizationMP)(args.width)
    if getattr(args, "resume", None):                     # fine-tune a multi-person network of the same kind
        init = Path(args.resume)
        old = torch.load(init, map_location="cpu", weights_only=True)
        w = dict(old["weights"])
        k, og = "rec.encoder.net.0.0.weight", int(old.get("grid_ch", 11))
        if og < GRID_CH:                                  # new map layers start at zero: same outputs at first
            t = torch.zeros(w[k].shape[0], GRID_CH + VEC_DIM, *w[k].shape[2:])
            t[:, :og], t[:, GRID_CH:] = w[k][:, :og], w[k][:, og:]
            w[k] = t
        net.load_state_dict(w)
        print(f"start from {init} (fine-tuning)", flush=True)
    else:
        init = INIT_FROM / ("human_presence_net.pt" if kind == "presence" else "human_localization_net.pt")
        print(f"start from {init}: {transfer(net, init)} tensors copied", flush=True)
    net.to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=args.steps, pct_start=0.1)
    best, out = None, Path(args.checkpoint)
    for step in range(args.steps):
        net.train()
        g, v, cells, offs, stat, disp, dvalid, joint = (x.to(device) for x in sample_batch(train_set, rng, args.batch, args.length))
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            o, _ = net(g, v)
        if kind == "presence":
            loss, parts = presence_loss(o, joint), {}
        else:
            loss, parts = localization_loss(*o, cells, offs, stat, disp, dvalid)
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 5.0)
        opt.step()
        sched.step()
        if step % args.eval_every == 0 or step == args.steps - 1:
            net.eval()
            q = quick_validate(kind, net, val, device)
            ck = dict(kind=f"{kind}_mp_v1", width=args.width, grid_ch=GRID_CH, weights=net.state_dict(), step=step,
                      validation={k: float(x) for k, x in q.items()}, init=str(init))
            if getattr(args, "keep_all", False):            # every checkpoint, to choose by another measure later
                torch.save(ck, out.with_name(f"{out.stem}_step{step}.pt"))
            if best is None or q["score"] > best[0]:
                best = (q["score"], step)
                torch.save(ck, out)
            print(f"  step {step:5d} loss {loss.item():.4f} {json.dumps({k: round(float(x), 3) for k, x in parts.items()})} "
                  f"validation {json.dumps({k: round(float(x), 4) for k, x in q.items()})} ({time.time() - t0:.0f} s)", flush=True)
    print(f"saved {out} (best step {best[1]}, score {best[0]:.4f}) ({time.time() - t0:.0f} s)", flush=True)


def load_net(kind, ck=None):
    ck = Path(ck or (PRES_CK if kind == "presence" else LOC_CK))
    cfg = torch.load(ck, map_location="cpu", weights_only=True)
    net = (PresenceMP if kind == "presence" else LocalizationMP)(cfg["width"], int(cfg.get("grid_ch", 11)))
    net.load_state_dict(cfg["weights"])
    return net.eval()


def fusion_sequences(missions, pres, loc, device):
    """Per mission: fusion inputs [T, IN] and the true joint class [T]."""
    out = []
    for m in missions:
        pl = run_mission(pres, m, device)
        center, off, vis, disp = run_mission(loc, m, device)
        x = np.stack([fusion_features(pl[i], peaks(center[i], off[i], vis[i], disp[i], m.grid.origin, k=TOPK),
                                      m.vec[i]) for i in range(m.n)])
        out.append((x, m.targets(0, m.n)[5], m.name))
    return out


def train_fusion(args):
    """The fusion network learns from the frozen networks' outputs on the training builds (with sensor noise
    off: the networks see the builds as at run time) and is checked on validation."""
    seed = getattr(args, "fusion_seed", 9)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t0 = time.time()
    pres = load_net("presence", getattr(args, "presence_ck", None)).to(device)
    loc = load_net("localization", getattr(args, "localization_ck", None)).to(device)
    out = Path(getattr(args, "fusion_out", None) or FUSION_CK)
    fc = getattr(args, "feature_cache", None)       # the frozen networks' outputs, saved once for many fusion runs
    if fc and Path(fc).is_file():
        import pickle
        tr, va = pickle.loads(Path(fc).read_bytes())       # saved with every training mission, in order
        pick = np.random.default_rng(4).permutation(len(tr))[:args.fusion_missions]   # the same pick as without it
        tr = [tr[i] for i in sorted(pick)]
    else:
        builds = load_set("train", devices=0.35)
        pick = np.random.default_rng(4).permutation(len(builds))[:args.fusion_missions]
        tr = fusion_sequences([builds[i] for i in sorted(pick)], pres, loc, device)
        va = fusion_sequences(load_set("validation", devices=0.35), pres, loc, device)
        if fc:
            import pickle
            Path(fc).parent.mkdir(parents=True, exist_ok=True)
            Path(fc).write_bytes(pickle.dumps((tr, va)))
    print(f"fusion data: {len(tr)} training, {len(va)} validation sequences ({time.time() - t0:.0f} s)", flush=True)
    net = FusionMP(getattr(args, "fusion_hidden", 48)).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=1e-4)
    L = getattr(args, "fusion_length", 200)          # scans per training sequence (memory span seen in training)
    best = None
    for step in range(args.steps):
        xs, ys = [], []
        for _ in range(32):
            x, y, _ = tr[rng.integers(len(tr))]
            s = int(rng.integers(0, len(x) - L))
            xs.append(x[s:s + L]), ys.append(y[s:s + L])
        x = torch.from_numpy(np.stack(xs)).to(device)
        y = torch.from_numpy(np.stack(ys)).to(device)
        x = x + 0.02 * torch.randn_like(x)
        logit, _ = net(x)
        loss = presence_loss(logit, y)
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step % 200 == 0 or step == args.steps - 1:
            if getattr(args, "select", "raw") == "deployed":     # pick the checkpoint as it will be used
                q, b = deployed_validate(net, va, device, args.max_false)
                q = dict(q, bias=b)
            else:
                q = fusion_validate(net, va, device)
            if best is None or q["score"] > best[0]:
                best = (q["score"], {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}, step)
            print(f"  step {step:5d} loss {loss.item():.4f} validation {json.dumps({k: round(float(v), 4) for k, v in q.items()})}", flush=True)
    net.load_state_dict(best[1])
    bias = choose_bias(net, va, device, args.max_false)
    from models.multi_frames import mp_csi
    torch.save(dict(kind="fusion_mp_v1", weights=net.cpu().state_dict(), nobody_bias=bias, step=best[2], csi=mp_csi(), hidden=net.gru.hidden_size,
                    detector=DETECTOR),
               out)
    print(f"saved {out} (step {best[2]}), nobody bias {bias:+.2f} ({time.time() - t0:.0f} s)", flush=True)


def fusion_logits(net, seqs, device):
    out = []
    with torch.no_grad():
        for x, y, _ in seqs:
            out.append(net(torch.from_numpy(x)[None].to(device))[0][0].cpu())
    return out


def fusion_validate(net, va, device, bias=0.0, lgs=None):
    found, false, ns, nn_, cnt_ok = 0, 0, 0, 0, 0
    for lg, (x, y, _) in zip(lgs if lgs is not None else fusion_logits(net, va, device), va):
        lg = lg.clone()
        lg[:, 0] += bias
        pred = lg.argmax(-1).numpy()[BURN:]
        y = y[BURN:]
        found += ((pred > 0) & (y > 0)).sum(); ns += (y > 0).sum()
        false += ((pred > 0) & (y == 0)).sum(); nn_ += (y == 0).sum()
        cnt = lambda j: np.array([sum(JOINT[k]) for k in j])
        cnt_ok += (cnt(pred) == cnt(y))[y > 0].sum()
    f, fa, ca = found / max(1, ns), false / max(1, nn_), cnt_ok / max(1, ns)
    return dict(score=0.5 * (f + 1 - fa) + 0.5 * ca, found=f, false=fa, count_when_present=ca)


def choose_bias(net, va, device, max_false, lgs=None):
    """Operating point: the smallest extra weight on "nobody" that keeps validation false alarms <= max_false."""
    lgs = lgs if lgs is not None else fusion_logits(net, va, device)
    for bias in np.round(np.arange(-1.0, 4.01, 0.1), 2):
        if fusion_validate(net, va, device, bias, lgs)["false"] <= max_false:
            return float(bias)
    return 4.0


def deployed_validate(net, va, device, max_false):
    """Validation at the operating point the robot would use (the bias chosen for this very network)."""
    lgs = fusion_logits(net, va, device)
    bias = choose_bias(net, va, device, max_false, lgs)
    return fusion_validate(net, va, device, bias, lgs), bias


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["train-presence", "train-localization", "train-fusion"])
    ap.add_argument("--checkpoint", type=Path)
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--length", type=int, default=96)
    ap.add_argument("--width", type=int, default=32)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--seed", type=int, default=5)
    ap.add_argument("--eval-every", type=int, default=300)
    ap.add_argument("--val-missions", type=int, default=8)
    ap.add_argument("--max-false", type=float, default=0.10)
    ap.add_argument("--fusion-missions", type=int, default=50)
    ap.add_argument("--keep-all", action="store_true", help="presence / localization: also save every checkpoint")
    ap.add_argument("--fusion-length", type=int, default=200, help="fusion: scans per training sequence")
    ap.add_argument("--feature-cache", help="fusion: file with the presence / localization outputs (made if missing; "
                                            "only valid for the same presence, localization and build folder)")
    ap.add_argument("--fusion-seed", type=int, default=9, help="fusion: training seed")
    ap.add_argument("--fusion-hidden", type=int, default=48, help="fusion: GRU width")
    ap.add_argument("--select", choices=("raw", "deployed"), default="raw",
                    help="fusion: keep the checkpoint with the best validation score at bias 0 (raw) or at its own "
                         "chosen nobody bias (deployed, as the robot uses it)")
    ap.add_argument("--resume", help="presence / localization: fine-tune from this multi-person checkpoint")
    ap.add_argument("--presence-ck", help="fusion: presence network to read (default slam_out/presence_mp.pt)")
    ap.add_argument("--localization-ck", help="fusion: localization network to read (default slam_out/localization_mp.pt)")
    ap.add_argument("--fusion-out", help="fusion: where to save (default slam_out/fusion_mp.pt)")
    a = ap.parse_args()
    if a.cmd == "train-presence":
        a.checkpoint = a.checkpoint or PRES_CK
        train_net("presence", a)
    elif a.cmd == "train-localization":
        a.checkpoint = a.checkpoint or LOC_CK
        train_net("localization", a)
    else:
        train_fusion(a)
