"""Reference-free Wi-Fi network (v2): is someone near the Tx -> robot link, and how far from the link?
No empty recording.

The network sees only the latest 4 s of CSI (400 packets x 52 subcarriers) while the robot stands still
and judges whether the channel changes more than its own packet noise explains. Nothing about the room
is needed.

Input normalisation (no reference): log amplitude, minus each subcarrier's mean over the window,
divided by the window's own noise level (median absolute packet-to-packet change), averaged to 25 Hz.
Network: 1D convolutions over time (subcarriers are the channels), mean/max/std pooling, an 8-value
embedding and two outputs:

    P(person)          is someone near the link?
    link distance      how far the person's path detours from the direct Tx -> Rx line
                       (|person - Tx| + |person - Rx| - |Tx - Rx|, as log(1 + metres))

The embedding, P(person) and the link distance go into the human presence and localization networks
(models/tracking_common.py) as their Wi-Fi input.

Training data, mixed in every batch:
* simulated (Sionna) robot stops from the training missions: presence and link distance labels;
* measured ESP32 CSI from 3DO day 1 (training recordings): presence labels. Real hardware noise, gain
  steps and packet timing, so the network does not learn the simulator's habits.
Simulated windows also get ESP32 hardware effects on the fly: automatic-gain steps, per-packet gain
jitter, amplitude noise, lost packets (held values) and a few broken subcarriers.

    python -m models.csi_presence_free train
    python -m models.csi_presence_free evaluate
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

CHECKPOINT = Path("slam_out/csi_presence_free.pt")
KIND = "csi_presence_free_v2"
WINDOW, HOP, EMB = 400, 25, 8
FEATURES = EMB + 1                 # what the tracking networks get besides P(person): link distance + embedding
DATA_3DO = Path(r"D:\Capstone Project Datasets\wifi_human_detection_datasets\3DO\3DO\3DO")
NEAR_LINK = 1.5                    # metres of detour counted as "near the link" in the reports


def preprocess(window):
    """[400, 52] amplitudes -> [52, 100] normalised by the window itself (no reference)."""
    x = np.log(np.maximum(np.asarray(window, np.float64), 1e-9))
    x = x - x.mean(axis=0)
    noise = np.median(np.abs(np.diff(x, axis=0))) + 1e-9
    x = np.clip(x / noise, -30, 30)
    return x.reshape(100, 4, -1).mean(axis=1).T.astype(np.float32)


def esp32_effects(w, rng, strength=1.0):
    """Hardware effects of a real ESP32 receiver on one [400, 52] amplitude window (training only)."""
    w = np.array(w, np.float64)
    n, k = w.shape
    level = np.mean(w) + 1e-9
    if rng.random() < 0.35 * strength:                                     # automatic gain control step
        at = rng.integers(20, n - 20)
        w[at:] *= np.exp(rng.normal(0, 0.15))
    if rng.random() < 0.7:                                                 # per-packet common gain jitter
        w *= np.exp(rng.normal(0, rng.uniform(0.0, 0.04) * strength, (n, 1)))
    if rng.random() < 0.8:                                                 # thermal / quantisation noise
        w += rng.normal(0, rng.uniform(0.002, 0.03) * strength * level, w.shape)
    if rng.random() < 0.5:                                                 # lost packets: last value held
        keep = rng.random(n) >= rng.uniform(0.0, 0.15) * strength
        keep[0] = True
        w = w[np.maximum.accumulate(np.where(keep, np.arange(n), 0))]
    if rng.random() < 0.3 * strength:                                      # a few broken subcarriers
        bad = rng.choice(k, rng.integers(1, 4), replace=False)
        w[:, bad] *= np.exp(rng.normal(0, 0.3, (n, len(bad))))
    return np.maximum(w, 1e-6)


class CsiPresenceNet(nn.Module):
    def __init__(self, sub=52, width=96):
        super().__init__()
        self.conv = nn.Sequential(nn.Conv1d(sub, width, 5, padding=2), nn.GroupNorm(8, width), nn.ReLU(),
                                  nn.Conv1d(width, width, 5, padding=2, stride=2), nn.GroupNorm(8, width), nn.ReLU(),
                                  nn.Conv1d(width, width, 5, padding=4, dilation=2), nn.GroupNorm(8, width), nn.ReLU(),
                                  nn.Conv1d(width, width, 5, padding=2, stride=2), nn.GroupNorm(8, width), nn.ReLU())
        self.emb = nn.Sequential(nn.Linear(3 * width, 64), nn.ReLU(), nn.Dropout(0.2), nn.Linear(64, EMB), nn.Tanh())
        self.out = nn.Linear(EMB, 2)                                          # presence logit, log(1 + detour m)

    def forward(self, x):
        h = self.conv(x)
        e = self.emb(torch.cat([h.mean(-1), h.amax(-1), h.std(-1)], -1))
        o = self.out(e)
        return o[:, 0], e, nn.functional.softplus(o[:, 1])


def features_of(emb, detour):
    """What the tracking networks get besides P(person): link distance (scaled to about 0..1) + embedding."""
    return np.c_[np.clip(np.asarray(detour) / 2.5, 0, 1.5), np.asarray(emb)].astype(np.float32)


class ReferenceFreeCSI:
    """Runtime wrapper: one call per 0.25 s on the latest 4 s of CSI -> (P(person), 9 features)."""

    def __init__(self, checkpoint=CHECKPOINT):
        cfg = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if cfg.get("kind") != KIND:
            raise ValueError(f"{checkpoint} is not a {KIND} checkpoint: python -m models.csi_presence_free train")
        self.net = CsiPresenceNet(width=cfg.get("width", 96)).eval()
        self.net.load_state_dict(cfg["weights"])
        self.threshold = float(cfg["threshold"])

    @torch.no_grad()
    def __call__(self, window):
        logit, emb, detour = self.net(torch.from_numpy(preprocess(window))[None])
        return float(torch.sigmoid(logit)[0]), features_of(emb.numpy(), detour.numpy())[0]

    @torch.no_grad()
    def batch(self, windows):
        x = torch.from_numpy(np.stack([preprocess(w) for w in windows]))
        logit, emb, detour = self.net(x)
        return torch.sigmoid(logit).numpy(), features_of(emb.numpy(), detour.numpy())


# --------------------------------------------------------------------------- data
class Windows:
    """Windows as (stream, end) indices into packet streams, so nothing is copied."""

    def __init__(self):
        self.streams, self.idx, self.y, self.detour, self.tag = [], [], [], [], []

    def add_stream(self, packets):
        self.streams.append(np.asarray(packets, np.float32))
        return len(self.streams) - 1

    def add(self, stream, end, y, detour=np.nan, tag=""):
        self.idx.append((stream, end)), self.y.append(bool(y)), self.detour.append(detour), self.tag.append(tag)

    def finish(self):
        self.idx, self.y = np.array(self.idx, np.int64).reshape(-1, 2), np.array(self.y)
        self.detour, self.tag = np.array(self.detour, np.float32), np.array(self.tag)
        return self

    def window(self, i):
        s, e = self.idx[i]
        return self.streams[s][e - WINDOW:e]

    def __len__(self):
        return len(self.y)


def mission_windows(names, out=None, empty_refs=True):
    """Simulated robot stops: labels person present + detour from the link, plus the empty recordings."""
    from models.tracking_common import DATA

    out = out or Windows()
    for name in names:
        path = DATA / f"{name}.npz"
        if not path.is_file():
            continue
        with np.load(path) as z:
            sense, empty = z["sense_csi"], z["empty_csi"]
            present, xy, stops, tx = z["sense_human_present"], z["sense_human_xy"], z["stop_patrol_pose"], z["tx"][:2]
            cal_len = z["cal_len"] if "cal_len" in z.files else np.full(len(empty), empty.shape[1])
            sense_len = z["sense_len"] if "sense_len" in z.files else np.full(len(sense), sense.shape[1])
        for s in range(len(sense)):
            k = out.add_stream(sense[s, :int(sense_len[s])])
            rx = stops[s][:2]
            for end in range(WINDOW, int(sense_len[s]) + 1, HOP):
                lab = present[s, end - WINDOW:end]
                if (lab != lab[-1]).any():
                    continue
                p = xy[s, end - 1]
                d = np.linalg.norm(p - tx) + np.linalg.norm(p - rx) - np.linalg.norm(rx - tx) if lab[-1] else np.nan
                out.add(k, end, lab[-1], d, name)
            if empty_refs:
                k = out.add_stream(empty[s, :int(cal_len[s])])
                for end in range(WINDOW, int(cal_len[s]) + 1, HOP):
                    out.add(k, end, False, np.nan, name)
    return out.finish()


def windows_3do(split, stride=50, out=None, root=DATA_3DO):
    """Measured ESP32 windows from 3DO (``split``: train / val / test_d1 / test_d2 / test_d3)."""
    from models.csi_datasets import find_sequences, official_split
    from models.train_physics_3do import read_sequence

    out = out or Windows()
    for seq in official_split(find_sequences(str(root)))[split]:
        packets, present, _ = read_sequence(seq)
        k = out.add_stream(packets)
        for end in range(WINDOW, len(packets) + 1, stride):
            lab = present[end - WINDOW:end]
            if (lab != lab[-1]).any():
                continue
            out.add(k, end, lab[-1], np.nan, f"3DO_{seq.kind}")
    return out.finish()


def tensors(ws, picks, rng=None, strength=1.0):
    x = np.stack([preprocess(esp32_effects(ws.window(i), rng, strength) if rng is not None else ws.window(i))
                  for i in picks])
    return torch.from_numpy(x), torch.from_numpy(ws.y[picks].astype(np.float32)), torch.from_numpy(ws.detour[picks])


def scores(prob, y, detour, threshold):
    pred = prob >= threshold
    near = y & (detour <= NEAR_LINK)
    tp, fp, fn = int((pred & y).sum()), int((pred & ~y).sum()), int((~pred & y).sum())
    return dict(windows=int(len(y)), f1=round(2 * tp / max(1, 2 * tp + fp + fn), 4),
                precision=round(tp / max(1, tp + fp), 4), recall=round(tp / max(1, tp + fn), 4),
                accuracy=round(float(np.mean(pred == y)), 4),
                recall_near_link=round(float(np.mean(pred[near])), 4) if near.any() else None,
                false_alarm_when_nobody=round(float(np.mean(pred[~y])), 4) if (~y).any() else None)


def predict(net, ws, device):
    net.eval()
    probs, detours = [], []
    with torch.no_grad():
        for i in range(0, len(ws), 1024):
            x, _, _ = tensors(ws, np.arange(i, min(len(ws), i + 1024)))
            logit, _, d = net(x.to(device))
            probs.append(torch.sigmoid(logit).cpu().numpy()), detours.append(d.cpu().numpy())
    return np.concatenate(probs), np.expm1(np.concatenate(detours))


def detour_error(pred, ws):
    m = ws.y & np.isfinite(ws.detour)
    return round(float(np.median(np.abs(pred[m] - ws.detour[m]))), 3) if m.any() else None


def best_f1(prob, ws):
    return max(scores(prob, ws.y, ws.detour, th)["f1"] for th in np.arange(0.1, 0.96, 0.05))


def train(args):
    from models.tracking_common import TRAIN, VALIDATION

    torch.manual_seed(11)
    rng = np.random.default_rng(11)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t0 = time.time()
    sim, sim_val = mission_windows(TRAIN), mission_windows(VALIDATION)
    real, real_val = windows_3do("train", stride=25), windows_3do("val", stride=100)
    print(f"simulated: {len(sim)} training windows ({sim.y.mean():.0%} person), {len(sim_val)} validation | "
          f"3DO measured: {len(real)} training ({real.y.mean():.0%} person), {len(real_val)} validation "
          f"({time.time() - t0:.0f} s)", flush=True)
    net = CsiPresenceNet(width=args.width).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-3)
    total = args.epochs * args.steps_per_epoch
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=1e-3, total_steps=total)
    pos_sim = (~sim.y).sum() / max(1, sim.y.sum())
    pos_real = (~real.y).sum() / max(1, real.y.sum())
    half = args.batch // 2
    best = None
    for epoch in range(args.epochs):
        net.train()
        for _ in range(args.steps_per_epoch):
            a = rng.integers(0, len(sim), half)
            b = rng.integers(0, len(real), args.batch - half)
            xa, ya, da = tensors(sim, a, rng, 1.0)
            xb, yb, _ = tensors(real, b, rng, 0.4)
            x = torch.cat([xa, xb]).to(device) * torch.empty(args.batch, 1, 1, device=device).uniform_(0.8, 1.25)
            y = torch.cat([ya, yb]).to(device)
            logit, _, d = net(x)
            w = torch.cat([torch.where(ya > 0, float(pos_sim), 1.0), torch.where(yb > 0, float(pos_real), 1.0)]).to(device)
            loss = (nn.functional.binary_cross_entropy_with_logits(logit, y, reduction="none") * w).mean() / w.mean()
            m = torch.isfinite(da).to(device)
            if m.any():
                loss = loss + 0.5 * nn.functional.smooth_l1_loss(d[:half][m], torch.log1p(da.to(device)[m]), beta=0.2)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
        ps, ds = predict(net, sim_val, device)
        pr, _ = predict(net, real_val, device)
        f_sim, f_real = best_f1(ps, sim_val), best_f1(pr, real_val)
        score = min(f_sim, f_real)
        print(f"  epoch {epoch + 1:2d}  loss {loss.item():.3f}  validation best F1: simulated {f_sim:.3f}, "
              f"3DO {f_real:.3f}, link-distance error {detour_error(ds, sim_val)} m  ({time.time() - t0:.0f} s)",
              flush=True)
        if best is None or score > best[0]:
            best = (score, {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}, epoch + 1)
    net.load_state_dict(best[1])
    ps, _ = predict(net, sim_val, device)
    # Operating point (the robot's simulated stops): the most people found with at most 5% false alarms.
    grid = np.round(np.arange(0.05, 0.99, 0.01), 2)
    rows = [scores(ps, sim_val.y, sim_val.detour, th) for th in grid]
    ok = [i for i, r in enumerate(rows) if r["false_alarm_when_nobody"] <= 0.05]
    threshold = float(grid[max(ok, key=lambda i: rows[i]["recall"])] if ok else grid[-1])
    args.checkpoint.parent.mkdir(parents=True, exist_ok=True)
    torch.save(dict(kind=KIND, width=args.width, weights=best[1], threshold=threshold, best_epoch=best[2],
                    train=TRAIN + ["3DO day 1 train"], validation=VALIDATION + ["3DO day 1 val"]), args.checkpoint)
    print(f"saved {args.checkpoint} (epoch {best[2]}), threshold {threshold}; simulated validation:",
          scores(ps, sim_val.y, sim_val.detour, threshold), flush=True)


def evaluate(args):
    from models.tracking_common import TEST, VALIDATION

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = ReferenceFreeCSI(args.checkpoint)
    net = model.net.to(device)
    report = dict(checkpoint=str(args.checkpoint), threshold=model.threshold,
                  note=f"4 s windows; near link = detour <= {NEAR_LINK} m; link-distance error = median |predicted - "
                       "true detour| for windows with a person. No empty reference used.", results={})
    sets = [(n, mission_windows([n])) for n in VALIDATION + TEST]
    sets += [(f"3DO_{s}", windows_3do(s, stride=100)) for s in ("test_d1", "test_d2", "test_d3")]
    for name, ws in sets:
        if not len(ws):
            continue
        prob, det = predict(net, ws, device)
        r = scores(prob, ws.y, ws.detour, model.threshold)
        r["link_distance_error_m"] = detour_error(det, ws)
        if name.startswith("3DO"):
            r["best_threshold_f1"] = best_f1(prob, ws)
            r["recall_by_activity"] = {t: round(float(np.mean(prob[(ws.tag == t) & ws.y] >= model.threshold)), 4)
                                       for t in np.unique(ws.tag) if ((ws.tag == t) & ws.y).any()}
        report["results"][name] = r
        print(name, r, flush=True)
    out = args.checkpoint.with_suffix(".evaluation.json")
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"saved {out}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("mode", choices=("train", "evaluate"))
    parser.add_argument("--checkpoint", type=Path, default=CHECKPOINT)
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--steps-per-epoch", type=int, default=150)
    parser.add_argument("--batch", type=int, default=256)
    parser.add_argument("--width", type=int, default=96)
    args = parser.parse_args()
    torch.set_num_threads(8)
    train(args) if args.mode == "train" else evaluate(args)


if __name__ == "__main__":
    main()
