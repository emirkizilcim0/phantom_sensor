"""Experimental two-window reference-free Wi-Fi network (Task 3, 13 Dec 2026). NOT installed; rule:
slam_out/two_window/rule.txt.

Branch A  the latest 4 s (400 packets): the v3 band + spectrum encoder (models/csi_presence_free.CsiPresenceNet),
          initialised from a trained Wi-Fi checkpoint: walking and body motion.
Branch B  up to the latest 10 s of the SAME stop (never across robot motion): breathing / sitting / micro-motion.
          * a 10 Hz time series of the normalised amplitudes (1D convolutions over time);
          * per-subcarrier power spectrum 0.1-5 Hz at 0.1 Hz resolution (covers 0.15-0.5 Hz breathing), relative to
            that subcarrier's own 10-40 Hz floor, with LEARNED SUBCARRIER WEIGHTING (attention over the 52
            subcarriers: subcarriers that see the person's motion count more);
          * a mask + the available length: with < 10 s the branch sees what exists (>= 4 s), with 4 s only it is off.
Fusion    P(person), reliability (P that the presence decision is right), motion class (none / still / walking),
          link detour (log(1 + m), simulated windows only) and the 8-value embedding (for the tracking networks).

Training: simulated stops (with the empty recordings as extra "nobody" windows, training only), measured 3DO and
HALOC parsed in the checkpoint's CSI byte layout (models/csi_datasets.csi_layout; refuses a mismatch), ESP32
effects, devices and bad-Wi-Fi days as in v5. Random truncation teaches the early (4 s) and refined (10 s) answers.

Evaluation: ONE decision per stop / per non-overlapping 10 s real window (overlapping windows are not counted as
independent evidence), at 4 s and at the end of the stop, against the frozen baseline network on its own 4 s
window and averaged over all its 4 s windows of the same stop.

    python -m models.csi_two_window smoke                         (tiny, CPU)
    KIROSHI_CSI_LAYOUT=espressif python -m models.csi_two_window train --init slam_out/csi_fix/csi_presence_free_v5e.pt \
        --out slam_out/two_window/csi_two_window.pt
    python -m models.csi_two_window evaluate --ck slam_out/two_window/csi_two_window.pt --baseline <wifi checkpoint>
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from models import csi_presence_free as cf

WIN_A, WIN_B, LOW_HZ = 400, 1000, 10
B_STEPS = WIN_B // (100 // LOW_HZ)                       # 100 time steps at 10 Hz
B_BINS = 50                                               # 0.1 .. 5.0 Hz
MOTION = ("none", "still", "walking")
WALK_SPEED = 0.15                                         # m/s over the 4 s window: faster = walking
KIND = "csi_two_window_v1"


# =========================================================================== branch B input
def prep_b(windows):
    """List of [L, 52] amplitude arrays (400 <= L <= 1000, newest last) -> (series [B, 52, 100], spectrum
    [B, 52, 50], available fraction [B]). Right-aligned; missing history is zero."""
    from scipy.signal import detrend
    n = len(windows)
    ser = np.zeros((n, 52, B_STEPS), np.float32)
    spec = np.zeros((n, 52, B_BINS), np.float32)
    frac = np.zeros(n, np.float32)
    hann = {}
    for i, w in enumerate(windows):
        w = np.asarray(w, np.float64)
        L = (len(w) // 10) * 10
        w = w[-L:]
        x = np.log(np.maximum(w, 1e-9))
        x = x - x.mean(0, keepdims=True)
        x = x / (np.median(np.abs(np.diff(x, axis=0))) + 1e-9)
        low = x.reshape(L // 10, 10, 52).mean(1)
        ser[i, :, B_STEPS - L // 10:] = np.clip(low.T, -30, 30)
        if L not in hann:
            hann[L] = np.hanning(L)[:, None]
        X = np.abs(np.fft.rfft(detrend(x, axis=0) * hann[L], n=WIN_B, axis=0)) ** 2   # 0.1 Hz bins
        floor = np.median(X[100:400], axis=0, keepdims=True) + 1e-9                      # 10-40 Hz
        spec[i] = np.clip(np.log(X[1:B_BINS + 1] / floor), -5, 15).T
        frac[i] = L / WIN_B
    return ser, spec, frac


# =========================================================================== network
class TwoWindowNet(nn.Module):
    def __init__(self, width=96):
        super().__init__()
        self.a = cf.CsiPresenceNet(width=width)
        a_dim = 3 * width + 2 * 32 + 32 * 4
        self.sc = nn.Sequential(nn.Linear(B_BINS, 48), nn.ReLU(), nn.Linear(48, 32), nn.ReLU())
        self.sc_att = nn.Linear(32, 1)                                     # learned subcarrier weighting
        self.tconv = nn.Sequential(nn.Conv1d(52, 64, 5, padding=2), nn.GroupNorm(8, 64), nn.ReLU(),
                                   nn.Conv1d(64, 64, 5, padding=4, dilation=2), nn.GroupNorm(8, 64), nn.ReLU(),
                                   nn.Conv1d(64, 64, 5, padding=8, dilation=4), nn.GroupNorm(8, 64), nn.ReLU())
        self.pa = nn.Sequential(nn.Linear(a_dim, 96), nn.ReLU())
        self.pb = nn.Sequential(nn.Linear(32 * 2 + 64 * 3, 96), nn.ReLU())
        self.fuse = nn.Sequential(nn.Linear(96 + 96 + 2, 96), nn.ReLU(), nn.Dropout(0.2), nn.Linear(96, 64), nn.ReLU())
        self.emb = nn.Sequential(nn.Linear(64, cf.EMB), nn.Tanh())
        self.heads = nn.Linear(64 + cf.EMB, 1 + 1 + len(MOTION) + 1)       # presence, reliability, motion, detour

    def a_features(self, bands, spec):
        m = self.a
        h = m.conv(bands)
        s = m.spec(spec)
        coarse = nn.functional.adaptive_avg_pool1d(s, 4).flatten(1)
        return torch.cat([h.mean(-1), h.amax(-1), h.std(-1), s.mean(-1), s.amax(-1), coarse], -1)

    def forward(self, bands, spec, ser, bspec, frac):
        fa = self.pa(self.a_features(bands, spec))
        hs = self.sc(bspec)                                                # [B, 52, 32]
        att = torch.softmax(self.sc_att(hs).squeeze(-1), -1)               # [B, 52]
        sc = torch.cat([(att[..., None] * hs).sum(1), hs.amax(1)], -1)
        t = self.tconv(ser)
        valid = (torch.arange(B_STEPS, device=ser.device)[None] >= (B_STEPS * (1 - frac))[:, None]).float()[:, None]
        tm = (t * valid).sum(-1) / valid.sum(-1).clamp(min=1)
        tx = (t * valid - 1e4 * (1 - valid)).amax(-1)
        tsd = ((((t - tm[..., None]) ** 2 * valid).sum(-1) / valid.sum(-1).clamp(min=1)) + 1e-6).sqrt()
        on = (frac > 0.45).float()[:, None]                                # branch B used with > 4.5 s
        fb = self.pb(torch.cat([sc, tm, tx, tsd], -1)) * on
        h = self.fuse(torch.cat([fa, fb, on, frac[:, None]], -1))
        e = self.emb(h)
        o = self.heads(torch.cat([h, e], -1))
        return dict(logit=o[:, 0], rel=o[:, 1], motion=o[:, 2:5], detour=nn.functional.softplus(o[:, 5]), emb=e, att=att)


# =========================================================================== data
class Streams:
    """Per-stop packet streams with per-packet labels: present, motion class, detour (nan unknown)."""

    def __init__(self):
        self.packets, self.present, self.motion, self.detour, self.tag, self.hidden = [], [], [], [], [], []

    def add(self, packets, present, motion, detour, tag, hidden=None):
        n = len(packets)
        self.packets.append(np.asarray(packets, np.float32))
        self.present.append(np.broadcast_to(np.asarray(present, bool), (n,)).copy())
        self.motion.append(np.broadcast_to(np.asarray(motion, np.int64), (n,)).copy())
        self.detour.append(np.broadcast_to(np.asarray(detour, np.float32), (n,)).copy())
        self.hidden.append(np.broadcast_to(np.asarray(False if hidden is None else hidden, bool), (n,)).copy())
        self.tag.append(tag)

    def __len__(self):
        return len(self.packets)


def sim_streams(names, empty_refs=True):
    from models.tracking_common import DATA
    from simulation.s3dis_robot_mission import Window, line_of_sight
    st = Streams()
    for name in names:
        path = DATA / f"{name}.npz"
        if not path.is_file():
            continue
        with np.load(path) as z:
            sense, empty, tx = z["sense_csi"], z["empty_csi"], z["tx"][:2]
            stops = z["stop_patrol_pose"]
            sense_len = z["sense_len"] if "sense_len" in z.files else np.full(len(sense), sense.shape[1])
            cal_len = z["cal_len"] if "cal_len" in z.files else np.full(len(empty), empty.shape[1])
            win = Window(z["occ"], z["wall"], z["floor"], float(z["res"]), np.asarray(z["origin"], float))
            if "people_present_100hz" in z.files and int(z["n_people"]) > 1:
                pp, pxy, t0 = z["people_present_100hz"], z["people_xy_100hz"], z["stops_patrol"][:, 0]
                per = [(pp[np.clip(int(a * 100) + np.arange(sense.shape[1]), 0, len(pp) - 1)],
                        pxy[np.clip(int(a * 100) + np.arange(sense.shape[1]), 0, len(pp) - 1)]) for a in t0]
            else:
                per = [(z["sense_human_present"][s][:, None], z["sense_human_xy"][s][:, None]) for s in range(len(sense))]
        for s in range(len(sense)):
            n = int(sense_len[s])
            pres_k, xy_k = per[s][0][:n], per[s][1][:n]
            rx = stops[s][:2]
            present = pres_k.any(1)
            lag = np.clip(np.arange(n) - 400, 0, None)
            speed = np.where(pres_k, np.linalg.norm(xy_k - xy_k[lag], axis=2) / 4.0, 0).max(1)
            motion = np.where(present, np.where(speed > WALK_SPEED, 2, 1), 0)
            det = np.linalg.norm(xy_k - tx, axis=2) + np.linalg.norm(xy_k - rx, axis=2) - np.linalg.norm(rx - tx)
            det = np.where(pres_k, det, np.inf).min(1)
            det = np.where(present, det, np.nan).astype(np.float32)
            last = xy_k[-1][pres_k[-1]] if pres_k[-1].any() else np.zeros((0, 2))
            hid = bool(len(last)) and all(not line_of_sight(win, rx, p) for p in last)
            st.add(sense[s, :n], present, motion, det, name, hid)
            if empty_refs:
                st.add(empty[s, :int(cal_len[s])], False, 0, np.nan, name)
    return st


def real_streams(split_3do, haloc_files):
    """Measured streams in the CURRENT csi_layout (3DO: sitting / lying = still, walking = walking, empty = none;
    HALOC: one person walking). 3DO positions are room coordinates without published Tx / Rx positions, so they
    are NOT turned into link detours (not geometrically valid); only the motion class is used."""
    from models.csi_datasets import find_sequences, official_split
    from models.train_physics_3do import read_sequence
    st = Streams()
    for seq in official_split(find_sequences(str(cf.DATA_3DO)))[split_3do]:
        packets, present, _ = read_sequence(seq)
        motion = {"w": 2, "s": 1, "l": 1}.get(seq.kind, 0)
        st.add(packets, present, np.where(present, motion, 0), np.nan, f"3DO_{seq.kind}")
    for f in haloc_files:
        ws = cf.windows_haloc([f], stride=10 ** 6)
        st.add(ws.streams[0], True, 2, np.nan, f"HALOC_{f}")
    return st


def sample(st, rng, n, p_full=0.6):
    """n random (stream, end, history) with a constant label over the last 4 s; history 4..10 s inside the stop and
    inside the constant-label run (training-only choice)."""
    out = []
    while len(out) < n:
        s = int(rng.integers(len(st)))
        L = len(st.packets[s])
        if L < WIN_A:
            continue
        end = int(rng.integers(WIN_A, L + 1))
        pres = st.present[s]
        run = end - 1
        while run > 0 and pres[run - 1] == pres[end - 1] and end - run < WIN_B:
            run -= 1
        avail = end - run
        if avail < WIN_A:
            continue
        hist = WIN_A if rng.random() > p_full else int(rng.integers(WIN_A, avail + 1))
        out.append((s, end, hist))
    return out


def batch(st, picks, rng, strength, device_share):
    """Augmented branch-A and branch-B inputs for picks [(stream, end, hist)] (the SAME augmentation for both)."""
    A, B, y, mo, det = [], [], [], [], []
    for s, end, hist in picks:
        w = np.asarray(st.packets[s][end - hist:end], np.float64)
        if rng is not None:
            if device_share and rng.random() < device_share:
                w = cf.add_device(w, rng)
            if strength:
                w = cf.esp32_effects(w, rng, strength)
                if cf.BAD_WIFI_SHARE and rng.random() < cf.BAD_WIFI_SHARE:
                    w = cf.bad_wifi(w, rng)
        A.append(w[-WIN_A:])
        B.append(w)
        y.append(st.present[s][end - 1]), mo.append(st.motion[s][end - 1]), det.append(st.detour[s][end - 1])
    bands, spec = cf.preprocess_batch(np.stack(A))
    ser, bspec, frac = prep_b(B)
    t = lambda a, dt=torch.float32: torch.as_tensor(np.asarray(a), dtype=dt)
    return [t(bands), t(spec), t(ser), t(bspec), t(frac)], t(y), t(mo, torch.long), t(det)


# =========================================================================== train
def load_init(net, path):
    cfg = torch.load(path, map_location="cpu", weights_only=True)
    from models.csi_datasets import csi_layout
    layout = cfg.get("csi_layout", "legacy")
    if layout != csi_layout():
        raise SystemExit(f"{path} was trained with CSI layout '{layout}' but KIROSHI_CSI_LAYOUT is '{csi_layout()}': "
                         "set it to match (caches are per layout).")
    net.a.load_state_dict(cfg["weights"])
    return cfg


def train(args):
    from models.csi_datasets import csi_layout
    from models.tracking_common import TRAIN, VALIDATION
    torch.manual_seed(13)
    rng = np.random.default_rng(13)
    dev = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    net = TwoWindowNet(args.width)
    init = load_init(net, args.init) if args.init else {}
    net.to(dev)
    tr_names, va_names = list(TRAIN), list(VALIDATION)
    for f in ("slam_out/multi_missions.json", "slam_out/step2_missions.json"):
        jobs = json.loads(Path(f).read_text())
        tr_names += [j["name"] for j in jobs if j["role"] == "train"]
        va_names += [j["name"] for j in jobs if j["role"] == "validation"]
    if args.limit:
        tr_names, va_names = tr_names[:args.limit], va_names[:max(1, args.limit // 4)]
    t0 = time.time()
    sim = sim_streams(tr_names)
    real = real_streams("train", [] if args.limit else ["0", "1", "2", "3"])
    print(f"streams: simulated {len(sim)}, measured {len(real)} ({time.time() - t0:.0f} s)", flush=True)
    params = [{"params": net.a.parameters(), "lr": args.lr * 0.2},
              {"params": [p for n, p in net.named_parameters() if not n.startswith("a.")], "lr": args.lr}]
    opt = torch.optim.AdamW(params, weight_decay=1e-3)
    total = args.epochs * args.steps
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[args.lr * 0.2, args.lr], total_steps=total)
    half = args.batch // 2
    from concurrent.futures import ThreadPoolExecutor
    pool, seeds = ThreadPoolExecutor(4), iter(range(10 ** 9))

    def make(seed):
        r = np.random.default_rng(seed)
        return batch(sim, sample(sim, r, half), r, 1.0, cf.DEVICE_SHARE), \
            batch(real, sample(real, r, args.batch - half), r, 0.4, cf.DEVICE_SHARE)
    queue = [pool.submit(make, next(seeds)) for _ in range(6)]
    va = None
    best = None
    for epoch in range(args.epochs):
        net.train()
        for _ in range(args.steps):
            (xa, ya, ma, da), (xb, yb, mb, _db) = queue.pop(0).result()
            queue.append(pool.submit(make, next(seeds)))
            x = [torch.cat([p, q]).to(dev) for p, q in zip(xa, xb)]
            y, mo = torch.cat([ya, yb]).to(dev), torch.cat([ma, mb]).to(dev)
            o = net(*x)
            pos_w = torch.where(y > 0, 1.0, 1.5)                     # empty windows are rarer in the measured data
            loss = (nn.functional.binary_cross_entropy_with_logits(o["logit"], y, reduction="none") * pos_w).mean()
            loss = loss + 0.3 * nn.functional.cross_entropy(o["motion"], mo)
            right = ((torch.sigmoid(o["logit"]) >= 0.5).float() == y).float().detach()
            loss = loss + 0.3 * nn.functional.binary_cross_entropy_with_logits(o["rel"], right)
            m = torch.isfinite(da)
            if m.any():
                loss = loss + 0.3 * nn.functional.smooth_l1_loss(o["detour"][:half][m.to(dev)],
                                                                 torch.log1p(da[m]).to(dev), beta=0.2)
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 5.0)
            opt.step()
            sched.step()
        if va is None:
            va = dict(sim=sim_streams(va_names, empty_refs=False), real=real_streams("val", [] if args.limit else ["4"]))
        r = validate(net, va, dev)
        score = min(r["sim"]["full"]["recall_at_5pct_fa"], r["real"]["full"]["f1_best"])
        print(f"  epoch {epoch + 1:2d} loss {loss.item():.3f}  " + json.dumps(r), flush=True)
        if best is None or score > best[0]:
            best = (score, {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}, epoch + 1, r)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(dict(kind=KIND, width=args.width, weights=best[1], best_epoch=best[2], validation=best[3],
                    csi_layout=csi_layout(), init=str(args.init), init_threshold=init.get("threshold")), args.out)
    print("saved", args.out, "epoch", best[2], flush=True)


# =========================================================================== evaluation (one decision per stop)
def decision_points(st, real=False):
    """(stream, end, hist, label) per stop: early (first 4 s) and full (whole stop, <= 10 s). Measured streams are
    cut into non-overlapping 10 s pieces with a constant label."""
    pts = []
    for s in range(len(st)):
        L = len(st.packets[s])
        pieces = [(0, L)] if not real else [(a, a + WIN_B) for a in range(0, L - WIN_B + 1, WIN_B)]
        for a, b in pieces:
            if b - a < WIN_A:
                continue
            seg = st.present[s][a:b]
            if (seg != seg[-1]).any():
                continue
            full = min(WIN_B, b - a)
            pts.append(dict(s=s, early=(a + WIN_A, WIN_A), full=(b, full), y=bool(seg[-1]),
                            motion=int(st.motion[s][b - 1]), hidden=bool(st.hidden[s][b - 1])))
    return pts


@torch.no_grad()
def run_two(net, st, pts, dev, which):
    out = {"p": [], "rel": [], "motion": []}
    for i in range(0, len(pts), 256):
        picks = [(p["s"], *p[which]) for p in pts[i:i + 256]]
        x, *_ = batch(st, picks, None, 0, 0)
        o = net(*[v.to(dev) for v in x])
        out["p"].append(torch.sigmoid(o["logit"]).cpu().numpy())
        out["rel"].append(torch.sigmoid(o["rel"]).cpu().numpy())
        out["motion"].append(o["motion"].argmax(-1).cpu().numpy())
    return {k: np.concatenate(v) for k, v in out.items()}


@torch.no_grad()
def run_base(net, st, pts, dev, which):
    """Frozen single-window network: its 4 s window at the decision time ('early'), or the MEAN of its 4 s windows
    (hop 0.5 s) over the same history ('full')."""
    ps = []
    for p in pts:
        end, hist = p[which]
        w = st.packets[p["s"]][end - hist:end]
        ends = list(range(WIN_A, hist + 1, 50)) or [WIN_A]
        b, s = cf.preprocess_batch(np.stack([w[e - WIN_A:e] for e in ends]))
        logit, _, _ = net(torch.from_numpy(b).to(dev), torch.from_numpy(s).to(dev))
        ps.append(float(torch.sigmoid(logit).mean()))
    return np.array(ps)


def metrics(p, y, hidden=None, motion=None, mpred=None):
    y = np.asarray(y, bool)
    out = {}
    if (~y).any():
        th = np.quantile(p[~y], 0.95)
        out["recall_at_5pct_fa"] = round(float(np.mean(p[y] > th)), 4)
        if hidden is not None and (y & hidden).any():
            out["hidden_recall_at_5pct_fa"] = round(float(np.mean(p[y & hidden] > th)), 4)
        if motion is not None and (y & (motion == 1)).any():
            out["still_recall_at_5pct_fa"] = round(float(np.mean(p[y & (motion == 1)] > th)), 4)
            if hidden is not None and (y & (motion == 1) & hidden).any():
                out["hidden_still_recall_at_5pct_fa"] = round(float(np.mean(p[y & (motion == 1) & hidden] > th)), 4)
    f1 = []
    for t in np.arange(0.05, 0.96, 0.05):
        pr = p >= t
        tp, fp, fn = (pr & y).sum(), (pr & ~y).sum(), (~pr & y).sum()
        f1.append(2 * tp / max(1, 2 * tp + fp + fn))
    out["f1_best"] = round(float(max(f1)), 4)
    if mpred is not None:
        out["motion_accuracy"] = round(float(np.mean(mpred == motion)), 4)
    out["n"], out["n_person"] = int(len(y)), int(y.sum())
    return out


def validate(net, va, dev):
    net.eval()
    res = {}
    for key, st in va.items():
        pts = decision_points(st, real=(key == "real"))
        y = np.array([p["y"] for p in pts])
        hid = np.array([p["hidden"] for p in pts])
        mo = np.array([p["motion"] for p in pts])
        res[key] = {}
        for which in ("early", "full"):
            o = run_two(net, st, pts, dev, which)
            res[key][which] = metrics(o["p"], y, hid, mo, o["motion"])
    net.train()
    return res


def evaluate(args):
    from models.tracking_common_names import TEST, UNSEEN, VALIDATION
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = torch.load(args.ck, map_location="cpu", weights_only=True)
    os.environ["KIROSHI_CSI_LAYOUT"] = cfg["csi_layout"]
    net = TwoWindowNet(cfg["width"])
    net.load_state_dict(cfg["weights"])
    net.to(dev).eval()
    base = cf.ReferenceFreeCSI(args.baseline)
    names = {"validation": list(VALIDATION), "test": list(TEST) + list(UNSEEN)}
    for f in ("slam_out/multi_missions.json", "slam_out/step2_missions.json"):
        jobs = json.loads(Path(f).read_text())
        names["validation"] += [j["name"] for j in jobs if j["role"] == "validation"]
        names["test"] += [j["name"] for j in jobs if j["role"].startswith("test")]
    if args.limit:
        names = {k: v[:args.limit] for k, v in names.items()}
    res = dict(checkpoint=str(args.ck), baseline=str(args.baseline), csi_layout=cfg["csi_layout"], results={})
    sets = {f"simulated {k}": (sim_streams(v, empty_refs=False), False) for k, v in names.items()}
    sets["3DO day 3 (measured)"] = (real_streams("test_d3", []), True)
    os.environ["KIROSHI_CSI_LAYOUT"] = base.layout                  # the baseline reads its own layout
    base_real = real_streams("test_d3", [])
    os.environ["KIROSHI_CSI_LAYOUT"] = cfg["csi_layout"]
    for name, (st, real) in sets.items():
        pts = decision_points(st, real)
        y = np.array([p["y"] for p in pts])
        hid = np.array([p["hidden"] for p in pts])
        mo = np.array([p["motion"] for p in pts])
        bst = base_real if real else st
        r = {}
        for which in ("early", "full"):
            o = run_two(net, st, pts, dev, which)
            r[f"two-window {which}"] = metrics(o["p"], y, hid, mo, o["motion"])
            pb = run_base(base.net.to(dev).eval(), bst, pts, dev, which)
            r[f"baseline {which}" + (" (mean of 4 s windows)" if which == "full" else "")] = metrics(pb, y, hid, mo)
        res["results"][name] = r
        print(name, json.dumps(r), flush=True)
    out = args.ck.with_suffix(".evaluation.json" if not args.limit else ".evaluation_smoke.json")
    out.write_text(json.dumps(res, indent=1) + "\n")
    print("saved", out)


def smoke(args):
    """Tiny CPU run: 2 epochs x 3 steps on a few missions; checks shapes, masking, the layout guard and evaluation."""
    args.cpu, args.limit, args.epochs, args.steps, args.batch = True, 8, 2, 3, 16
    args.out = Path("D:/kiroshi_cache/two_window_smoke.pt")
    train(args)
    net = TwoWindowNet(args.width)
    x, *_ = batch(sim_streams(["area1_north_s3"]), [(0, 400, 400), (0, 1000, 1000)], None, 0, 0)
    o = net(*x)
    print("early/full outputs:", {k: tuple(v.shape) for k, v in o.items()}, "frac", x[4].tolist())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=("train", "evaluate", "smoke"))
    ap.add_argument("--init", type=Path, default=None)
    ap.add_argument("--out", type=Path, default=Path("slam_out/two_window/csi_two_window.pt"))
    ap.add_argument("--ck", type=Path)
    ap.add_argument("--baseline", type=Path, default=Path("slam_out/csi_presence_free_v4.pt"))
    ap.add_argument("--width", type=int, default=96)
    ap.add_argument("--epochs", type=int, default=16)
    ap.add_argument("--steps", type=int, default=120)
    ap.add_argument("--batch", type=int, default=192)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--cpu", action="store_true")
    args = ap.parse_args()
    {"train": train, "evaluate": evaluate, "smoke": smoke}[args.mode](args)


if __name__ == "__main__":
    main()
