"""
simulate_online_tta.py: online, label-free test-time adaptation of the ORIGINAL 3DO models on a Sionna stream.

Deployment story being simulated (nothing is known about the room in advance):
  1. a short empty-room calibration recording  -> gain, background spectrum, detector threshold;
  2. a live stream (empty periods and a person walking) -> the models adapt window by window, labels never used;
  3. every window is first PREDICTED, and only then used for adaptation (no peeking);
  4. a frozen copy of the original models runs on the same stream, so the summary tells you whether adaptation helps.

Adaptation modes (--adapt):
  none : frozen models (baseline)
  bn   : online AdaBN. BatchNorm running statistics follow the stream (weights untouched). Safe default.
  tent : bn + entropy minimisation on the BatchNorm scale/shift only, with reliable-sample filtering and a trust region.
"""
import argparse
import copy
import math
import sys
import time
from collections import deque
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

root_dir = Path(__file__).resolve().parent.parent
sys.path.append(str(root_dir))
sys.path.append(str(root_dir / "models"))

from models.train_localization import MultiTargetLocalizer, csi_features, decode, error_stats, presence_report
from models.presence_fusion import FusionConfig
from simulation.sionna_common import CalibratedDetector, DomainAdapter, NNDetector, FingerprintLocalizer, amplitude_report, inside_frame, load_geometry, load_sionna, window_fraction

ROOM_W, ROOM_H = 8.0, 6.0
TX_WORLD = np.array([0.5, 3.0])
RX_WORLD = np.array([7.0, 3.2])
WALL_X = 2.0


# ------------------------------------------------------------------ online adaptation
class OnlineAdapter:
    """Label-free online adaptation of one network. Only BatchNorm state/affine parameters are ever touched
    (found by scanning the modules, so no assumptions about layer names), and the net stays in eval mode for
    prediction, so there is no dropout and no single-window batch statistics."""

    def __init__(self, model, mode, loss_fn, bn_momentum=0.02, lr=1e-4, max_delta=0.1, buf=32, every=4, min_batch=8):
        self.model, self.mode, self.loss_fn = model, mode, loss_fn
        self.bns = [m for m in model.modules() if isinstance(m, nn.modules.batchnorm._BatchNorm)]
        self.buf, self.every, self.min_batch, self.n = deque(maxlen=buf), every, min_batch, 0
        self.max_delta, self.last_loss = max_delta, float("nan")
        model.eval()
        for m in self.bns:
            m.momentum = bn_momentum
        self.params = [p for m in self.bns for p in (m.weight, m.bias) if p is not None]
        self.anchor = [p.detach().clone() for p in self.params]
        if mode == "tent":
            for p in model.parameters():
                p.requires_grad_(False)
            for p in self.params:
                p.requires_grad_(True)
            self.opt = torch.optim.Adam(self.params, lr=lr)
        if not self.bns:
            print("[tta] WARNING: no BatchNorm layers found; this network cannot be adapted by bn/tent")

    def update(self, x, flag=True):
        """x: the window that was just predicted, (1, ...) tensor. flag: eligible for the entropy loss."""
        if self.mode == "none" or not self.bns:
            return
        self.buf.append((x.detach(), bool(flag)))
        self.n += 1
        if self.n % self.every or len(self.buf) < self.min_batch:
            return
        xb = torch.cat([b[0] for b in self.buf])
        flags = torch.tensor([b[1] for b in self.buf], device=xb.device)
        for m in self.bns:
            m.train()                                   # BN only; everything else stays in eval mode
        if self.mode == "bn":
            with torch.no_grad():
                self.model(xb)                          # updates running stats with the small momentum
        else:
            loss = self.loss_fn(self.model(xb), flags)
            if loss is not None:
                self.opt.zero_grad(set_to_none=True)
                loss.backward()
                self.opt.step()
                with torch.no_grad():                   # trust region around the original weights
                    for p, a in zip(self.params, self.anchor):
                        p.copy_(torch.min(torch.max(p, a - self.max_delta), a + self.max_delta))
                self.last_loss = float(loss)
        for m in self.bns:
            m.eval()

    def drift(self):
        return max((float((p.detach() - a).abs().max()) for p, a in zip(self.params, self.anchor)), default=0.0)


def entropy(p):
    return -(p * (p + 1e-8).log()).sum(1)


def det_loss(logits, flags):
    ent = entropy(logits.softmax(1))
    keep = ent < 0.4 * math.log(logits.shape[1])        # only confident-ish windows (avoids reinforcing noise)
    return ent[keep].mean() if keep.any() else None


def loc_loss(out, flags):
    ent = entropy(out[0].flatten(1).softmax(1))         # sharpen the heatmap ...
    return ent[flags].mean() if flags.any() else None   # ... but only where the system believes a person is present


def make_stream(empty_idx, human_idx, e_len, h_len):
    """Alternate empty periods and 'person walking' periods (humans stay in grid-scan order = continuous-ish path)."""
    out, ei, hi = [], 0, 0
    while ei < len(empty_idx) or hi < len(human_idx):
        out += list(empty_idx[ei:ei + e_len]); ei += e_len
        out += list(human_idx[hi:hi + h_len]); hi += h_len
    return np.asarray(out, dtype=np.int64)


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="datasets/sionna_results/synthetic_csi_dataset.npz")
    ap.add_argument("--human-ckpt", required=True, help="original 3DO detector")
    ap.add_argument("--multitarget-ckpt", required=True, help="original 3DO localizer")
    ap.add_argument("--adapt", choices=["none", "bn", "tent"], default="bn")
    ap.add_argument("--strength", type=float, default=1.0, help="scale the simulated person's effect (match the real hardware with compare_3do_vs_sionna.py)")
    ap.add_argument("--presence-source", choices=["fusion", "detector"], default="fusion", help="detector: gate localization by the selected detector alone, no fusion veto")
    ap.add_argument("--localizer", choices=["3do", "fingerprint"], default="3do", help="fingerprint: short labelled calibration walk in the room, then kNN (the 3DO localizer cannot transfer to a new room)")
    ap.add_argument("--fp-sessions", type=int, default=3, help="walking sessions used as the labelled calibration walk (removed from the stream)")
    ap.add_argument("--detector", choices=["3do", "calib"], default="3do", help="which detector drives the fusion; the label-free calibrated one is always reported too")
    ap.add_argument("--calib", type=int, default=60, help="empty-room calibration windows (separate from the stream)")
    ap.add_argument("--bn-momentum", type=float, default=0.02)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--max-delta", type=float, default=0.1, help="trust region for BN scale/shift (tent)")
    ap.add_argument("--w-det", type=float, default=0.5, help="fusion weight of the detector (localizer gets 1 - w)")
    ap.add_argument("--recal-every", type=int, default=20, help="re-score the empty-room recording with the CURRENT detector every N windows to keep the threshold valid (0 = never)")
    ap.add_argument("--fixed-thr", action="store_true", help="use the checkpoint's detector threshold instead of calibrating it")
    ap.add_argument("--e-len", type=int, default=25); ap.add_argument("--h-len", type=int, default=40)
    ap.add_argument("--no-interleave", action="store_true", help="all empties first, then all person windows")
    ap.add_argument("--noise", type=float, default=0.02); ap.add_argument("--agc", type=float, default=0.01)
    ap.add_argument("--rx", type=int, default=0)
    ap.add_argument("--hop", type=int, default=25, help="packets between windows (25 = 0.25 s = the tracker's time step)")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--speed", type=float, default=1.0)
    ap.add_argument("--no-gui", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rng = np.random.default_rng(args.seed)

    # ---- data: calibration recording and live stream are disjoint
    csi_rx, presence, xy_true, groups = load_sionna(args.data, args.rx, args.strength, hop=args.hop, return_groups=True)          # (N, 52, T)
    geo = load_geometry(args.data)
    TX_WORLD, RX_WORLD, (ROOM_W, ROOM_H), WALL_X = geo["tx"], geo["rx"], geo["room"], geo["wall_x"]
    amplitude_report(csi_rx, presence)
    humans = np.flatnonzero(presence == 1)
    frac_all = window_fraction(args.data, 200, args.hop) if groups is not None else None
    fp_g = []
    if groups is not None:
        # trajectory dataset: the person-free session is the calibration recording, every other session is the live
        # stream, replayed in time order (the person enters, walks, stands, leaves)
        sessions = list(np.unique(groups))
        empty_sessions = [g for g in sessions if presence[groups == g].sum() == 0]
        cal_g = empty_sessions[0] if empty_sessions else sessions[0]
        cal = np.flatnonzero(groups == cal_g)[:args.calib]
        walk_sessions = [g for g in sessions if g != cal_g]
        fp_g = walk_sessions[:args.fp_sessions] if args.localizer == "fingerprint" else []
        stream = np.flatnonzero((groups != cal_g) & ~np.isin(groups, fp_g))
    else:
        empties = rng.permutation(np.flatnonzero(presence == 0))
        cal = empties[:args.calib]
        rest_empty = np.sort(empties[args.calib:])
        stream = np.concatenate([rest_empty, humans]) if args.no_interleave else make_stream(rest_empty, humans, args.e_len, args.h_len)
    if args.limit:
        stream = stream[:args.limit]
    print(f"[run] calibration {len(cal)} empty windows | stream {len(stream)} windows (present {int(presence[stream].sum())})")

    # ---- calibration (causal: uses only the empty-room recording)
    adapter = DomainAdapter(45.0, args.noise, args.agc, args.seed)
    adapter.fit(csi_rx[cal])
    bg = adapter.clean(csi_rx[cal]).mean(axis=(0, 2)).astype(np.float32)      # (52,)
    fp = None
    if args.localizer == "fingerprint":
        assert groups is not None, "--localizer fingerprint needs a trajectory dataset (sessions)"
        fit_idx = np.flatnonzero(np.isin(groups, fp_g) & (frac_all >= 0.95) & (presence == 1))
        fp = FingerprintLocalizer(bg)
        fp.fit(np.stack([fp.features(adapter.adapt(csi_rx[i], 200)[-100:]) for i in fit_idx]), xy_true[fit_idx])
        print(f"[fingerprint] calibration walk: {len(fit_idx)} labelled windows from sessions {fp_g}; they are removed from the stream")

    # ---- the ORIGINAL 3DO models; the localizer keeps its own frame (no override)
    det = NNDetector(args.human_ckpt, device)
    fusion_cfg = FusionConfig(w_det=args.w_det, w_loc=1.0 - args.w_det, veto_threshold=0.05, ema=0.5)
    loc = MultiTargetLocalizer(args.multitarget_ckpt, device=device, det_thr=det.threshold, fusion_cfg=fusion_cfg)
    loc.set_bg(bg)
    s, R, t = loc._room_to_world(RX_WORLD, TX_WORLD)        # room -> Sionna world from TX/RX only, no room knowledge
    to_world = lambda xy: s * (R @ np.asarray(xy, float)) + t
    fr = loc.frame
    corners = np.array([to_world(c) for c in [[fr.cx - fr.half, fr.cy - fr.half], [fr.cx + fr.half, fr.cy - fr.half],
                                                [fr.cx + fr.half, fr.cy + fr.half], [fr.cx - fr.half, fr.cy + fr.half]]])
    print(f"[loc] window={loc.window} threshold={loc.threshold:.2f}; room->world scale {s:.3f}")
    cov = inside_frame(xy_true[humans], loc.frame, s, R, t)
    print(f"[loc] frame centre ({fr.cx:.2f}, {fr.cy:.2f}), half-size {fr.half:.2f} m (3DO room units): {100 * cov.mean():.0f}% of the person positions in this dataset lie inside the localizer's coverage")
    if cov.mean() < 0.9:
        print("[WARNING] many person windows are outside the area this model can output. Move TX/RX or the person positions (see sionna_test_experiment.py).")

    # frozen copies for the A/B comparison (taken BEFORE any adaptation)
    froz_det, froz_net = copy.deepcopy(det.model).eval(), copy.deepcopy(loc.net).eval()

    # ---- detector threshold calibrated on the empty recording (99th percentile -> ~1% false alarms)
    cal_feats = np.concatenate([det.features(adapter.adapt(csi_rx[i], det.window))[None] for i in cal])   # (n,1,52,T)
    calib_thr = lambda p: float(np.clip(np.quantile(p, 0.99), 0.2, 0.95))
    det_thr = det_thr0 = det.threshold if args.fixed_thr else calib_thr(det.prob(cal_feats))
    print(f"[det] operating threshold {det_thr:.2f} ({'checkpoint' if args.fixed_thr else 'calibrated on the empty-room recording'})")

    calib = CalibratedDetector(adapter, csi_rx, cal, bg, det.window)
    print(f"[calib] label-free detector ready (z-threshold {calib.z_thr:.1f} from {len(cal)} empty windows, no network involved)")
    ad_det = OnlineAdapter(det.model, args.adapt, det_loss, args.bn_momentum, args.lr, args.max_delta)
    ad_loc = OnlineAdapter(loc.net, args.adapt, loc_loss, args.bn_momentum, args.lr, args.max_delta)

    gui = not args.no_gui
    if gui:
        import matplotlib.pyplot as plt
        import matplotlib.patches as patches
        plt.ion()
        fig, (ax_map, ax_prob) = plt.subplots(2, 1, figsize=(10, 10), gridspec_kw={"height_ratios": [3, 1]})
        ax_map.set_xlim(-1.2, ROOM_W + 0.2); ax_map.set_ylim(-1.2, ROOM_H + 1.2); ax_map.set_aspect("equal")
        ax_map.add_patch(patches.Rectangle((0, 0), ROOM_W, ROOM_H, fill=False, edgecolor="black", lw=2))
        ax_map.plot([WALL_X, WALL_X], [0, ROOM_H], "k-", lw=2, label="Internal wall")
        ax_map.plot(*TX_WORLD, "^", color="magenta", ms=12, label="TX")
        ax_map.plot(*RX_WORLD, "s", color="blue", ms=10, label="RX")
        ax_map.add_patch(patches.Polygon(corners, closed=True, fill=False, ls="--", ec="gray", label="Localizer coverage"))
        true_dot, = ax_map.plot([], [], "go", ms=12, alpha=0.5, label="GT human")
        raw_dot, = ax_map.plot([], [], "o", mfc="none", mec="red", ms=10, label="Raw prediction")
        gt_trail, = ax_map.plot([], [], "-", color="green", alpha=0.4, lw=1)
        pr_trail, = ax_map.plot([], [], "-", color="red", alpha=0.4, lw=1)
        gt_hist, pr_hist = deque(maxlen=60), deque(maxlen=60)
        pred_dot, = ax_map.plot([], [], "ro", ms=8, label="Tracked prediction")
        ax_map.legend(loc="upper right", fontsize=8)
        ax_prob.set_ylim(-0.05, 1.05)
        det_line, = ax_prob.plot([], [], color="tab:blue", lw=1.5, label="Det P (adapted)")
        fdet_line, = ax_prob.plot([], [], color="gray", lw=1, ls=":", label="Det P (frozen)")
        loc_line, = ax_prob.plot([], [], color="tab:orange", lw=1.5, label="Loc P")
        fused_line, = ax_prob.plot([], [], color="tab:green", lw=1, ls="--", label="Fused P (3DO nets)")
        cal_line, = ax_prob.plot([], [], color="tab:purple", lw=2.5, label="CALIBRATED detector (drives decisions)")
        gt_line, = ax_prob.plot([], [], color="black", lw=1, alpha=0.5, drawstyle="steps-post", label="Ground truth")
        thr_line, = ax_prob.plot([], [], color="black", lw=1, ls=":", label="Det thr")
        ax_prob.legend(loc="lower left", ncol=4, fontsize=7)
        hx, hd, hfd, hl, hf, hc, hg = (deque(maxlen=100) for _ in range(7))

    keys = ("gt", "det", "det0", "loc", "loc0", "fused", "x", "y", "x0", "y0", "thr", "cal")
    rec = {k: [] for k in keys}
    print(f"Streaming with --adapt {args.adapt} ...")
    try:
        for n, i in enumerate(stream):
            if gui and not plt.fignum_exists(fig.number):
                break
            gt, true_pos = int(presence[i]), xy_true[i]
            if not args.fixed_thr and args.recal_every and n and n % args.recal_every == 0:
                det_thr = calib_thr(det.prob(cal_feats))     # the adapted detector's empty-room scores move, so must the threshold

            # ---------- predict (adapted models, eval mode) ----------
            w_det = adapter.adapt(csi_rx[i], det.window)
            f_det = det.features(w_det)[None]
            p_cal = calib.prob(w_det)          # (1,1,52,T)
            p_det = float(det.prob(f_det)[0])
            x_loc = torch.from_numpy(csi_features(adapter.adapt(csi_rx[i], loc.window), loc.bg)[None]).to(device)
            with torch.no_grad():
                logits, pres = loc.net(x_loc)
                p_loc = float(torch.sigmoid(pres)[0])
                raw_xy = to_world(np.asarray(decode(logits, loc.frame)[0], float))
                if fp is not None:
                    raw_xy = fp.predict(w_det[-100:])                        # position from the room's own fingerprints
                # frozen reference on exactly the same inputs
                p_det0 = float((1.0 - froz_det(torch.from_numpy(f_det).to(device)).softmax(1)[:, 0])[0])
                logits0, pres0 = froz_net(x_loc)
                p_loc0 = float(torch.sigmoid(pres0)[0])
                raw_xy0 = to_world(np.asarray(decode(logits0, loc.frame)[0], float))

            p_used, thr_used = (p_cal, 0.5) if args.detector == "calib" else (p_det, det_thr)
            loc.fusion.update_detector(prob=p_used, thr=thr_used)
            info = loc.fusion.update(p_loc)
            fused_present = bool(info["present"])
            if args.presence_source == "detector":
                fused_present = bool(p_used >= thr_used)
            fused_prob = 1.0 / (1.0 + np.exp(-float(info.get("margin", 0.0))))
            track_xy = None
            if fused_present:
                tracks = loc.tracker.update(raw_xy.reshape(1, 2))
                if tracks:
                    track_xy = (tracks[0]["x"], tracks[0]["y"])
            else:
                loc.tracker.update(np.zeros((0, 2)))

            # ---------- adapt AFTER predicting; labels are never used ----------
            ad_det.update(torch.from_numpy(f_det).to(device), True)
            ad_loc.update(x_loc, fused_present)

            for k, v in zip(keys, (gt, p_det, p_det0, p_loc, p_loc0, fused_present, raw_xy[0], raw_xy[1], raw_xy0[0], raw_xy0[1], det_thr, p_cal)):
                rec[k].append(v)

            if gui:
                true_dot.set_data([true_pos[0]], [true_pos[1]]) if gt else true_dot.set_data([], [])
                raw_dot.set_data([raw_xy[0]], [raw_xy[1]]) if fused_present else raw_dot.set_data([], [])
                pred_dot.set_data([track_xy[0]], [track_xy[1]]) if track_xy else pred_dot.set_data([], [])
                gt_hist.append(tuple(true_pos)) if gt else gt_hist.clear()
                pr_hist.append(tuple(track_xy)) if track_xy else pr_hist.clear()
                gt_trail.set_data([p[0] for p in gt_hist], [p[1] for p in gt_hist])
                pr_trail.set_data([p[0] for p in pr_hist], [p[1] for p in pr_hist])
                for h, v in zip((hx, hd, hfd, hl, hf, hc, hg), (n, p_det, p_det0, p_loc, fused_prob, p_cal, float(gt))):
                    h.append(v)
                det_line.set_data(hx, hd); fdet_line.set_data(hx, hfd); loc_line.set_data(hx, hl); fused_line.set_data(hx, hf); cal_line.set_data(hx, hc); gt_line.set_data(hx, hg)
                thr_line.set_data([hx[0], hx[-1]], [det_thr, det_thr])
                ax_prob.set_xlim(max(0, n - 100), max(100, n))
                fig.suptitle(f"Online TTA ({args.adapt}) | Win {n + 1}/{len(stream)} | GT: {'YES' if gt else 'NO'} | "
                             f"3DO det {p_det:.2f} (frozen {p_det0:.2f}) | CALIBRATED {p_cal:.2f} | Loc {p_loc:.2f} | drift {max(ad_det.drift(), ad_loc.drift()):.3f}")
                fig.canvas.draw_idle()
                fig.canvas.flush_events()
                time.sleep(0.05 / args.speed)
            elif (n + 1) % 100 == 0:
                print(f"  {n + 1}/{len(stream)}  BN-affine drift det {ad_det.drift():.3f} loc {ad_loc.drift():.3f}")
    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        gt_all = np.asarray(rec["gt"]).astype(int)
        keep = np.isin(frac_all[stream[:len(gt_all)]], [0.0, 1.0]) if frac_all is not None else np.ones(len(gt_all), bool)
        used = stream[:len(gt_all)][keep]
        rec = {k: np.asarray(v)[keep] for k, v in rec.items()}
        gt = gt_all[keep]
        if len(gt) and gt.min() != gt.max():
            if frac_all is not None:
                print(f"\n[eval] {int((~keep).sum())} windows straddle an enter/leave moment (a 2 s window cannot be both empty and occupied) and are excluded")
            pm = gt == 1
            tp = xy_true[used][pm]
            base = error_stats(np.linalg.norm(tp - tp.mean(0), axis=1))
            print(f"\n=========== SUMMARY: {len(gt)} streamed windows, --adapt {args.adapt} ===========")
            ins = inside_frame(tp, loc.frame, s, R, t)
            thr_of = {"det0": np.full(len(gt), det_thr0), "det": np.asarray(rec["thr"])}
            for tag, dk, lk, xk, yk in (("frozen 3DO", "det0", "loc0", "x0", "y0"), ("adapted   ", "det", "loc", "x", "y")):
                sc = np.asarray(rec[dk])
                auc = presence_report(gt, sc, 0.5)["auc"]
                hit = sc >= thr_of[dk]
                l = presence_report(gt, np.asarray(rec[lk]), loc.threshold)
                px, py = np.asarray(rec[xk])[pm], np.asarray(rec[yk])[pm]
                err = np.hypot(px - tp[:, 0], py - tp[:, 1])
                e = error_stats(err)
                e_in = f"{error_stats(err[ins])['median']:.2f} m" if ins.any() else "n/a"
                with np.errstate(all="ignore"):
                    cx, cy = np.corrcoef(px, tp[:, 0])[0, 1], np.corrcoef(py, tp[:, 1])[0, 1]
                print(f"{tag}| detector AUC {auc:.3f} recall {hit[pm].mean():.2f} FA {hit[~pm].mean():.2f} | "
                      f"loc-head AUC {l['auc']:.3f} | position median {e['median']:.2f} m (inside coverage: {e_in}, "
                      f"{int(ins.sum())}/{len(ins)} windows), corr x {cx:.2f} y {cy:.2f}")
            c = presence_report(gt, np.asarray(rec["cal"]), 0.5)
            print(f"calibrated (no network, label-free)| detector AUC {c['auc']:.3f} recall {c['recall']:.2f} FA {c['false_alarm']:.2f}")
            f = presence_report(gt, np.asarray(rec["fused"], float), 0.5)
            print(f"fused (adapted)| recall {f['recall']:.3f} false-alarm {f['false_alarm']:.3f}")
            print(f"reference: always guess the mean true position -> median {base['median']:.2f} m (correlation 0)")
            print(f"BN-affine drift: det {ad_det.drift():.3f}, loc {ad_loc.drift():.3f} (trust region {args.max_delta})")
        if gui:
            plt.ioff()
            plt.show()


if __name__ == "__main__":
    main()