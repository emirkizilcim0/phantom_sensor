"""
simulate_online_tta.py: Online, label-free test-time adaptation (Teacher-Student) of 3DO models.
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
import torch.nn.functional as F

root_dir = Path(__file__).resolve().parent.parent
sys.path.append(str(root_dir))
sys.path.append(str(root_dir / "models"))

from models.train_localization import MultiTargetLocalizer, csi_features, decode, error_stats, presence_report, localization_loss
from models.presence_fusion import FusionConfig
from simulation.sionna_common import CalibratedDetector, DomainAdapter, NNDetector, FingerprintLocalizer, amplitude_report, inside_frame, load_geometry, load_sionna, window_fraction

ROOM_W, ROOM_H = 8.0, 6.0
TX_WORLD = np.array([0.5, 3.0])
RX_WORLD = np.array([7.0, 3.2])
WALL_X = 2.0

# ------------------------------------------------------------------ online adaptation
class OnlineAdapter:
    """Teacher-Student Adaptation. Updates network weights using pseudo-labels."""
    def __init__(self, model, frame=None, mode="tent", lr=1e-5, max_delta=0.05, buf=64, every=4, min_batch=16):
        self.model, self.frame, self.mode = model, frame, mode
        self.buf, self.every, self.min_batch, self.n = deque(maxlen=buf), every, min_batch, 0
        self.max_delta = max_delta
        
        self.params = [p for p in model.parameters() if p.requires_grad]
        self.anchor = [p.detach().clone() for p in self.params]
        
        if mode == "tent":
            self.opt = torch.optim.Adam(self.params, lr=lr)

    def update(self, x, pseudo_presence, pseudo_xy=None, teacher_conf=1.0):
        if self.mode == "none" or teacher_conf < 0.8:
            return # Only learn when the Teacher is highly confident
            
        self.buf.append((x.detach(), pseudo_presence, pseudo_xy))
        self.n += 1
        if self.n % self.every or len(self.buf) < self.min_batch:
            return
            
        xb = torch.cat([b[0] for b in self.buf])
        yb_pres = torch.tensor([b[1] for b in self.buf], dtype=torch.float32).to(xb.device)
        
        n_pos = (yb_pres > 0.5).sum().item()
        n_neg = (yb_pres <= 0.5).sum().item()
        if n_pos == 0 or n_neg == 0:
            return # Skip if batch is all empty or all human
            
        pos_weight = torch.tensor([n_neg / max(n_pos, 1)], device=xb.device)
        
        self.model.train()
        
        if self.frame is None:  # Detector
            logits = self.model(xb)
            loss = F.binary_cross_entropy_with_logits(logits[:, 1], yb_pres, pos_weight=pos_weight)
        else:                   # Localizer
            yb_xy = torch.tensor([b[2] for b in self.buf], dtype=torch.float32).to(xb.device)
            logits, pres = self.model(xb)
            loss, _ = localization_loss(
                logits, pres, yb_pres, yb_xy, self.frame, 
                sigma_m=0.5, pos_weight=pos_weight.item()
            )
        
        self.opt.zero_grad(set_to_none=True)
        loss.backward()
        self.opt.step()
        
        with torch.no_grad():
            for p, a in zip(self.params, self.anchor):
                p.copy_(torch.min(torch.max(p, a - self.max_delta), a + self.max_delta))
                
        self.model.eval()

    def drift(self):
        return max((float((p.detach() - a).abs().max()) for p, a in zip(self.params, self.anchor)), default=0.0)


def make_stream(empty_idx, human_idx, e_len, h_len):
    out, ei, hi = [], 0, 0
    while ei < len(empty_idx) or hi < len(human_idx):
        out += list(empty_idx[ei:ei + e_len]); ei += e_len
        out += list(human_idx[hi:hi + h_len]); hi += h_len
    return np.asarray(out, dtype=np.int64)


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="datasets/sionna_results/sionna_walk.npz")
    ap.add_argument("--human-ckpt", required=True)
    ap.add_argument("--multitarget-ckpt", required=True)
    ap.add_argument("--student-ckpt", help="Drive presence and XY with a saved walking TTA student")
    ap.add_argument("--adapt", choices=["none", "bn", "tent"], default="tent")
    ap.add_argument("--strength", type=float, default=1.0)
    ap.add_argument("--presence-source", choices=["fusion", "detector"], default="detector")
    ap.add_argument("--localizer", choices=["3do", "fingerprint"], default="fingerprint")
    ap.add_argument("--fp-sessions", type=int, default=3)
    ap.add_argument("--detector", choices=["3do", "calib"], default="calib")
    ap.add_argument("--calib", type=int, default=60)
    ap.add_argument("--bn-momentum", type=float, default=0.02)
    ap.add_argument("--lr", type=float, default=1e-5) 
    ap.add_argument("--max-delta", type=float, default=0.05) 
    ap.add_argument("--w-det", type=float, default=0.5)
    ap.add_argument("--recal-every", type=int, default=20)
    ap.add_argument("--fixed-thr", action="store_true") 
    ap.add_argument("--e-len", type=int, default=25); ap.add_argument("--h-len", type=int, default=40)
    ap.add_argument("--no-interleave", action="store_true")
    ap.add_argument("--noise", type=float, default=0.065); ap.add_argument("--agc", type=float, default=0.01)
    ap.add_argument("--rx", type=int, default=0)
    ap.add_argument("--hop", type=int, default=25)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--speed", type=float, default=1.0)
    ap.add_argument("--no-gui", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    student = None
    if args.student_ckpt:
        if args.localizer != "fingerprint" or args.presence_source != "detector":
            ap.error("--student-ckpt requires --localizer fingerprint and --presence-source detector")
        from models.train_tta_student import Student

        student = Student(args.student_ckpt)
        if student.kind != "walk":
            ap.error("--student-ckpt requires a walking student checkpoint")
        config = student.config
        if (args.noise, args.agc, args.hop) != (config["noise"], config["agc"], config["hop"]):
            ap.error("Use the student checkpoint's noise, AGC and hop settings")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rng = np.random.default_rng(args.seed)

    # ---- data
    csi_rx, presence, xy_true, groups = load_sionna(args.data, args.rx, args.strength, hop=args.hop, return_groups=True)
    geo = load_geometry(args.data)
    TX_WORLD, RX_WORLD, (ROOM_W, ROOM_H), WALL_X = geo["tx"], geo["rx"], geo["room"], geo["wall_x"]
    amplitude_report(csi_rx, presence)
    humans = np.flatnonzero(presence == 1)
    frac_all = window_fraction(args.data, 200, args.hop) if groups is not None else None
    
    fp_g = []
    if groups is not None:
        sessions = list(np.unique(groups))
        empty_sessions = [g for g in sessions if presence[groups == g].sum() == 0]
        cal_g = empty_sessions[0] if empty_sessions else sessions[0]
        cal = np.flatnonzero(groups == cal_g)[:args.calib]
        walk_sessions = [g for g in sessions if g != cal_g]
        fp_g = walk_sessions[:args.fp_sessions] if args.localizer == "fingerprint" else []
        if student is not None and fp_g != student.config["survey_sessions"]:
            ap.error("Use the student checkpoint's survey sessions")
        stream = np.flatnonzero((groups != cal_g) & ~np.isin(groups, fp_g))
    else:
        if student is not None:
            ap.error("--student-ckpt requires a continuous session dataset")
        empties = rng.permutation(np.flatnonzero(presence == 0))
        cal = empties[:args.calib]
        rest_empty = np.sort(empties[args.calib:])
        stream = np.concatenate([rest_empty, humans]) if args.no_interleave else make_stream(rest_empty, humans, args.e_len, args.h_len)
    if args.limit:
        stream = stream[:args.limit]

    # ---- calibration
    adapter = DomainAdapter(45.0, args.noise, args.agc, args.seed)
    adapter.fit(csi_rx[cal])
    bg = adapter.clean(csi_rx[cal]).mean(axis=(0, 2)).astype(np.float32)
    if student is not None and not np.allclose(bg, student.config["bg"].numpy()):
        ap.error("The student's saved empty-room reference differs from this replay's reference")
    
    fp = None
    if args.localizer == "fingerprint":
        fit_idx = np.flatnonzero(np.isin(groups, fp_g) & (frac_all >= 0.95) & (presence == 1))
        fp = FingerprintLocalizer(bg, k=3)
        fp.fit(np.stack([fp.features(adapter.adapt(csi_rx[i], 200)[-100:]) for i in fit_idx]), xy_true[fit_idx])

    # ---- models
    det = NNDetector(args.human_ckpt, device)
    fusion_cfg = FusionConfig(w_det=args.w_det, w_loc=1.0 - args.w_det, veto_threshold=0.05, ema=0.5)
    loc = MultiTargetLocalizer(args.multitarget_ckpt, device=device, det_thr=det.threshold, fusion_cfg=fusion_cfg)
    loc.set_bg(bg)
    
    s, R, t = loc._room_to_world(RX_WORLD, TX_WORLD)
    to_world = lambda xy: s * (R @ np.asarray(xy, float)) + t
    to_room = lambda xy: R.T @ ((np.asarray(xy, float) - t) / s)
    
    froz_det, froz_net = copy.deepcopy(det.model).eval(), copy.deepcopy(loc.net).eval()
    det_thr = det.threshold if args.fixed_thr else 0.5
    calib = CalibratedDetector(adapter, csi_rx, cal, bg, det.window)
    
    ad_det = OnlineAdapter(det.model, frame=None, mode=args.adapt, lr=args.lr, max_delta=args.max_delta)
    ad_loc = OnlineAdapter(loc.net, frame=loc.frame, mode=args.adapt, lr=args.lr, max_delta=args.max_delta)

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
        if student is not None:
            student_line, = ax_prob.plot([], [], color="tab:red", lw=2, label="Saved student (drives decisions)")
            hs = deque(maxlen=100)
            cal_line.set_label("Calibrated teacher")
        ax_prob.legend(loc="lower left", ncol=4, fontsize=7)
        hx, hd, hfd, hl, hf, hc, hg = (deque(maxlen=100) for _ in range(7))

    keys = ("gt", "det", "det0", "loc", "loc0", "fused", "x", "y", "x0", "y0", "thr", "cal",
            "student", "student_x", "student_y")
    rec = {k: [] for k in keys}
    
    try:
        for n, i in enumerate(stream):
            if gui and not plt.fignum_exists(fig.number):
                break
            gt, true_pos = int(presence[i]), xy_true[i]

            w_det = adapter.adapt(csi_rx[i], det.window)
            f_det = det.features(w_det)[None]
            p_cal = calib.prob(w_det)          
            p_det = float(det.prob(f_det)[0])
            
            x_loc = torch.from_numpy(csi_features(adapter.adapt(csi_rx[i], loc.window), loc.bg)[None]).to(device)
            with torch.no_grad():
                logits, pres = loc.net(x_loc)
                p_loc = float(torch.sigmoid(pres)[0])
                raw_xy = to_world(np.asarray(decode(logits, loc.frame)[0], float))
                if fp is not None:
                    raw_xy = fp.predict(w_det[-100:])

                p_det0 = float((1.0 - froz_det(torch.from_numpy(f_det).to(device)).softmax(1)[:, 0])[0])
                logits0, pres0 = froz_net(x_loc)
                p_loc0 = float(torch.sigmoid(pres0)[0])
                raw_xy0 = to_world(np.asarray(decode(logits0, loc.frame)[0], float))

            # 1. Teacher Pseudo-Labels
            teacher_presence = 1.0 if p_cal >= 0.5 else 0.0
            teacher_conf = abs(p_cal - 0.5) * 2.0 
            teacher_xy_room = to_room(raw_xy) if teacher_presence > 0.5 else np.zeros(2)

            # 2. Fusion
            p_used, thr_used = (p_cal, 0.5) if args.detector == "calib" else (p_det, det_thr)
            loc.fusion.update_detector(prob=p_used, thr=thr_used)
            info = loc.fusion.update(p_loc)
            fused_present = bool(info["present"]) if args.presence_source == "fusion" else bool(p_used >= thr_used)
            fused_prob = 1.0 / (1.0 + np.exp(-float(info.get("margin", 0.0))))
            p_student, display_xy = float("nan"), raw_xy
            if student is not None:
                probability, estimate = student.predict_windows(w_det[None])
                p_student, display_xy = float(probability[0]), estimate[0]
                fused_present = p_student >= 0.5
            
            track_xy = None
            if fused_present:
                tracks = loc.tracker.update(display_xy.reshape(1, 2))
                if tracks:
                    track_xy = (tracks[0]["x"], tracks[0]["y"])
            else:
                loc.tracker.update(np.zeros((0, 2)))

            # 3. Update the Neural Networks using the Teacher's labels
            ad_det.update(torch.from_numpy(f_det).to(device), teacher_presence, teacher_conf=teacher_conf)
            ad_loc.update(x_loc, teacher_presence, teacher_xy_room, teacher_conf=teacher_conf)

            for k, v in zip(keys, (gt, p_det, p_det0, p_loc, p_loc0, fused_present, raw_xy[0], raw_xy[1],
                                   raw_xy0[0], raw_xy0[1], det_thr, p_cal, p_student, *display_xy)):
                rec[k].append(v)

            if gui:
                true_dot.set_data([true_pos[0]], [true_pos[1]]) if gt else true_dot.set_data([], [])
                raw_dot.set_data([display_xy[0]], [display_xy[1]]) if fused_present else raw_dot.set_data([], [])
                pred_dot.set_data([track_xy[0]], [track_xy[1]]) if track_xy else pred_dot.set_data([], [])
                gt_hist.append(tuple(true_pos)) if gt else gt_hist.clear()
                pr_hist.append(tuple(track_xy)) if track_xy else pr_hist.clear()
                gt_trail.set_data([p[0] for p in gt_hist], [p[1] for p in gt_hist])
                pr_trail.set_data([p[0] for p in pr_hist], [p[1] for p in pr_hist])
                
                for h, v in zip((hx, hd, hfd, hl, hf, hc, hg), (n, p_det, p_det0, p_loc, fused_prob, p_cal, float(gt))):
                    h.append(v)
                det_line.set_data(hx, hd); fdet_line.set_data(hx, hfd); loc_line.set_data(hx, hl); fused_line.set_data(hx, hf); cal_line.set_data(hx, hc); gt_line.set_data(hx, hg)
                thr_line.set_data([hx[0], hx[-1]], [det_thr, det_thr])
                if student is not None:
                    hs.append(p_student)
                    student_line.set_data(hx, hs)
                ax_prob.set_xlim(max(0, n - 100), max(100, n))
                
                fig.suptitle(f"Teacher-Student TTA | Win {n+1}/{len(stream)} | GT: {'YES' if gt else 'NO'} | "
                             f"3DO det {p_det:.2f} (frozen {p_det0:.2f}) | CALIBRATED {p_cal:.2f} | Loc {p_loc:.2f} | drift {max(ad_det.drift(), ad_loc.drift()):.3f}")
                fig.canvas.draw_idle()
                fig.canvas.flush_events()
                time.sleep(0.05 / args.speed)
                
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
                print(f"\n[eval] {int((~keep).sum())} windows straddle an enter/leave moment and are excluded")
            pm = gt == 1
            tp = xy_true[used][pm]
            base = error_stats(np.linalg.norm(tp - tp.mean(0), axis=1))
            print(f"\n=========== SUMMARY: {len(gt)} streamed windows, --adapt {args.adapt} ===========")
            ins = inside_frame(tp, loc.frame, s, R, t)
            thr_of = {"det0": np.full(len(gt), det_thr), "det": np.asarray(rec["thr"])}
            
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
            if student is None:
                print(f"fused (adapted)| recall {f['recall']:.3f} false-alarm {f['false_alarm']:.3f}")
            else:
                student_error = error_stats(np.hypot(rec["student_x"][pm] - tp[:, 0],
                                                     rec["student_y"][pm] - tp[:, 1]))
                print(f"saved student | recall {f['recall']:.3f} false-alarm {f['false_alarm']:.3f} "
                      f"| position median {student_error['median']:.2f} m")
            print(f"reference: always guess the mean true position -> median {base['median']:.2f} m (correlation 0)")
            print(f"BN-affine drift: det {ad_det.drift():.3f}, loc {ad_loc.drift():.3f} (trust region {args.max_delta})")
            
        if gui:
            plt.ioff()
            plt.show()

if __name__ == "__main__":
    main()
