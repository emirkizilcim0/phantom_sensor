"""
simulate_sionna_slam.py: replay Sionna recordings through the HumanDetector + localizer (+ the training-free detector).

Works with the trajectory dataset (sessions: the person walks, enters and leaves) and with old window datasets.
Replays the held-out TEST sessions in time order by default, with the same adapter/split as train_dat_offline.py.
Use --transform tx-rx for the original 3DO checkpoints, or let 'auto' detect a fine-tuned (Sionna-native) checkpoint.
"""
import argparse
import sys
import time
from collections import deque
from pathlib import Path

import numpy as np
import torch

root_dir = Path(__file__).resolve().parent.parent
sys.path.append(str(root_dir))
sys.path.append(str(root_dir / "models"))

from models.train_localization import MultiTargetLocalizer, csi_features, decode, error_stats, presence_report
from models.presence_fusion import FusionConfig
from simulation.sionna_common import (CalibratedDetector, NNDetector, adapt_batchnorm, amplitude_report, fit_adapter, inside_frame,
                           load_ckpt, load_geometry, load_sionna, split_indices)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="datasets/sionna_results/synthetic_csi_dataset.npz")
    ap.add_argument("--human-ckpt", required=True)
    ap.add_argument("--multitarget-ckpt", required=True)
    ap.add_argument("--split", choices=["test", "val", "train", "all"], default="test")
    ap.add_argument("--transform", choices=["auto", "none", "tx-rx"], default="auto",
                    help="none = localizer already outputs Sionna coords (fine-tuned ckpt); tx-rx = map the 3DO room to Sionna via TX/RX")
    ap.add_argument("--rx", type=int, default=0)
    ap.add_argument("--hop", type=int, default=25, help="packets between windows (25 = 0.25 s)")
    ap.add_argument("--noise", type=float, default=0.02); ap.add_argument("--agc", type=float, default=0.01)
    ap.add_argument("--strength", type=float, default=1.0, help="scale of the simulated person's effect (see compare_3do_vs_sionna.py)")
    ap.add_argument("--detector", choices=["3do", "calib"], default="3do", help="which detector drives the fusion (the calibrated one is always reported)")
    ap.add_argument("--presence-source", choices=["fusion", "detector"], default="fusion")
    ap.add_argument("--det-thr", type=float, default=None)
    ap.add_argument("--auto-thr", action="store_true", help="3DO detector threshold = 99th pct of its score on empty train windows")
    ap.add_argument("--adabn", action="store_true", help="re-estimate BatchNorm statistics on unlabeled train windows (zero training)")
    ap.add_argument("--w-det", type=float, default=0.5)
    ap.add_argument("--shuffle", action="store_true", help="shuffle the replay order (destroys the trajectory; metrics only)")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--speed", type=float, default=1.0)
    ap.add_argument("--no-gui", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rng = np.random.default_rng(args.seed)

    csi_rx, presence, xy_true, groups = load_sionna(args.data, args.rx, args.strength, hop=args.hop, return_groups=True)
    amplitude_report(csi_rx, presence)
    geo = load_geometry(args.data)
    TX_WORLD, RX_WORLD, (ROOM_W, ROOM_H), WALL_X = geo["tx"], geo["rx"], geo["room"], geo["wall_x"]
    splits = split_indices(presence, xy_true, args.seed, groups=groups)
    adapter, bg = fit_adapter(csi_rx, presence, splits, noise=args.noise, agc=args.agc, seed=args.seed + 1)
    run_idx = np.arange(len(csi_rx)) if args.split == "all" else splits[args.split]
    if args.shuffle:
        run_idx = rng.permutation(run_idx)
    if args.limit:
        run_idx = run_idx[:args.limit]
    print(f"[run] split '{args.split}': {len(run_idx)} windows (present {int(presence[run_idx].sum())})")

    det = NNDetector(args.human_ckpt, device)
    det_thr = args.det_thr if args.det_thr is not None else det.threshold
    fusion_cfg = FusionConfig(w_det=args.w_det, w_loc=1.0 - args.w_det, veto_threshold=0.05, ema=0.5)
    loc = MultiTargetLocalizer(args.multitarget_ckpt, device=device, det_thr=det_thr, fusion_cfg=fusion_cfg)
    loc.set_bg(bg)
    print(f"[loc] window={loc.window} threshold={loc.threshold:.2f} frame centre=({loc.frame.cx:.2f},{loc.frame.cy:.2f}) half={loc.frame.half:.2f}")

    native = (load_ckpt(args.multitarget_ckpt, "cpu")["config"].get("domain") == "sionna") if args.transform == "auto" else args.transform == "none"
    if native:
        s, R, t = 1.0, np.eye(2), np.zeros(2)
        print("[loc] checkpoint is Sionna-native: no coordinate transform")
    else:
        s, R, t = loc._room_to_world(RX_WORLD, TX_WORLD)
        print(f"[loc] 3DO checkpoint: room -> Sionna via TX/RX (scale {s:.3f})")
    to_world = lambda xy: s * (R @ np.asarray(xy, float)) + t
    fr = loc.frame
    corners = np.array([to_world(c) for c in [[fr.cx - fr.half, fr.cy - fr.half], [fr.cx + fr.half, fr.cy - fr.half],
                                                [fr.cx + fr.half, fr.cy + fr.half], [fr.cx - fr.half, fr.cy + fr.half]]])
    cov = inside_frame(xy_true[presence == 1], loc.frame, s, R, t)
    print(f"[loc] {100 * cov.mean():.0f}% of the person positions lie inside the localizer's coverage")

    pool = splits["train"]
    tr_empty = pool[presence[pool] == 0]
    cal_idx = tr_empty[np.linspace(0, len(tr_empty) - 1, min(80, len(tr_empty))).astype(int)]
    calib = CalibratedDetector(adapter, csi_rx, cal_idx, bg, det.window)
    if args.adabn:
        pick = rng.choice(pool, min(512, len(pool)), replace=False)
        f = np.stack([det.features(adapter.adapt(csi_rx[i], det.window)) for i in pick])
        print(f"[adabn] detector: {adapt_batchnorm(det.model, f, device)} BN layers")
        f = np.stack([csi_features(adapter.adapt(csi_rx[i], loc.window), loc.bg) for i in pick])
        print(f"[adabn] localizer: {adapt_batchnorm(loc.net, f, device)} BN layers")
    if args.auto_thr and args.det_thr is None:
        sc = np.concatenate([det.prob(det.features(adapter.adapt(csi_rx[i], det.window))[None]) for i in cal_idx])
        det_thr = float(np.clip(np.quantile(sc, 0.99), 0.2, 0.95))
        print(f"[det] auto threshold {det_thr:.2f}")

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
        gt_trail, = ax_map.plot([], [], "-", color="green", alpha=0.4, lw=1)
        pr_trail, = ax_map.plot([], [], "-", color="red", alpha=0.4, lw=1)
        true_dot, = ax_map.plot([], [], "go", ms=12, alpha=0.5, label="GT human")
        raw_dot, = ax_map.plot([], [], "o", mfc="none", mec="red", ms=10, label="Raw prediction")
        pred_dot, = ax_map.plot([], [], "ro", ms=8, label="Tracked prediction")
        ax_map.legend(loc="upper right", fontsize=8)
        ax_prob.set_ylim(-0.05, 1.05)
        det_line, = ax_prob.plot([], [], color="tab:blue", lw=1.5, label="Det P (3DO)")
        cal_line, = ax_prob.plot([], [], color="tab:purple", lw=1.2, label="Det P (calibrated)")
        loc_line, = ax_prob.plot([], [], color="tab:orange", lw=1.5, label="Loc P")
        fused_line, = ax_prob.plot([], [], color="tab:green", lw=2, ls="--", label="Fused P")
        thr_line, = ax_prob.plot([], [], color="black", lw=1, ls=":", label="3DO thr")
        ax_prob.legend(loc="lower left", ncol=5, fontsize=7)
        hx, hd, hc, hl, hf = (deque(maxlen=100) for _ in range(5))
        gt_hist, pr_hist = deque(maxlen=60), deque(maxlen=60)

    keys = ("gt", "p_det", "p_cal", "p_loc", "fused", "err", "px", "py")
    rec = {k: [] for k in keys}
    try:
        for n, i in enumerate(run_idx):
            if gui and not plt.fignum_exists(fig.number):
                break
            gt, true_pos = int(presence[i]), xy_true[i]
            w_det = adapter.adapt(csi_rx[i], det.window)
            p_det = float(det.prob(det.features(w_det)[None])[0])
            p_cal = calib.prob(w_det)

            x_loc = csi_features(adapter.adapt(csi_rx[i], loc.window), loc.bg)[None]
            with torch.no_grad():
                logits, pres = loc.net(torch.from_numpy(x_loc).to(loc.device))
                p_loc = float(torch.sigmoid(pres)[0])
                raw_xy = to_world(np.asarray(decode(logits, loc.frame)[0], float))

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

            for k, v in zip(keys, (gt, p_det, p_cal, p_loc, fused_present, float(np.linalg.norm(raw_xy - true_pos)) if gt else np.nan, raw_xy[0], raw_xy[1])):
                rec[k].append(v)

            if gui:
                true_dot.set_data([true_pos[0]], [true_pos[1]]) if gt else true_dot.set_data([], [])
                raw_dot.set_data([raw_xy[0]], [raw_xy[1]]) if fused_present else raw_dot.set_data([], [])
                pred_dot.set_data([track_xy[0]], [track_xy[1]]) if track_xy else pred_dot.set_data([], [])
                gt_hist.append(tuple(true_pos)) if gt else gt_hist.clear()
                pr_hist.append(tuple(track_xy)) if track_xy else pr_hist.clear()
                gt_trail.set_data([p[0] for p in gt_hist], [p[1] for p in gt_hist])
                pr_trail.set_data([p[0] for p in pr_hist], [p[1] for p in pr_hist])
                for h, v in zip((hx, hd, hc, hl, hf), (n, p_det, p_cal, p_loc, fused_prob)):
                    h.append(v)
                det_line.set_data(hx, hd); cal_line.set_data(hx, hc); loc_line.set_data(hx, hl); fused_line.set_data(hx, hf)
                thr_line.set_data([hx[0], hx[-1]], [det_thr, det_thr])
                ax_prob.set_xlim(max(0, n - 100), max(100, n))
                fig.suptitle(f"Win {n + 1}/{len(run_idx)} | GT: {'YES' if gt else 'NO'} | 3DO det {p_det:.2f} | calibrated {p_cal:.2f} | Loc {p_loc:.2f} | Fused: {'YES' if fused_present else 'NO'}")
                fig.canvas.draw_idle()
                fig.canvas.flush_events()
                time.sleep(0.05 / args.speed)
    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        gt = np.asarray(rec["gt"]).astype(int)
        if len(gt) and gt.min() != gt.max():
            pm = gt == 1
            tp = xy_true[run_idx[:len(gt)]][pm]
            ins = inside_frame(tp, loc.frame, s, R, t)
            d = presence_report(gt, np.asarray(rec["p_det"]), det_thr)
            c = presence_report(gt, np.asarray(rec["p_cal"]), 0.5)
            l = presence_report(gt, np.asarray(rec["p_loc"]), loc.threshold)
            f = presence_report(gt, np.asarray(rec["fused"], float), 0.5)
            err = np.asarray(rec["err"])[pm]
            e = error_stats(err)
            base = error_stats(np.linalg.norm(tp - xy_true[pool][presence[pool] == 1].mean(0), axis=1))
            px, py = np.asarray(rec["px"])[pm], np.asarray(rec["py"])[pm]
            with np.errstate(all="ignore"):
                cx, cy = np.corrcoef(px, tp[:, 0])[0, 1], np.corrcoef(py, tp[:, 1])[0, 1]
            print(f"\n=========== SUMMARY ({args.split}, {len(gt)} windows) ===========")
            print(f"3DO detector  thr {det_thr:.2f}: AUC {d['auc']:.3f} recall {d['recall']:.3f} false-alarm {d['false_alarm']:.3f}")
            print(f"calibrated (no network): AUC {c['auc']:.3f} recall {c['recall']:.3f} false-alarm {c['false_alarm']:.3f}")
            print(f"loc head      thr {loc.threshold:.2f}: AUC {l['auc']:.3f} recall {l['recall']:.3f} false-alarm {l['false_alarm']:.3f}")
            print(f"fused ({args.detector}, {args.presence_source}): recall {f['recall']:.3f} false-alarm {f['false_alarm']:.3f}")
            print(f"position error (raw): median {e['median']:.2f} m mean {e['mean']:.2f} m p90 {e['p90']:.2f} m | inside coverage: "
                  f"{error_stats(err[ins])['median']:.2f} m ({int(ins.sum())}/{len(ins)} windows)" if ins.any() else f"position error (raw): median {e['median']:.2f} m")
            print(f"reference: always guess the mean person position -> median {base['median']:.2f} m | correlation predicted vs true: x {cx:.2f} y {cy:.2f}")
        if gui:
            plt.ioff()
            plt.show()


if __name__ == "__main__":
    main()