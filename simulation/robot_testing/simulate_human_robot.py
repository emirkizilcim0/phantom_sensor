"""
Replay the saved robot model by default. The original TTA demo is under --legacy-tta.

Fixes vs. the original version
------------------------------
1. Robot no longer reported as human: the spectral classifier is machine-first and
   has a 4th class "both" (see band_filters.py).
2. Calibration pools only use windows whose WHOLE 4 s spectral history is clean
   (the original used every kind==0 window, including the empty period right after
   the human/robot segment, whose 4 s buffer still contained the 25 Hz motor line and
   human motion. That inflated the thresholds).
3. The spectral buffer used bg*gain (scaled) while the raw stream is unscaled; the
   relative signal now uses the raw background.
4. "both" windows are treated as human present (teacher label 1, student present).
5. Robot-only windows from the first half of the robot segment calibrate how much
   low-frequency motion a robot makes alone (skipped from metrics, like the
   fingerprint survey). Disable with --no-robot-cal.
6. The localizer's smoothed position is only updated when a human is declared.
8. "Human while robot is moving": robot motion swamps the low band, so power alone cannot find
   the human. The classifier now also uses the rank structure of the motion across subcarriers
   (one mover vs two), band powers and the HF ratio, via a small logistic model calibrated on
   the FIRST HALF of the robot-only and both blocks. HF ratio is also a second robot cue.
9. Site survey / calibration now uses the first half of EACH block (human-only AND both), so
   the second half of each block is evaluated (originally all human-only windows were skipped).
7. Spectral confusion matrix (truth vs classifier) printed at the end; --no-gui for
   a fast headless run.
"""
import argparse
import sys
import time
from collections import deque
from pathlib import Path

import numpy as np
import torch

root_dir = Path(__file__).resolve().parent.parent.parent
sys.path.append(str(root_dir))
sys.path.append(str(root_dir / "models"))
sys.path.append(str(Path(__file__).resolve().parent))

from simulation.robot_testing.band_filters import LineDetector

ROOM_W, ROOM_H = 8.0, 6.0
TX_WORLD = np.array([0.5, 3.0])
RX_WORLD = np.array([7.0, 3.2])

WINDOW, HOP = 200, 25
LINE_SECONDS = 4.0
# windows back in time that still overlap a 4 s spectral buffer
HIST = int(np.ceil((LINE_SECONDS * 100 - WINDOW) / HOP)) + int(np.ceil(WINDOW / HOP)) + 1  # = 17

NAMES = {0: "empty", 1: "HUMAN", 2: "ROBOT", 3: "BOTH"}
CLS_NAMES = {0: "empty", 1: "human", 2: "robot", 3: "both"}


def clean_history_mask(kind, allowed, hist=HIST):
    """True for window i if windows i-hist..i all have kind in `allowed`."""
    ok = np.isin(kind, list(allowed))
    out = np.zeros(len(kind), dtype=bool)
    for i in range(hist, len(kind)):
        out[i] = ok[i - hist:i + 1].all()
    return out


def compute_line_ratios(csi_stream, bg_raw, n_windows):
    """One dict of spectral features per window (None until the 4 s buffer is full)."""
    lines = LineDetector(100.0, seconds=LINE_SECONDS)
    out = []
    for n in range(n_windows):
        end = WINDOW - 1 + n * HOP
        chunk = (csi_stream[:WINDOW] if n == 0 else csi_stream[end - HOP + 1:end + 1]) / bg_raw[None, :] - 1.0
        lines.push(chunk)
        out.append(lines.ratios() if lines.full else None)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="datasets/robot_test/sionna_robot.npz")
    ap.add_argument("--human-ckpt", default="human_detector_rba.pt")
    ap.add_argument("--multitarget-ckpt", default="localization_3do_rba.pt")
    ap.add_argument("--localizer", choices=["3do", "fingerprint"], default="fingerprint",
                    help="localizer for --legacy-tta")
    ap.add_argument("--speed", type=float, default=1.0, help="recorded-time playback multiplier")
    ap.add_argument("--no-robot-cal", action="store_true",
                    help="do not use robot-only windows to calibrate the 'both' decision")
    ap.add_argument("--no-gui", action="store_true", help="process the replay without opening a window")
    ap.add_argument("--student-ckpt", type=Path, help="saved robot model (default: slam_out/sionna_robot_student.pt)")
    ap.add_argument("--hide-truth", action="store_true", help="hide recorded labels and human XY from the animation")
    ap.add_argument("--benchmark", action="store_true", help="headless comparison on held-out windows")
    ap.add_argument("--proof-csv", type=Path, help="run the held-out benchmark and export window-level predictions")
    ap.add_argument("--legacy-tta", action="store_true", help="run the original teacher-controlled animation")
    args = ap.parse_args()
    if not np.isfinite(args.speed) or args.speed <= 0:
        ap.error("--speed must be positive and finite")
    if args.legacy_tta and (args.student_ckpt or args.benchmark or args.proof_csv or args.hide_truth):
        ap.error("--legacy-tta cannot be combined with saved-model options")
    if not args.legacy_tta:
        if args.no_robot_cal or args.localizer != "fingerprint":
            ap.error("--no-robot-cal and --localizer 3do require --legacy-tta")
        checkpoint = args.student_ckpt or root_dir / "slam_out" / "sionna_robot_student.pt"
        if not checkpoint.is_file():
            ap.error(f"Missing robot model {checkpoint}. Run python -m models.train_tta_student --scenario robot")
        torch.set_num_threads(1)
        if args.benchmark or args.proof_csv is not None:
            from models.train_tta_student import train_robot

            train_robot(None, args.data, None, checkpoint=checkpoint,
                        legacy=(args.human_ckpt, args.multitarget_ckpt), csv_path=args.proof_csv)
        else:
            from simulation.robot_testing.robot_student_replay import run_replay

            run_replay(args.data, checkpoint, gui=not args.no_gui, speed=args.speed,
                       show_truth=not args.hide_truth)
        return

    import matplotlib.pyplot as plt
    import matplotlib.patches as patches
    from models.train_localization import MultiTargetLocalizer, csi_features, decode, Frame
    from simulation.robot_testing.band_filters import HumanRobotClassifier, FEATURE_NAMES
    from simulation.robot_testing.robot_common import (
        CalibratedDetector, DomainAdapter, NNDetector, load_sionna_robot, FingerprintLocalizer,
    )
    from simulation.robot_testing.safe_adaptation import ReplayTrustAdapter, LocalizerReplayTrustAdapter

    gui = not args.no_gui

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(f"Loading {args.data}...")
    csi_rx, presence, xy, groups, kind = load_sionna_robot(args.data)

    raw_data = np.load(args.data)
    csi_stream = raw_data["csi_stream"][:, 0]

    cal_idx = np.flatnonzero(kind == 0)
    adapter = DomainAdapter(45.0, noise_rel=0.0, agc_rel=0.0)
    adapter.fit(csi_rx[cal_idx])
    bg = adapter.clean(csi_rx[cal_idx]).mean(axis=(0, 2)).astype(np.float32)   # scaled bg (for NN / localizers)
    bg_raw = (bg / adapter.gain).astype(np.float32)                            # raw bg (for the raw stream)

    calib = CalibratedDetector(adapter, csi_rx, cal_idx[:80], bg, 200)
    calib.z_thr = 2.0

    det = NNDetector(args.human_ckpt, device)
    loc = MultiTargetLocalizer(args.multitarget_ckpt, device=device, rx_room=RX_WORLD, tx_room=TX_WORLD)
    loc.set_bg(bg)
    loc.frame = Frame(cx=ROOM_W / 2, cy=ROOM_H / 2, half=ROOM_W / 2, grid=64)
    to_world = lambda xy_room: np.asarray(xy_room, float)

    student_det = ReplayTrustAdapter(det.model, scope="bn+head", replay=64, trust_rel=0.5, abs_floor=2.0, lr=1e-3, every=2)
    student_loc = LocalizerReplayTrustAdapter(loc.net, loc.frame, replay=64, trust_rel=0.5, abs_floor=2.0, lr=1e-3, every=2)

    # === SPECTRAL FEATURES + CLASSIFIER CALIBRATION ===
    print("Pre-computing continuous spectral line features...")
    ratios_all = compute_line_ratios(csi_stream, bg_raw, len(csi_rx))
    have = np.array([r is not None for r in ratios_all])
    hf_all = np.zeros(len(csi_rx))
    for i in range(len(csi_rx)):                      # HF ratio per window (same quantity as the red dashed line)
        adapter.adapt(csi_rx[i], 200)
        hf_all[i] = adapter._last_hf_energy / (calib.hf_empty + 1e-9)

    clean_empty = clean_history_mask(kind, {0}) & have
    clean_nonrobot = clean_history_mask(kind, {0, 1}) & have
    clean_robot = clean_history_mask(kind, {2}) & have

    skip_mask = np.zeros(len(csi_rx), dtype=bool)

    first_half = lambda k: np.flatnonzero(kind == k)[:int((kind == k).sum()) // 2]
    robot_cal_idx = np.array([], dtype=int)
    both_cal_idx = np.array([], dtype=int)
    if not args.no_robot_cal:
        robot_cal_idx = np.intersect1d(first_half(2), np.flatnonzero(clean_robot))
        both_cal_idx = np.intersect1d(first_half(3), np.flatnonzero(clean_history_mask(kind, {3}) & have))
        if len(robot_cal_idx) < 10:
            robot_cal_idx = np.array([], dtype=int)
        skip_mask[first_half(2)] = True
        skip_mask[first_half(3)] = True

    calib_empty = [ratios_all[i] for i in np.flatnonzero(clean_empty)]
    calib_nonrobot = [ratios_all[i] for i in np.flatnonzero(clean_nonrobot)]
    calib_robot = [ratios_all[i] for i in robot_cal_idx]
    if len(calib_empty) < 10:
        raise RuntimeError("Not enough clean empty windows to calibrate the spectral classifier.")
    clf = HumanRobotClassifier(calib_empty, calib_nonrobot, calib_robot or None)
    nonrobot_idx = np.flatnonzero(clean_nonrobot)
    clf.fit_hf(hf_all[nonrobot_idx])
    print(f"[clf] calibration windows: empty={len(calib_empty)} nonrobot={len(calib_nonrobot)} "
          f"robot={len(calib_robot)} both={len(both_cal_idx)}")
    print(clf.describe() + f", hf>{clf.hf_thr:.2f}")
    if len(robot_cal_idx) >= 10 and len(both_cal_idx) >= 10:
        auc = clf.fit_separator(([ratios_all[i] for i in robot_cal_idx], hf_all[robot_cal_idx]),
                                ([ratios_all[i] for i in both_cal_idx], hf_all[both_cal_idx]))
        print("[clf] robot-only vs both: feature separability (AUC, 0.5 = useless, 1.0 = perfect)")
        for a, nme in sorted(zip(np.maximum(auc, 1 - auc), FEATURE_NAMES), reverse=True):
            print(f"        {nme:18s} {a:.2f}")
    else:
        print("[clf] no robot/both calibration -> falling back to power rule for 'both'")

    # === SITE SURVEY (Fingerprint) ===
    fp = None
    if args.localizer == "fingerprint":
        survey_idx = np.r_[first_half(1), first_half(3)].astype(int)
        if len(survey_idx) > 10:
            skip_mask[survey_idx] = True

            fp = FingerprintLocalizer(bg, k=7)
            F_survey = np.stack([fp.features(adapter.adapt(csi_rx[i], 200)) for i in survey_idx])
            fp.fit(F_survey, xy[survey_idx])
            print(f"Fingerprint trained (k=7). Will skip {len(survey_idx)} windows.")
    print(f"Windows skipped from evaluation (calibration/survey): {int(skip_mask.sum())}")

    # === GUI ===
    if gui:
        plt.ion()
        fig, (ax_map, ax_prob) = plt.subplots(2, 1, figsize=(11, 10), gridspec_kw={"height_ratios": [3, 1.2]})
        fig.canvas.manager.set_window_title(f"TTA Simulation ({args.localizer})")

        ax_map.set_xlim(0, ROOM_W); ax_map.set_ylim(0, ROOM_H); ax_map.set_aspect("equal")
        ax_map.add_patch(patches.Rectangle((0, 0), ROOM_W, ROOM_H, fill=False, edgecolor="black", lw=2))
        ax_map.plot(*TX_WORLD, "^", color="magenta", ms=12, label="TX")
        ax_map.plot(*RX_WORLD, "s", color="blue", ms=10, label="RX")

        gt_human_dot, = ax_map.plot([], [], "go", ms=14, alpha=0.7, label="GT Human")
        gt_robot_dot, = ax_map.plot([], [], "bs", ms=14, alpha=0.7, label="GT Robot")
        student_dot, = ax_map.plot([], [], "ro", ms=10, label="Prediction")
        student_dot_ring, = ax_map.plot([], [], "o", mfc="none", mec="red", ms=20, alpha=0.4)

        info_text = ax_map.text(0.02, 0.98, "", transform=ax_map.transAxes, va="top", ha="left", fontsize=9,
                                family="monospace", bbox=dict(facecolor="white", alpha=0.9, pad=4))
        ax_map.legend(loc="upper right", fontsize=8)

        ax_prob.set_ylim(-0.05, 1.05); ax_prob.set_xlabel("window"); ax_prob.set_ylabel("probability")
        cal_line, = ax_prob.plot([], [], color="tab:purple", lw=2, label="Teacher (physics)")
        det_line, = ax_prob.plot([], [], color="tab:blue", lw=1.5, label="Student detection")

        ax_hf = ax_prob.twinx()
        ax_hf.set_ylim(0, 10); ax_hf.set_ylabel("HF Ratio", color="tab:red")
        hf_line, = ax_hf.plot([], [], color="tab:red", lw=1.2, ls="--", label="HF ratio")
        ax_hf.axhline(calib.hf_veto_ratio, color="red", ls=":", alpha=0.5)

        ax_prob.axhline(0.5, color="black", ls=":", alpha=0.6)
        ax_prob.legend(loc="upper left", ncol=2, fontsize=8)

    hx = deque(maxlen=300)
    hc, hd, hhf = deque(maxlen=300), deque(maxlen=300), deque(maxlen=300)

    errs_human = []
    presence_hit_human = 0
    presence_miss_human = 0
    presence_false_robot = 0
    presence_false_empty = 0
    n_empty = 0
    robot_only_total = 0

    # rows = truth kind (0 empty,1 human,2 robot,3 both), cols = spectral class
    confusion = np.zeros((4, 4), dtype=int)

    smooth_xy = np.array([4.0, 3.0])
    alpha = 0.3

    print(f"\n>>> TTA MODE ({args.localizer}) | Hard Override Active <<<")

    try:
        for n in range(len(csi_rx)):
            if gui and not plt.fignum_exists(fig.number):
                break
            gt_kind = int(kind[n])

            if skip_mask[n]:
                continue

            w = adapter.adapt(csi_rx[n], 200)
            hf_ratio = adapter._last_hf_energy / (calib.hf_empty + 1e-9)
            p_cal = calib.prob(w)
            f_det = det.features(w)[None]
            p_det = float(det.prob(f_det)[0])

            x_loc = torch.from_numpy(csi_features(w, bg)[None]).to(device)
            with torch.no_grad():
                logits, pres = loc.net(x_loc)
                p_loc = float(torch.sigmoid(pres)[0])
                xy_room = np.asarray(decode(logits, loc.frame)[0], float)

            ratios = ratios_all[n] if n < len(ratios_all) else None

            # === HARD OVERRIDE LOGIC (spectral classifier decides) ===
            cls_pred = -1
            if ratios is not None:
                cls_pred, ev = clf.classify(ratios, hf_all[n])
                confusion[gt_kind, cls_pred] += 1

                if cls_pred in (1, 3):      # human alone, or human + robot
                    p_cal = 1.0
                    teacher_label = 1.0
                    student_present = True
                else:                       # empty room or robot only -> NO human
                    p_cal = 0.0
                    teacher_label = 0.0
                    student_present = False
            else:
                # Warmup (first few windows, spectral buffer not full yet)
                p_cal = calib.prob(w)
                teacher_label = 1.0 if p_cal >= 0.8 else (0.0 if p_cal <= 0.2 else None)
                student_present = p_det > 0.5

            # --- TTA TRAINING ---
            xt = torch.from_numpy(f_det).to(device)
            student_det.add(xt, teacher_label)

            if fp is not None:
                teacher_xy = fp.predict(w)
                if student_present:
                    smooth_xy = (1 - alpha) * smooth_xy + alpha * teacher_xy
                raw_xy_world = smooth_xy
                if teacher_label == 1.0:
                    student_loc.add(x_loc, teacher_xy)
            else:
                raw_xy_world = to_world(xy_room)

            # --- METRICS ---
            if gt_kind in (1, 3):
                err = float(np.linalg.norm(raw_xy_world - xy[n]))
                errs_human.append(err)
                if student_present: presence_hit_human += 1
                else: presence_miss_human += 1
            elif gt_kind == 2:
                robot_only_total += 1
                if student_present: presence_false_robot += 1
            else:
                n_empty += 1
                if student_present: presence_false_empty += 1

            # --- GUI ---
            if gui:
                if gt_kind in (1, 3):
                    gt_human_dot.set_data([xy[n][0]], [xy[n][1]])
                else:
                    gt_human_dot.set_data([], [])

                if gt_kind in (2, 3):
                    gt_robot_dot.set_data([4.0], [3.0])
                else:
                    gt_robot_dot.set_data([], [])

                if student_present:
                    student_dot.set_data([raw_xy_world[0]], [raw_xy_world[1]])
                    student_dot_ring.set_data([raw_xy_world[0]], [raw_xy_world[1]])
                else:
                    student_dot.set_data([], [])
                    student_dot_ring.set_data([], [])

                hx.append(n)
                hc.append(p_cal); hd.append(p_det); hhf.append(hf_ratio)
                cal_line.set_data(hx, hc)
                det_line.set_data(hx, hd)
                hf_line.set_data(hx, hhf)
                ax_prob.set_xlim(max(0, n - 300), max(300, n))

                mean_err = np.mean(errs_human) if errs_human else float("nan")
                status = NAMES[gt_kind]
                cls_name = CLS_NAMES.get(cls_pred, "wait")

                info_text.set_text(
                    f"win {n:3d} | truth: {status:5s}\n"
                    f"teacher p={p_cal:.2f}  student p={p_det:.2f}\n"
                    f"loc method: {args.localizer}\n"
                    f"spectral: {cls_name}\n"
                    f"student pred=({raw_xy_world[0]:4.1f},{raw_xy_world[1]:4.1f})  GT=({xy[n][0]:4.1f},{xy[n][1]:4.1f})\n"
                    f"--- Human windows ---\n"
                    f"hit={presence_hit_human}  miss={presence_miss_human}  mean_err={mean_err:.2f}m\n"
                    f"robot false positives={presence_false_robot}\n"
                    f"--- TTA Drift ---\n"
                    f"Detector: {student_det.drift():.2f} | Localizer: {student_loc.drift():.2f}"
                )

                fig.suptitle(f"TTA ({args.localizer}) | win {n}/{len(csi_rx)} | truth={status} | cls={cls_name}", fontsize=10)

                fig.canvas.draw_idle()
                fig.canvas.flush_events()
                time.sleep(0.02 / args.speed)

    except KeyboardInterrupt:
        print("\nStopped by user.")
    finally:
        print("\n" + "=" * 60)
        print(f"SUMMARY ({args.localizer})")
        print("=" * 60)
        if errs_human:
            print(f"Human/Both windows tracked: {presence_hit_human + presence_miss_human}")
            print(f"  Student correctly detected: {presence_hit_human}")
            print(f"  Student missed:             {presence_miss_human}")
            print(f"  Position mean error:        {np.mean(errs_human):.2f} m")
            print(f"  Position median error:      {np.median(errs_human):.2f} m")
        print(f"Robot-only windows flagged as human: {presence_false_robot} / {robot_only_total}")
        print(f"Empty windows flagged as human:      {presence_false_empty} / {n_empty}")
        print(f"Teacher drift det: {student_det.drift():.2f} | loc: {student_loc.drift():.2f}")

        print("\nSpectral classifier confusion (rows = truth, cols = prediction)")
        print(f"{'':>8s}" + "".join(f"{CLS_NAMES[c]:>8s}" for c in range(4)))
        for r in range(4):
            print(f"{CLS_NAMES[r]:>8s}" + "".join(f"{confusion[r, c]:8d}" for c in range(4)))

        if gui:
            plt.ioff()
            plt.show()


if __name__ == "__main__":
    main()
