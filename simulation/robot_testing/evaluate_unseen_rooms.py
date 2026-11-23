"""Unseen-room benchmark: frozen Room A baseline vs. multi-room ERM / adversarial / test-time adaptation.

    python -m simulation.robot_testing.evaluate_unseen_rooms
    python -m simulation.robot_testing.evaluate_unseen_rooms --gui --pipeline pose_erm --data datasets/robot_test/new_room/test_seed_251.npz

Test rooms (none of them is used by any trainer):
  * Room B   datasets/robot_test/new_room/test_seed_251.npz   (empty, human, robot, human + robot, empty)
  * Room C   datasets/robot_test/room_c/test_seed_317.npz, test_seed_331.npz
  * held-out procedural layouts in datasets/robot_test/heldout_rooms/

Every pipeline receives only the room's floor size, Tx/Rx positions, obstacle rectangles
and the first eight seconds of empty CSI. Labels are used for scoring only. Each window is
scored before any adaptation step that could use it. The temporal fusion rule and the
3DO presence network are identical in every pipeline, so differences come from the
detector and localizer.

Pipelines:
  room_a_frozen      3DO network + Room A robot filter + Room A localizer (previous zero-shot system)
  erm                multi-room detector, ordinary training          + cell-scoring localizer
  erm_tta            ERM detector with class-aware online adaptation
  adversarial        room-adversarial detector, frozen
  adversarial_tta    room-adversarial detector + class-aware online adaptation
  adversarial_datta  room-adversarial detector + DATTA marginal moment alignment
  pose_erm           detector that also receives the robot's SLAM pose relative to the link
  pose_erm_tta       pose-aware detector + class-aware online adaptation
  pose_adversarial   pose-aware, room-adversarial detector
  pose_erm_survey    pose_erm adapted to the room with the robot's setup drive (robot-survey calibration,
                     models/robot_survey_calibration.py); the survey file is found automatically for the
                     simulated test rooms or given with --robot-survey

All multi-room pipelines read every ESP32 receiver in the file (``--links N`` keeps the first N).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch

from simulation.robot_testing.evaluate_new_room import STATES, Pipeline, Recording, replay, score

PIPELINES = {
    # name: (detector checkpoint, localizer checkpoint, multi-room models, adaptation)
    "room_a_frozen": ("transfer_room_detector.npz", "transfer_room_localizer.npz", False, False),
    "erm": ("domain_presence_erm.pt", "domain_localizer.pt", True, False),
    "erm_tta": ("domain_presence_erm.pt", "domain_localizer.pt", True, "class"),
    "adversarial": ("domain_presence.pt", "domain_localizer.pt", True, False),
    "adversarial_tta": ("domain_presence.pt", "domain_localizer.pt", True, "class"),
    "adversarial_datta": ("domain_presence.pt", "domain_localizer.pt", True, "marginal"),
    # Robot pose from LiDAR SLAM as an extra detector input (train with --robot-pose).
    "pose_erm": ("domain_presence_pose_erm.pt", "domain_localizer.pt", True, False),
    "pose_erm_tta": ("domain_presence_pose_erm.pt", "domain_localizer.pt", True, "class"),
    "pose_adversarial": ("domain_presence_pose.pt", "domain_localizer.pt", True, False),
    # pose_erm + robot-survey calibration in the test room (calibration step 2).
    "pose_erm_survey": ("domain_presence_pose_erm.pt", "domain_localizer.pt", True, False),
}
SURVEY_PIPELINES = {"pose_erm_survey"}


def default_tests():
    base = Path("datasets/robot_test")
    tests = [base / "new_room" / "test_seed_251.npz", base / "room_c" / "test_seed_317.npz",
             base / "room_c" / "test_seed_331.npz"] + sorted((base / "heldout_rooms").glob("*.npz"))
    return [p for p in tests if p.is_file()]


def build(name, rec, checkpoints, cell_m, survey=None):
    detector, localizer, multi, adapt = PIPELINES[name]
    paths = [checkpoints / f for f in ("3do_presence.pt", detector, localizer)]
    for path in paths:
        if not path.is_file():
            raise SystemExit(f"Checkpoint missing: {path}. Run the training steps in README.md first.")
    if name in SURVEY_PIPELINES:
        from models.robot_survey_calibration import calibrated_checkpoint

        if survey is None:
            raise SystemExit(f"{name} needs a robot survey of this room (--robot-survey, or render them with "
                             "python -m simulation.generate_room_suite --robot-surveys)")
        paths[1] = calibrated_checkpoint(paths[1], survey)
    return Pipeline(name, rec, *paths, cell_m=cell_m, domain_models=multi, adapt=adapt)


def pool(per_recording):
    """Pool window counts across recordings; average stream and grid metrics per recording."""
    tp = sum(r["confusion"]["tp"] for r in per_recording)
    fp = sum(r["confusion"]["fp"] for r in per_recording)
    fn = sum(r["confusion"]["fn"] for r in per_recording)
    tn = sum(r["confusion"]["tn"] for r in per_recording)
    by_state = {}
    for s in STATES:
        n = sum(r["windows_by_state"].get(s, 0) for r in per_recording)
        if n:
            by_state[s] = sum(r["called_human_by_state"].get(s, 0) * r["windows_by_state"].get(s, 0)
                              for r in per_recording) / n
    raw = {}
    if all("detector_before_fusion" in r for r in per_recording):
        for s in STATES:
            n = sum(r["windows_by_state"].get(s, 0) for r in per_recording)
            if n:
                raw[s] = sum(r["detector_before_fusion"]["called_human_by_state"].get(s, 0) * r["windows_by_state"].get(s, 0)
                             for r in per_recording) / n
    delays = [d for r in per_recording for d in r["stream"]["human_entry_to_first_positive_s"]]
    missed = sum(d is None for d in delays)
    hit = [d for d in delays if d is not None]
    out = dict(recordings=len(per_recording), windows=tp + fp + fn + tn,
               accuracy=(tp + tn) / max(1, tp + fp + fn + tn), precision=tp / max(1, tp + fp),
               recall=tp / max(1, tp + fn), f1=2 * tp / max(1, 2 * tp + fp + fn),
               called_human_by_state=by_state, detector_alone_called_human_by_state=raw,
               false_alarm_episodes_per_negative_minute=float(np.mean(
                   [r["stream"]["false_alarm_episodes_per_negative_minute"] or 0 for r in per_recording])),
               median_entry_delay_s=float(np.median(hit)) if hit else None, missed_entries=missed,
               replay_step_p95_ms=float(max(r["stream"]["replay_step_p95_ms"] for r in per_recording)))
    grids = [r["grid"] for r in per_recording if "grid" in r]
    if grids:
        w = np.array([g["windows"] for g in grids], float)
        for key in ("top1_accuracy", "top3_accuracy", "chance_top1", "chance_top3", "detection_and_correct_cell"):
            out[f"grid_{key}"] = float(np.average([g[key] for g in grids], weights=w))
    return out


def markdown(pooled, per_room, names):
    lines = ["| Pipeline | Human recall | F1 | Robot-only called human | Empty called human | "
             "Human+robot recall | Detector alone: robot FA | Top-1 cell | Top-3 cell | FA episodes/min | Entry delay |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    pct = lambda v: "-" if v is None else f"{100 * v:.1f}%"
    for n in names:
        p = pooled[n]
        s = p["called_human_by_state"]
        delay = "-" if p["median_entry_delay_s"] is None else f"{p['median_entry_delay_s']:.2f} s"
        lines.append(f"| {n} | {pct(p['recall'])} | {p['f1']:.3f} | {pct(s.get('robot'))} | {pct(s.get('empty'))} | "
                     f"{pct(s.get('human_and_robot'))} | {pct(p['detector_alone_called_human_by_state'].get('robot'))} | "
                     f"{pct(p.get('grid_top1_accuracy'))} | {pct(p.get('grid_top3_accuracy'))} | "
                     f"{p['false_alarm_episodes_per_negative_minute']:.2f} | "
                     f"{delay} |")
    first = pooled[names[0]]
    if "grid_chance_top1" in first:
        lines.append(f"\nRandom-guess grid baseline (free 1 m cells): top-1 {pct(first['grid_chance_top1'])}, "
                     f"top-3 {pct(first['grid_chance_top3'])}.")
    lines.append("\n### Per test room\n")
    lines.append("| Room | Pipeline | Recall | F1 | Robot-only called human | Top-1 | Top-3 |")
    lines.append("|---|---|---:|---:|---:|---:|---:|")
    for room, results in per_room.items():
        for n in names:
            r = results[n]
            g = r.get("grid", {})
            lines.append(f"| {room} | {n} | {pct(r['recall'])} | {r['f1']:.3f} | "
                         f"{pct(r['called_human_by_state'].get('robot'))} | {pct(g.get('top1_accuracy'))} | "
                         f"{pct(g.get('top3_accuracy'))} |")
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", nargs="+", type=Path, help="test recordings (default: Room B, Room C, held-out layouts)")
    parser.add_argument("--checkpoints", type=Path, default=Path("slam_out"))
    parser.add_argument("--out", type=Path, default=Path("slam_out/unseen_rooms"))
    parser.add_argument("--pipelines", nargs="+", choices=tuple(PIPELINES), default=list(PIPELINES))
    parser.add_argument("--gui", action="store_true", help="animate one pipeline on the first --data recording")
    parser.add_argument("--pipeline", choices=tuple(PIPELINES), default="pose_erm", help="pipeline for --gui")
    parser.add_argument("--localization", choices=("grid", "xy"), default="grid")
    parser.add_argument("--speed", type=float, default=4)
    parser.add_argument("--grid-cell-m", type=float, default=1.0)
    parser.add_argument("--links", type=int, help="use only the first N ESP32 receivers (default: all in the file)")
    parser.add_argument("--calibration", type=Path,
                        help="saved empty-room calibration (models.room_calibration) instead of each recording's first 8 s")
    parser.add_argument("--robot-survey", type=Path,
                        help="robot setup drive of this room for pose_erm_survey (default: found automatically)")
    args = parser.parse_args()
    if not np.isfinite(args.speed) or args.speed <= 0:
        parser.error("--speed must be finite and positive")
    if not np.isfinite(args.grid_cell_m) or args.grid_cell_m < .5 or not (2 * args.grid_cell_m).is_integer():
        parser.error("--grid-cell-m must be a positive multiple of 0.5 m")
    tests = args.data or default_tests()
    if not tests:
        parser.error("No test recordings found. Render them first (see README.md).")
    torch.set_num_threads(1)
    if (args.calibration or args.robot_survey) and len(tests) != 1:
        parser.error("--calibration and --robot-survey belong to one room: give exactly one --data recording")
    from models.robot_survey_calibration import survey_for

    def survey(path):
        return args.robot_survey or survey_for(path)

    def load(path):
        rec = Recording(path, args.links)
        if args.calibration:
            rec.use_calibration(args.calibration)
        return rec

    if args.gui:
        rec = load(tests[0])
        args.data = tests[0]
        replay(args, rec, build(args.pipeline, rec, args.checkpoints, args.grid_cell_m, survey(tests[0])))
        return
    per_room, details = {}, []
    calibration_status = {}
    for path in tests:
        rec = load(path)
        room = f"{path.parent.name}/{path.stem}"
        per_room[room] = {}
        calibration_status[room] = dict(source=rec.calibration_source, motion_ratio=rec.calibration_motion,
                                        ok=bool(rec.calibration_ok))
        for name in args.pipelines:
            if name in SURVEY_PIPELINES and survey(path) is None:
                raise SystemExit(f"No robot survey for {path}; render with --robot-surveys or drop {name}")
            pipeline = build(name, rec, args.checkpoints, args.grid_cell_m, survey(path))
            if pipeline.name != "room_a_frozen" and any(pipeline.same_room.values()):
                raise SystemExit(f"{path} matches a training room geometry; it is not an unseen room")
            result, rows = score(pipeline, rec)
            per_room[room][name] = result
            details += [(room, *row) for row in rows]
            g = result.get("grid", {})
            print(f"{room:34} {name:18} recall {result['recall']:.1%}  F1 {result['f1']:.3f}  "
                  f"robot->human {result['called_human_by_state'].get('robot', float('nan')):.1%}  "
                  f"top1 {g.get('top1_accuracy', float('nan')):.1%} top3 {g.get('top3_accuracy', float('nan')):.1%}",
                  flush=True)
    pooled = {n: pool([per_room[r][n] for r in per_room]) for n in args.pipelines}
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "metrics.json").write_text(json.dumps(dict(
        tests=[str(p) for p in tests], links=args.links or "all", calibration=str(args.calibration or "recording prefix"),
        calibration_status=calibration_status,
        pooled=pooled, per_room=per_room,
        note="Window metrics use 4 s single-state windows after calibration; grid metrics use human windows."),
        indent=2) + "\n", encoding="utf-8")
    table = markdown(pooled, per_room, args.pipelines)
    (args.out / "summary.md").write_text("# Unseen-room benchmark\n\n" + table, encoding="utf-8")
    import csv
    with (args.out / "predictions.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(("room", "pipeline", "end_packet", "time_s", "state", "called_human", "final_probability",
                         "pred_x", "pred_y", "true_x", "true_y", "presence_3do_score", "detector_score",
                         "final_score", "predicted_cell", "true_cell"))
        writer.writerows(details)
    print("\n" + table)
    print(f"Saved {args.out / 'metrics.json'}, {args.out / 'summary.md'} and {args.out / 'predictions.csv'}")


if __name__ == "__main__":
    main()
