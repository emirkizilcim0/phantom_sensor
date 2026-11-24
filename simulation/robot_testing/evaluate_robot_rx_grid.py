"""Assess the frozen single-link localizer on S3DIS robot missions before detector gating.

    python -m simulation.robot_testing.evaluate_robot_rx_grid --mission datasets/robot_rx/area1_mission.npz

Compare the same checkpoint with all walkable cells versus a hard LiDAR visibility
mask. Rx inputs come from the saved SLAM patrol timeline. Person positions and
simulated robot poses are read only to score predictions and group test windows.
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

from simulation.s3dis_robot_mission import Window, line_of_sight
from slam.robot_rx_interactive import PlanMap
from slam.robot_rx_slam import HISTORY, HOP, RasterLocalizer


def metrics(rows):
    if not rows:
        return {"windows": 0}
    a = np.asarray(rows)
    return dict(windows=len(rows), top1=float(a[:, 0].mean()), top3=float(a[:, 1].mean()),
                median_position_error_m=float(np.median(a[:, 2])), mean_true_cell_mass=float(a[:, 3].mean()),
                true_region_has_candidate=float(a[:, 4].mean()))


def evaluate(path, timeline, checkpoint):
    with timeline.open(newline="") as f:
        poses = {}
        for row in csv.DictReader(f):
            poses.setdefault(int(row["stop"]), np.array([float(row["robot_x"]), float(row["robot_y"])]))
    with np.load(path, allow_pickle=False) as z:
        win = Window(z["occ"], z["wall"], z["floor"], float(z["res"]), z["origin"])
        plan = PlanMap(win)
        tx = z["tx"][:2]
        models = {mode: RasterLocalizer(checkpoint, plan, (*win.origin, *(win.origin + win.size)))
                  for mode in ("hidden", "free")}
        groups = ("all_human", "true_nlos", "true_los", "on_segment", "off_segment")
        rows = {mode: {g: [] for g in groups} for mode in models}
        cells = models["free"].cells
        size = np.ceil(win.size).astype(int)
        region = (np.floor(cells - win.origin).astype(int) @ np.array([size[1], 1])).astype(int)
        empty, sense = z["empty_csi"], z["sense_csi"]
        xy, present = z["sense_human_xy"], z["sense_human_present"]
        cal_len = z.get("cal_len", np.full(len(empty), empty.shape[1]))
        sense_len = z.get("sense_len", np.full(len(sense), sense.shape[1]))
        actual_rx = z["stop_patrol_pose"][:, :2]
        for stop in range(len(sense)):
            rx = poses[stop]
            visible = plan.visible(rx, cells)
            for model in models.values():
                model.start_stop(tx, rx, empty[stop, :cal_len[stop]])
            for end in range(HISTORY, int(sense_len[stop]) + 1, HOP):
                history = sense[stop, end-HISTORY:end]
                for mode, model in models.items():
                    allowed = model.free & (~visible if mode == "hidden" else True)
                    belief = model.update(history, allowed)
                    if not present[stop, end-HISTORY:end].all():
                        continue
                    person = xy[stop, end - 1]
                    true_region = int(np.floor(person - win.origin).astype(int) @ np.array([size[1], 1]))
                    mass = np.bincount(region, weights=belief, minlength=int(size.prod()))
                    order = np.argsort(-mass, kind="stable")
                    guess = cells[np.argmax(np.where(region == order[0], belief, -1))]
                    value = (order[0] == true_region, true_region in order[:3], np.linalg.norm(guess - person),
                             mass[true_region], bool(np.any(allowed & (region == true_region))))
                    link = actual_rx[stop] - tx
                    along = (person - tx) @ link / max(link @ link, 1e-9)
                    on_segment = (0 <= along <= 1 and np.linalg.norm(person - tx - along * link) <= 1)
                    los = line_of_sight(win, actual_rx[stop], person) and np.linalg.norm(actual_rx[stop] - person) < 10
                    for group in ("all_human", "true_los" if los else "true_nlos",
                                  "on_segment" if on_segment else "off_segment"):
                        rows[mode][group].append(value)
        return {"mission": str(path), "checkpoint": str(checkpoint), "estimated_poses": str(timeline),
                "notes": "1 m regions, 4 s single-state human windows, 0.25 s hop, no presence or LiDAR detection gating. "
                         "On segment means within 1 m perpendicular to the finite Tx-Rx segment. "
                         "LoS requires unblocked ground truth within 10 m. Overlapping windows are correlated.",
                "results": {mode: {g: metrics(values) for g, values in grouped.items()} for mode, grouped in rows.items()}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mission", required=True, type=Path)
    parser.add_argument("--timeline", type=Path)
    parser.add_argument("--checkpoint", type=Path, default=Path("slam_out/domain_localizer.pt"))
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    folder = Path("slam_out/robot_rx") / args.mission.stem
    report = evaluate(args.mission, args.timeline or folder / "timeline.csv", args.checkpoint)
    out = args.out or folder / "grid_comparison.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    for mode, result in report["results"].items():
        print(mode, result["all_human"], "on segment", result["on_segment"])
    print(out)


if __name__ == "__main__":
    main()
