"""Adapt a copy of the learned cell scorer to CSI from a robot-carried receiver.

    python -m models.train_robot_grid_localizer

Train on the southern development survey only. Shape of the neural architecture and
the 0.5 m cell definition match RasterLocalizer and the original weights.
"""
import argparse
import csv
from pathlib import Path

import numpy as np
import torch

from models.domain_localizer import link_features
from simulation.s3dis_robot_mission import Window
from slam.robot_rx_interactive import PlanMap
from slam.robot_rx_slam import HISTORY, HOP, RasterLocalizer


def training_examples(recording, pose_csv, source):
    with pose_csv.open(newline="") as f:
        poses = {}
        for row in csv.DictReader(f):
            poses.setdefault(int(row["stop"]), np.array([float(row["robot_x"]), float(row["robot_y"])]))
    examples = []
    with np.load(recording, allow_pickle=False) as z:
        win = Window(z["occ"], z["wall"], z["floor"], float(z["res"]), z["origin"])
        grid = RasterLocalizer(source, PlanMap(win), (*win.origin, *(win.origin + win.size)))
        sense, empty = z["sense_csi"], z["empty_csi"]
        present, xy = z["sense_human_present"], z["sense_human_xy"]
        lengths = z.get("sense_len", np.full(len(sense), sense.shape[1]))
        cal_lengths = z.get("cal_len", np.full(len(empty), empty.shape[1]))
        tx = z["tx"][:2]
        for stop in range(len(sense)):
            ends = np.arange(HISTORY, lengths[stop] + 1, HOP)
            ends = ends[[present[stop, end-HISTORY:end].all() for end in ends]]
            if not len(ends):
                continue
            grid.start_stop(tx, poses[stop], empty[stop, :cal_lengths[stop]])
            features = link_features(sense[stop, ends[:, None] + np.arange(-HISTORY, 0), None, :],
                                     grid.reference)[:, 0]
            x = ((torch.from_numpy(features) - grid.mean) / grid.scale).clamp(-5, 5)
            geom = grid.features(tx, poses[stop])[grid.free]
            distance2 = np.sum((xy[stop, ends-1, None] - grid.cells[None, grid.free]) ** 2, axis=2)
            # A smooth target allows the CSI to support an area of the floor.
            y = (-torch.from_numpy(distance2).float() / (2 * 0.85**2)).softmax(1)
            examples.append((x, geom, y))
    return grid, examples


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mission", type=Path, default=Path("datasets/robot_rx/area1_mission.npz"))
    parser.add_argument("--timeline", type=Path)
    parser.add_argument("--source", type=Path, default=Path("slam_out/domain_localizer.pt"))
    parser.add_argument("--out", type=Path, default=Path("slam_out/robot_grid_localizer.pt"))
    parser.add_argument("--epochs", type=int, default=5)
    args = parser.parse_args()
    if args.epochs < 1 or args.source.resolve() == args.out.resolve():
        parser.error("Use positive epochs and a separate output checkpoint")
    torch.set_num_threads(1)
    torch.manual_seed(71)
    timeline = args.timeline or Path("slam_out/robot_rx") / args.mission.stem / "timeline.csv"
    grid, examples = training_examples(args.mission, timeline, args.source)
    net = grid.net.train()
    optimizer = torch.optim.AdamW(net.parameters(), lr=0.0004)
    for _ in range(args.epochs):
        for i in torch.randperm(len(examples)):
            x, geom, target = examples[i]
            scores = net.link_scores(x, geom)
            loss = -(target * scores.log_softmax(1)).sum(1).mean()
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            optimizer.step()
    state = torch.load(args.source, weights_only=True, map_location="cpu")
    state.update(weights=net.state_dict(), robot_training_file=str(args.mission), robot_epochs=args.epochs)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(state, args.out)
    print(f"{sum(len(x) for x, _, _ in examples)} windows at {len(examples)} stops; saved {args.out}")


if __name__ == "__main__":
    main()
