"""Render the multi-room Sionna suite used for unseen-room training and testing.

    python -m simulation.generate_room_suite                 # 24 source layouts x 2 + 4 held-out layouts
    python -m simulation.generate_room_suite --source-layouts 12 --recordings-per-layout 2

Source layouts (``--room random --layout-seed 1..N``, ``train`` timeline) go to
datasets/robot_test/random_rooms/. Held-out layouts use layout seeds 101+ and the
``test`` timeline (empty, human, robot, human + robot, empty) and go to
datasets/robot_test/heldout_rooms/. Rooms B and C test recordings are rendered here too;
the trainers refuse their paths, so they stay unseen. Every room gets ``--receivers``
ESP32 receivers (default 4). Existing files are skipped unless ``--force``.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
SOURCE_DIR = Path("datasets/robot_test/random_rooms")
HELDOUT_DIR = Path("datasets/robot_test/heldout_rooms")


def jobs(args):
    for layout in range(1, args.source_layouts + 1):
        for k in range(args.recordings_per_layout):
            seed = 1000 + 10 * layout + k
            yield layout, "train", seed, args.source_dir / f"layout_{layout:02d}_seed_{seed}.npz"
    for layout in range(101, 101 + args.heldout_layouts):
        seed = 5000 + layout
        yield layout, "test", seed, args.heldout_dir / f"layout_{layout}_seed_{seed}.npz"
    # Fixed unseen test rooms B and C (same seeds and routes as the original single-receiver files).
    yield "b", "test", 251, Path("datasets/robot_test/new_room/test_seed_251.npz")
    yield "c", "single", 317, Path("datasets/robot_test/room_c/test_seed_317.npz")
    yield "c", "single", 331, Path("datasets/robot_test/room_c/test_seed_331.npz")
    if args.robot_surveys:
        # Robot setup drives (no person) for robot-survey calibration: validation and test rooms.
        survey_dir = Path("datasets/robot_test/robot_surveys")
        for layout in (6, 12, 18, 24, *range(101, 101 + args.heldout_layouts)):
            yield layout, "robot_survey", 7000 + layout, survey_dir / f"layout_{layout:02d}_survey.npz"
        yield "b", "robot_survey", 7201, survey_dir / "room_b_survey.npz"
        yield "c", "robot_survey", 7301, survey_dir / "room_c_survey.npz"
    if args.human_walks:
        # Setup walks (one person, LiDAR-tracked) for human-walk calibration: validation and test rooms.
        walk_dir = Path("datasets/robot_test/human_walks")
        for layout in (6, 12, 18, 24, *range(101, 101 + args.heldout_layouts)):
            yield layout, "human_walk", 8000 + layout, walk_dir / f"layout_{layout:02d}_walk.npz"
        yield "b", "human_walk", 8201, walk_dir / "room_b_walk.npz"
        yield "c", "human_walk", 8301, walk_dir / "room_c_walk.npz"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source-layouts", type=int, default=24)
    parser.add_argument("--recordings-per-layout", type=int, default=2)
    parser.add_argument("--heldout-layouts", type=int, default=4)
    parser.add_argument("--source-dir", type=Path, default=SOURCE_DIR)
    parser.add_argument("--heldout-dir", type=Path, default=HELDOUT_DIR)
    parser.add_argument("--receivers", type=int, default=4, help="ESP32 receivers per room (1 = original single link)")
    parser.add_argument("--force", action="store_true", help="re-render files that already exist")
    parser.add_argument("--robot-surveys", action="store_true",
                        help="also render robot-only setup drives for validation and test rooms (robot-survey calibration)")
    parser.add_argument("--human-walks", action="store_true",
                        help="also render one-person setup walks for validation and test rooms (human-walk calibration)")
    args = parser.parse_args()
    todo = [j for j in jobs(args) if args.force or not j[3].is_file()]
    print(f"{len(todo)} recordings to render", flush=True)
    start = perf_counter()
    for i, (layout, timeline, seed, out) in enumerate(todo, 1):
        room = ["--room", layout] if isinstance(layout, str) else ["--room", "random", "--layout-seed", str(layout)]
        cmd = [sys.executable, "-m", "simulation.robot_testing.sionna_new_room_experiment", *room,
               "--timeline", timeline, "--seed", str(seed), "--receivers", str(args.receivers), "--out", str(out)]
        result = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
        if result.returncode:
            print(result.stdout[-2000:], result.stderr[-4000:], flush=True)
            raise SystemExit(f"Failed on {out}")
        print(f"[{i}/{len(todo)}] {out}  ({perf_counter() - start:.0f}s elapsed)", flush=True)


if __name__ == "__main__":
    main()
