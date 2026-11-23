"""Replay the trained pipeline in a room it was never designed or trained for.

The room is the Sionna walking scene ``datasets/sionna_results/sionna_walk.npz``
(8 x 6 m, Tx at (0.5, 3.0), Rx at (7.0, 3.2)), which differs from the robot test room
in size, walls and link position.

* Presence: the 3DO-trained network (``slam_out/3do_presence.pt``), never trained on any
  Sionna data. It only receives the empty-room recording (session 0) as its reference.
* Position: the room localizer, calibrated on walking sessions 1-3 of this room
  (train it with the command below). Sessions 4-8 are never used for training and are
  what this replay shows and scores.

There is no robot in this scene, so robot rejection is not part of this test.

    python -m models.transfer_room_localizer --sessions-file datasets/sionna_results/sionna_walk.npz --train-sessions 1 2 3 --out slam_out/walk_room_localizer.npz --metrics slam_out/walk_room_localizer_dev.json
    python .\\simulation\\unseen_room_replay.py --gui --speed 4
    python .\\simulation\\unseen_room_replay.py
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from models.transfer_room_detector import PresenceFilter
from models.transfer_room_localizer import TransferRoomLocalizer
from simulation.robot_testing.robot_student_replay import Frame, HISTORY, HOP, ReplayView, SAMPLE_RATE

FORGET_FRAMES = 8          # 2 s without a person before the position track is dropped


def load_stream(path, sessions):
    """Empty-room reference (session 0) and the chosen walking sessions joined into one stream."""
    with np.load(path, allow_pickle=False) as z:
        csi = np.abs(z["csi_stream"][:, 0]).astype(np.float32)
        session = np.asarray(z["session_t"]).astype(int)
        human = np.asarray(z["present_t"], dtype=bool)
        xy = np.asarray(z["xy_t"], dtype=np.float64)
        geometry = np.asarray([z[name][:2] for name in ("tx", "rx", "room")], dtype=np.float64)
    empty = csi[session == 0]
    keep = np.isin(session, sessions)
    return empty, csi[keep], human[keep], xy[keep], session[keep], geometry


class UnseenRoomPipeline:
    labels = ("3DO presence network", "Human (filtered)")
    colors = ("#3259ba", "#087f69")

    def __init__(self, presence_ckpt, localizer_ckpt, empty, geometry):
        from models.train_presence_3do import SupervisedPresenceModel

        self.presence = SupervisedPresenceModel(presence_ckpt, empty_packets=empty)
        self.localizer = TransferRoomLocalizer(localizer_ckpt, empty)
        if not np.allclose(self.localizer.geometry, geometry, atol=1e-6):
            raise ValueError("The localizer was calibrated in a different room. Train it on this room's walks first.")
        self.filter = PresenceFilter()
        self.threshold = 0.5
        self.reset()

    def reset(self):
        self.filter.reset()
        self.localizer.reset()
        self.absent = FORGET_FRAMES

    def step(self, history):
        score = float(self.presence.predict_histories(history[None])[0][0])
        belief = self.filter.update([score], [float(self.presence.threshold)])
        self.absent = 0 if belief >= self.threshold else self.absent + 1
        xy = self.localizer.track(history, presence=float(self.absent < FORGET_FRAMES))
        return belief, xy, np.array([score, belief])


def frames(model, csi, human, xy, session):
    model.reset()
    for end in range(HOP, len(csi) + 1, HOP):
        start = end - HISTORY
        if start < 0 or session[start] != session[end - 1]:
            # A new session starts: wait for 4 s of CSI from it, and restart the track.
            if start >= 0 and session[end - 1] != session[end - HOP - 1 if end > HOP else 0]:
                model.reset()
            yield Frame(end / SAMPLE_RATE, None, None, int(human[end - 1]), xy[end - 1]), None
            continue
        belief, position, scores = model.step(csi[start:end])
        decision = bool(belief >= model.threshold)
        yield Frame(end / SAMPLE_RATE, np.array([1 - belief, belief]), position if decision else None,
                    int(human[end - 1]), xy[end - 1], None, decision, scores), (end, belief, position)


def benchmark(args, model, csi, human, xy, session):
    rows = []
    for frame, out in frames(model, csi, human, xy, session):
        if out is None:
            continue
        end, belief, position = out
        clean = human[end - HISTORY:end].all() or not human[end - HISTORY:end].any()
        if clean:
            rows.append((bool(human[end - 1]), belief >= model.threshold, np.linalg.norm(position - xy[end - 1])))
    truth = np.array([r[0] for r in rows]); detected = np.array([r[1] for r in rows])
    error = np.array([r[2] for r in rows])[truth]
    centre = np.median(np.linalg.norm(xy[human] - model.localizer.mean_position, axis=1))
    result = dict(room="sionna_walk.npz (8 x 6 m), never used to train the presence network",
                  test_sessions=args.sessions, windows=int(len(truth)), human_windows=int(truth.sum()),
                  empty_windows=int((~truth).sum()),
                  accuracy=float((detected == truth).mean()), recall=float(detected[truth].mean()),
                  empty_false_alarm=float(detected[~truth].mean()),
                  xy_median_m=float(np.median(error)), xy_p90_m=float(np.quantile(error, 0.9)),
                  xy_within_1m=float((error <= 1).mean()), guess_room_centre_median_m=float(centre))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"Unseen room, sessions {args.sessions}: accuracy {result['accuracy']:.1%} | recall {result['recall']:.1%} | "
          f"empty false alarms {result['empty_false_alarm']:.1%} | XY median {result['xy_median_m']:.2f} m "
          f"(guessing the centre: {centre:.2f} m)")
    print(f"Saved {args.out}")


def replay(args, model, csi, human, xy, session, geometry):
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation

    view = ReplayView(binary=True, room=geometry[2], tx=geometry[0], rx=geometry[1],
                      title="Unseen room · sionna_walk", score_labels=model.labels,
                      score_colors=model.colors, threshold=model.threshold,
                      warmup="Collecting 4 s of CSI")
    view.prob.set_ylabel("Human-presence probability")
    animation = FuncAnimation(view.fig, view.update, frames=(f for f, _ in frames(model, csi, human, xy, session)),
                              init_func=lambda: (), interval=1000 * HOP / (SAMPLE_RATE * args.speed),
                              cache_frame_data=False, repeat=False)
    plt.show()
    return animation


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, default=Path("datasets/sionna_results/sionna_walk.npz"))
    parser.add_argument("--presence", type=Path, default=Path("slam_out/3do_presence.pt"))
    parser.add_argument("--localizer", type=Path, default=Path("slam_out/walk_room_localizer.npz"))
    parser.add_argument("--sessions", type=int, nargs="+", default=[4, 5, 6, 7, 8],
                        help="walking sessions to replay; keep them out of the localizer's training sessions")
    parser.add_argument("--out", type=Path, default=Path("slam_out/unseen_room_metrics.json"))
    parser.add_argument("--gui", action="store_true")
    parser.add_argument("--speed", type=float, default=4)
    args = parser.parse_args()
    for path in (args.data, args.presence, args.localizer):
        if not path.is_file():
            parser.error(f"Missing {path}. See the commands at the top of this file.")
    trained = {int(name.rsplit(" ", 1)[1]) for name in np.load(args.localizer)["train_files"] if "session" in name}
    if trained & set(args.sessions):
        parser.error(f"Sessions {sorted(trained & set(args.sessions))} were used to train the localizer")
    empty, csi, human, xy, session, geometry = load_stream(args.data, args.sessions)
    model = UnseenRoomPipeline(args.presence, args.localizer, empty, geometry)
    if args.gui:
        replay(args, model, csi, human, xy, session, geometry)
    else:
        benchmark(args, model, csi, human, xy, session)


if __name__ == "__main__":
    main()
