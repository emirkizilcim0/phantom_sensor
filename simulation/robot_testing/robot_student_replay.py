"""Animated, causal replay of a saved robot student on recorded Sionna CSI."""
from collections import deque
from dataclasses import dataclass
from time import perf_counter

import numpy as np

CLASS_NAMES = ("Empty", "Human", "Robot", "Human + robot")
CLASS_COLORS = ("#526175", "#087f69", "#3259ba", "#94489d")
SAMPLE_RATE = 100
HOP = 25
HISTORY = 400


@dataclass(frozen=True)
class Frame:
    time: float
    probabilities: np.ndarray | None
    human_xy: np.ndarray | None
    truth: int
    truth_xy: np.ndarray
    robot_xy: np.ndarray | None = None
    binary_present: bool | None = None
    model_scores: np.ndarray | None = None

    @property
    def prediction(self):
        if self.binary_present is not None:
            return int(self.binary_present)
        return None if self.probabilities is None else int(self.probabilities.argmax())


def load_timeline(path):
    with np.load(path) as data:
        if len(np.unique(data["session_t"])) != 1:
            raise ValueError("Robot replay requires one continuous recording")
        if "fs" in data and float(data["fs"]) != SAMPLE_RATE:
            raise ValueError("The robot checkpoint expects a 100 Hz recording")
        csi = np.abs(data["csi_stream"][:, 0]).astype(np.float32, copy=False)
        human = np.asarray(data["present_t"], dtype=bool)
        robot = np.asarray(data["robot_present_t"], dtype=bool)
        xy = data["xy_t"]
    if csi.ndim != 2 or csi.shape[1] != 52 or len(csi) < HISTORY:
        raise ValueError("Expected at least 400 Rx0 packets with 52 CSI subcarriers")
    if human.shape != (len(csi),) or robot.shape != human.shape or xy.shape != (len(csi), 2):
        raise ValueError("Ground-truth arrays must align to the CSI packets")
    return csi, human.astype(int) + 2 * robot.astype(int), xy


def replay_frames(student, csi, truth, xy):
    """Infer on past packets only. The simulator labels travel only to the display and scorer."""
    for stop in range(HOP, len(csi) + 1, HOP):
        probabilities = position = None
        if stop >= HISTORY:
            p, estimated_xy = student.predict_robot_history(csi[stop - HISTORY:stop])
            probabilities = p[0]
            if probabilities.argmax() in (1, 3):
                position = estimated_xy[0]
        yield Frame(stop / SAMPLE_RATE, probabilities, position, int(truth[stop - 1]), xy[stop - 1])


class ReplayView:
    def __init__(self, *, show_truth=True, binary=False, room=(8, 6), tx=(0.5, 3.0),
                 rx=(7.0, 3.2), title="Neural robot replay", threshold=None,
                 warmup="Collecting 4 s of CSI", score_labels=None, score_colors=None):
        import matplotlib.pyplot as plt

        self.show_truth = show_truth
        self.names = ("No human", "Human") if binary else CLASS_NAMES
        self.colors = (CLASS_COLORS[0], CLASS_COLORS[1]) if binary else CLASS_COLORS
        self.title = title
        self.warmup = warmup
        self.fig, (self.map, self.prob) = plt.subplots(
            2, 1, figsize=(10, 8), gridspec_kw={"height_ratios": [3, 1.35]})
        self.fig.canvas.manager.set_window_title("Robot CSI replay · saved neural model")
        self.map.set(xlim=(0, room[0]), ylim=(0, room[1]), xlabel="Room x (m)", ylabel="Room y (m)")
        self.map.set_aspect("equal")
        self.map.grid(alpha=0.22)
        self.map.scatter(*tx, marker="^", color="#94489d", label="Tx")
        self.map.scatter(*rx, marker="v", color="#d18a11", label="Rx")
        self.reference, = self.map.plot([], [], "o", ms=10, color="#087f69", label="Recorded human XY")
        self.robot, = self.map.plot([], [], "s", ms=9, color="#3259ba",
                                    label="Recorded robot XY" if binary and show_truth else "_nolegend_")
        self.estimate, = self.map.plot([], [], "o", ms=12, markerfacecolor="none",
                                       markeredgewidth=2, color="#dd5131", label="Model human XY")
        if not show_truth:
            self.reference.set_label("_nolegend_")
        # Beside the map, so the legend never covers the Tx/Rx markers or a track.
        self.map.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), borderaxespad=0)
        self.summary = self.map.text(0.025, 0.97, "", transform=self.map.transAxes, va="top",
                                     bbox={"facecolor": "white", "edgecolor": "#dbe0e8", "alpha": 0.94})
        self.prob.set(xlabel="Recording time (s)", ylabel="Model probability", ylim=(-0.03, 1.03),
                      xlim=(0, 20))
        self.prob.grid(alpha=0.22)
        labels = self.names if score_labels is None else score_labels
        colors = self.colors if score_labels is None else (score_colors or ("#087f69", "#3259ba"))
        self.lines = [self.prob.plot([], [], lw=1.7, color=color, label=name)[0]
                      for name, color in zip(labels, colors)]
        if score_colors is not None:
            self.lines[-1].set_linewidth(2.6)      # the last trace is the pipeline's final output
            self.prob.set_ylim(-0.03, 1.3)         # headroom so the legend sits above the traces
            self.prob.set_yticks(np.linspace(0, 1, 6))
        if threshold is not None:
            self.prob.axhline(threshold, color="#526175", ls=":", lw=1, label="Human threshold")
        self.prob.legend(loc="upper center", ncol=4, fontsize=9)
        self.history = deque(maxlen=81)
        self.map.set_title("Starting CSI replay")
        self.fig.tight_layout()

    def update(self, frame):
        prediction = frame.prediction
        model_text = self.warmup if prediction is None else self.names[prediction]
        self.map.set_title(f"{self.title}   ·   {frame.time:06.2f} s")
        description = f"Model: {model_text}"
        if prediction is not None and frame.model_scores is None:
            description += f" ({frame.probabilities[prediction]:.1%})"
        if self.show_truth:
            description += f"\nRecording: {self.names[frame.truth]}"
        if frame.human_xy is not None:
            description += f"\nModel human XY: {frame.human_xy[0]:.2f}, {frame.human_xy[1]:.2f} m"
        self.summary.set_text(description)
        for artist, point in ((self.estimate, frame.human_xy), (self.reference,
                              frame.truth_xy if self.show_truth and frame.truth in (1, 3) else None),
                              (self.robot, frame.robot_xy if self.show_truth else None)):
            artist.set_data([], []) if point is None else artist.set_data([point[0]], [point[1]])

        if prediction is not None:
            scores = frame.probabilities if frame.model_scores is None else frame.model_scores
            self.history.append((frame.time, *scores))
            times, *scores = zip(*self.history)
            for line, values in zip(self.lines, scores):
                line.set_data(times, values)
            left, right = self.prob.get_xlim()
            if frame.time > right:
                self.prob.set_xlim(left + 5, right + 5)
        return (self.estimate, self.reference, self.robot, self.summary, *self.lines)


def run_replay(data, checkpoint, *, gui, speed, show_truth):
    from models.train_tta_student import Student

    student = Student(checkpoint)
    if student.kind != "robot":
        raise ValueError("The robot replay needs a robot student checkpoint")
    csi, truth, xy = load_timeline(data)
    frames = replay_frames(student, csi, truth, xy)
    print(f"Loaded {checkpoint} | {len(csi) / SAMPLE_RATE:g} s of CSI", flush=True)
    phases = np.r_[0, np.flatnonzero(np.diff(truth)) + 1]
    if show_truth:
        print("Recording: " + " -> ".join(f"{CLASS_NAMES[truth[i]]} ({i / SAMPLE_RATE:g}s)" for i in phases),
              flush=True)
    if gui:
        import matplotlib.pyplot as plt
        from matplotlib.animation import FuncAnimation

        view = ReplayView(show_truth=show_truth)
        animation = FuncAnimation(view.fig, view.update, frames=frames, init_func=lambda: (),
                                  interval=1000 * HOP / (SAMPLE_RATE * speed), repeat=False,
                                  cache_frame_data=False)
        plt.show()
        return animation

    confusion = np.zeros((4, 4), dtype=int)
    start = perf_counter()
    for frame in frames:
        if frame.prediction is not None:
            confusion[frame.truth, frame.prediction] += 1
    elapsed = perf_counter() - start
    print(f"Full timeline: {confusion.sum()} predictions in {elapsed:.2f} s, "
          f"{len(csi) // HOP - confusion.sum()} warm-up frames.")
    print("Full replay confusion (rows: recording, columns: model; Empty, Human, Robot, Human + robot)")
    print(confusion)
    print("The full replay includes training portions and transitions. Use --benchmark for held-out metrics.")
