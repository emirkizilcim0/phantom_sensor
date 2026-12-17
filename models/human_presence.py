"""
human_presence.py: glue between the CSI human detector and a live robot / SLAM loop.

    CSI packets --> PresenceTracker --> state (P(person), present?) + events + trace  --> GUI / logs / PresenceMap
    ^ CsiReplaySource : REAL ESP32 packets from the 3DO recordings played back like a live stream (no hardware needed)
    ^ SerialCsiSource : a live ESP32 on a serial port (when your boards arrive)
    detectors: StreamingDetector (your trained model, human_detector.py) or VarianceDetector (training-free baseline)

Everything here except StreamingDetector is numpy-only, so it can be tested without PyTorch.
"""

from __future__ import annotations

import re
import threading
import time
from collections import deque
from dataclasses import dataclass
from typing import Callable, Deque, List, Optional, Sequence, Tuple

import numpy as np

from csi_datasets import N_SC, find_sequences, load_sequence, parse_csi_row

PacketCallback = Callable[[np.ndarray, int, float], None]       # (amplitude[52], truth_class or -1, wall time)


# ====================================================================== detectors
class VarianceDetector:
    """
    Training-free baseline: how much does the CSI amplitude fluctuate compared with the quietest level seen so far?
    Same interface as StreamingDetector (push_amplitude -> P(person) or None, .threshold). Use it to (a) dry-run the
    whole pipeline without PyTorch and (b) check that the neural model beats a trivial detector.
    It needs to see an EMPTY room first (calibrate() or the running minimum), and it cannot see a still person.
    """

    def __init__(self, window: int = 200, hop: int = 25, smooth: int = 3, sharpness: float = 4.0,
                 ratio_on: float = 1.6, floor_decay: float = 1.0005):
        self.window, self.hop, self.sharpness, self.ratio_on, self.floor_decay = window, hop, sharpness, ratio_on, floor_decay
        self.buf: Deque[np.ndarray] = deque(maxlen=window)
        self.history: Deque[float] = deque(maxlen=max(smooth, 1))
        self._since = 0
        self.floor: Optional[float] = None
        self.threshold = 0.5

    def reset(self) -> None:
        self.buf.clear()
        self.history.clear()
        self._since = 0                                     # the calibrated floor is kept

    @staticmethod
    def _activity(w: np.ndarray) -> float:
        rel = w / (w.mean(axis=0, keepdims=True) + 1e-6) - 1.0
        return float(rel.std(axis=0).mean())                # mean over subcarriers of the temporal std

    def calibrate(self, amp: np.ndarray, hop: Optional[int] = None) -> None:
        """Set the 'empty room' fluctuation level from a recording of an empty room [N, 52]."""
        hop = hop or self.hop
        acts = [self._activity(amp[i:i + self.window]) for i in range(0, len(amp) - self.window + 1, hop)]
        if acts:
            self.floor = float(np.median(acts))

    def push_amplitude(self, amp52: np.ndarray) -> Optional[float]:
        self.buf.append(np.asarray(amp52, dtype=np.float32))
        self._since += 1
        if len(self.buf) < self.window or self._since < self.hop:
            return None
        self._since = 0
        s = self._activity(np.stack(self.buf))
        self.floor = s if self.floor is None else min(self.floor * self.floor_decay, s)
        ratio = s / max(self.floor, 1e-9)
        self.history.append(float(1.0 / (1.0 + np.exp(-self.sharpness * (ratio - self.ratio_on)))))
        return float(np.mean(self.history))


def reset_detector(det) -> None:
    """Forget buffered packets (after the robot moved, or between recordings)."""
    if hasattr(det, "reset"):
        det.reset()
        return
    for name in ("buf", "history"):
        if hasattr(det, name):
            getattr(det, name).clear()
    if hasattr(det, "_since"):
        det._since = 0


def make_detector(spec: str, hop: int = 25, smooth: int = 3, threshold: Optional[float] = None,
                  device: Optional[str] = None, verbose: bool = True):
    """spec = path to a trained human_detector.pt, or 'variance'."""
    if spec == "variance":
        det = VarianceDetector(hop=hop, smooth=smooth)
    else:
        from human_detector import StreamingDetector            # needs PyTorch
        det = StreamingDetector(spec, device=device, hop=hop, smooth=smooth)
    if threshold is not None:
        det.threshold = float(threshold)
    elif det.threshold > 0.99:
        if verbose:
            print(f"[presence] warning: checkpoint threshold {det.threshold:.4f} is saturated (the model is "
                  f"over-confident); using 0.90 instead. Override with --presence-threshold.")
        det.threshold = 0.90
    return det


# ====================================================================== tracker
@dataclass
class PresenceState:
    t: float = 0.0
    prob: float = float("nan")          # P(person) after smoothing; nan until the first window is complete
    present: bool = False               # debounced decision
    truth: Optional[int] = None         # class of the latest packet when the source knows it (replay), else None
    windows: int = 0                    # number of decisions made so far
    paused: bool = False                # True while detection is suspended (robot moving)


@dataclass
class PresenceEvent:
    kind: str                           # 'ON' or 'OFF'
    t: float
    prob: float
    truth: Optional[int]


class PresenceTracker:
    """
    Feeds packets to a detector and turns its P(person) stream into a stable decision:
    ON after `confirm_on` consecutive windows above the threshold, OFF after `confirm_off` below (hysteresis).
    Thread-safe: push() runs in the CSI thread, snapshot()/trace_arrays()/pop_events() in the GUI thread.
    """

    def __init__(self, detector, confirm_on: int = 2, confirm_off: int = 3, history_s: float = 120.0):
        self.det, self.confirm_on, self.confirm_off, self.history_s = detector, confirm_on, confirm_off, history_s
        self._lock = threading.Lock()
        self._state = PresenceState()
        self._events: List[PresenceEvent] = []
        self._trace: Deque[Tuple[float, float, bool, int]] = deque()      # (t, prob, present, truth or -1)
        self._on_run = self._off_run = 0

    # ---- producer side (CSI thread)
    def push(self, amp52: np.ndarray, truth: Optional[int] = None, t: Optional[float] = None) -> Optional[float]:
        t = time.time() if t is None else t
        if self._state.paused:
            return None
        p = self.det.push_amplitude(amp52)
        with self._lock:
            self._state.truth = None if truth is None or truth < 0 else int(truth)
            if p is None:
                return None
            above = p >= self.det.threshold
            self._on_run = self._on_run + 1 if above else 0
            self._off_run = 0 if above else self._off_run + 1
            st = self._state
            if not st.present and self._on_run >= self.confirm_on:
                st.present = True
                self._events.append(PresenceEvent("ON", t, float(p), st.truth))
            elif st.present and self._off_run >= self.confirm_off:
                st.present = False
                self._events.append(PresenceEvent("OFF", t, float(p), st.truth))
            st.t, st.prob, st.windows = t, float(p), st.windows + 1
            self._trace.append((t, float(p), st.present, -1 if st.truth is None else st.truth))
            while self._trace and t - self._trace[0][0] > self.history_s:
                self._trace.popleft()
        return p

    def set_paused(self, paused: bool) -> None:
        """Suspend detection (e.g. while the robot drives: its own motion disturbs the channel)."""
        with self._lock:
            if paused and not self._state.paused:
                reset_detector(self.det)
                self._on_run = self._off_run = 0
            self._state.paused = bool(paused)

    def force_state(self, present: bool, prob: float = 1.0) -> None:
        """Overrides the current presence state (used for redundancy with the localizer)."""
        with self._lock:
            if self._state.present != present:
                self._state.present = present
                self._state.prob = float(prob)
                kind = "ON" if present else "OFF"
                self._events.append(PresenceEvent(kind, time.time(), float(prob), self._state.truth))

    # ---- consumer side (GUI thread)
    def snapshot(self) -> PresenceState:
        with self._lock:
            s = self._state
            return PresenceState(s.t, s.prob, s.present, s.truth, s.windows, s.paused)

    def pop_events(self) -> List[PresenceEvent]:
        with self._lock:
            ev, self._events = self._events, []
            return ev

    def trace_arrays(self):
        """(t, prob, present, truth) numpy arrays of the recent history."""
        with self._lock:
            if not self._trace:
                z = np.zeros(0)
                return z, z, z.astype(bool), z.astype(int)
            a = np.array(self._trace, dtype=np.float64)
        return a[:, 0], a[:, 1], a[:, 2] > 0.5, a[:, 3].astype(int)


# ====================================================================== CSI sources
def default_script(root: str) -> List[str]:
    """A demo timeline on day 2 (a day the model never trained on): empty, walking, empty, sitting, empty, lying."""
    names = {s.name for s in find_sequences(root)}
    want = ["d2/b1", "d2/w1", "d2/b2", "d2/s1", "d2/b3", "d2/l1"]
    script = [n for n in want if n in names]
    if len(script) >= 2:
        return script
    return sorted(names)[:6]


class CsiReplaySource:
    """
    Plays REAL recorded ESP32 packets (3DO dataset) like a live stream, one recording after another.
    Each packet carries its true class (0 empty, 1 walking, 2 sitting, 3 lying) so the GUI can show truth vs prediction.
    speed > 1 plays faster than real time; the callback runs in this source's thread, so a slow detector just slows the stream.
    """

    def __init__(self, root: str, script: Sequence[str], rate_hz: float = 100.0, speed: float = 1.0,
                 seconds: Optional[float] = None, loop: bool = True):
        index = {s.name: s for s in find_sequences(root)}
        self.segments = []
        for name in script:
            if name not in index:
                raise KeyError(f"recording '{name}' not found in {root} (examples: {sorted(index)[:6]})")
            s = index[name]
            if s.amp is None:
                load_sequence(s)
            n = len(s.amp) if seconds is None else min(int(seconds * rate_hz), len(s.amp))
            self.segments.append((name, s.amp[:n], s.cls[:n]))
        self.rate, self.speed, self.loop = rate_hz, max(speed, 1e-3), loop
        self.current = ""                    # name of the recording being played
        self.exhausted = False
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None

    def start(self, on_packet: PacketCallback) -> None:
        self._thread = threading.Thread(target=self._run, args=(on_packet,), daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=5.0)

    def _run(self, on_packet: PacketCallback) -> None:
        t0, sent = time.perf_counter(), 0
        while not self._stop.is_set():
            for name, amp, cls in self.segments:
                self.current = name
                i = 0
                while i < len(amp) and not self._stop.is_set():
                    due = int((time.perf_counter() - t0) * self.rate * self.speed) - sent
                    if due <= 0:
                        time.sleep(0.002)
                        continue
                    for _ in range(min(due, len(amp) - i)):
                        on_packet(amp[i], int(cls[i]), time.time())
                        i += 1
                        sent += 1
            if not self.loop:
                break
        self.exhausted = True


class SerialCsiSource:
    """
    Live ESP32 over a serial port. Every text line that contains a bracketed list of integers, e.g.
    '...,"[12,-3,5,...]"', is one packet. ASSUMPTION: same buffer layout and subcarrier order as the 3DO recordings
    (L-LTF first); verify this with your own firmware before trusting the output. Needs `pip install pyserial`.
    """

    def __init__(self, port: str, baud: int = 921600, layout=None):
        self.port, self.baud, self.layout = port, baud, layout    # layout: see csi_datasets.csi_layout
        self.current = f"serial {port}"
        self.exhausted = False
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None

    def start(self, on_packet: PacketCallback) -> None:
        self._thread = threading.Thread(target=self._run, args=(on_packet,), daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=5.0)

    def _run(self, on_packet: PacketCallback) -> None:
        import serial                                          # lazy: only needed for live hardware
        pattern = re.compile(r"\[([-\d,\s]+)\]")
        with serial.Serial(self.port, self.baud, timeout=1) as ser:
            while not self._stop.is_set():
                m = pattern.search(ser.readline().decode(errors="ignore"))
                if not m:
                    continue
                vals = np.array([v for v in m.group(1).replace(" ", "").split(",") if v], dtype=np.float32)
                if len(vals) >= 118:                             # the 52 L-LTF subcarriers need indices up to 2*58
                    on_packet(np.abs(parse_csi_row(vals, self.layout)), -1, time.time())
        self.exhausted = True


# ====================================================================== experimental: presence evidence on the map
class PresenceMap:
    """
    EXPERIMENTAL. Where was the robot when the detector said 'person'? Every decision adds evidence (Gaussian, radius
    `radius_m`) around the robot's position; likelihood = evidence / visits. This is a coarse 'person is probably near
    here' prior built from many robot positions, NOT a position fix: one CSI link has no direction or range.
    Coordinates are SLAM map coordinates in metres (x = column, y = row).
    """

    def __init__(self, map_m: float, cell_m: float = 0.5, radius_m: float = 4.0):
        self.cell_m, self.n = cell_m, int(round(map_m / cell_m))
        self.hits = np.zeros((self.n, self.n), np.float32)
        self.visits = np.zeros((self.n, self.n), np.float32)
        r = int(np.ceil(radius_m / cell_m))
        yy, xx = np.mgrid[-r:r + 1, -r:r + 1]
        d2 = (xx ** 2 + yy ** 2) * cell_m ** 2
        self.kernel = (np.exp(-0.5 * d2 / (radius_m / 2.0) ** 2) * (d2 <= radius_m ** 2)).astype(np.float32)
        self.r = r

    def update(self, x_m: float, y_m: float, prob: float) -> None:
        cx, cy = int(x_m / self.cell_m), int(y_m / self.cell_m)
        y0, y1, x0, x1 = cy - self.r, cy + self.r + 1, cx - self.r, cx + self.r + 1
        ky0, kx0 = max(0, -y0), max(0, -x0)
        y0, x0 = max(y0, 0), max(x0, 0)
        y1, x1 = min(y1, self.n), min(x1, self.n)
        if y1 <= y0 or x1 <= x0:
            return
        k = self.kernel[ky0:ky0 + (y1 - y0), kx0:kx0 + (x1 - x0)]
        self.visits[y0:y1, x0:x1] += k
        self.hits[y0:y1, x0:x1] += k * float(prob)

    def likelihood(self) -> np.ndarray:
        lik = np.full(self.hits.shape, np.nan, np.float32)
        seen = self.visits > 1e-3
        lik[seen] = self.hits[seen] / self.visits[seen]
        return lik