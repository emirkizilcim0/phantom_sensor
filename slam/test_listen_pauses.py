"""Does the listening pause make "nobody" come quickly after people leave? (12 Dec 2026)

In the interactive simulator (Area_1, one person): the system first reports someone, then everyone leaves (P key)
while the robot drives a long corridor route on autopilot. Measured: seconds of simulated time until the answer
is "nobody", with the listening pauses (stop ~6 s every 2.5 m) and without (drive straight through).

    python slam/test_listen_pauses.py --trials 3
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import robot_rx_interactive as ri  # noqa: E402
from robot_rx_interactive import SCAN_DT, Simulator  # noqa: E402

ROUTE = [(-14.45, 13.2), (-14.45, 5.2), (-14.45, 13.2), (-14.45, 5.2)]


def advance(S, dt=SCAN_DT):
    driving = bool(S.route) and not S._need_listen() if hasattr(S, "out") else False
    if S.csi["state"] == "streaming" and not driving:
        before = S.t
        while S.t - before < dt * 0.5:
            S._poll_worker()
            S.step(dt)
            time.sleep(0.005)
    else:
        S.step(dt)


def trial(seed, pauses):
    ri.LISTEN_EVERY_M = 2.5 if pauses else 1e9
    ri.UNCONFIRMED_S = 8.0 if pauses else 1e9
    args = SimpleNamespace(area="Area_1", window=[-21.6, 3.0, -8.0, 17.0], tx=[-14.6, 10.2], checkpoints=Path("slam_out"),
                           rays=200000, depth=5, seed=seed, people=1, on_field=1, come_and_go=False, system="multi",
                           csi=None)
    S = Simulator(args, status=lambda m: None)
    try:
        while S.csi["state"] == "starting":
            S._poll_worker()
            time.sleep(0.2)
        t_end = S.t + 25                                   # stand and sense: the system finds the person
        while S.t < t_end:
            advance(S)
        if S.out["status"] == "none":
            return None                                    # it never reported the person: no "leaving" to time
        S.route = [np.asarray(p, float) for p in ROUTE]
        t_go = S.t + 3
        while S.t < t_go:
            advance(S)
        S.set_present(False)                               # everyone leaves
        t0 = S.t
        while S.t - t0 < 60:
            advance(S)
            if S.out["status"] == "none":
                return S.t - t0
        return 60.0
    finally:
        S.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", type=int, default=3)
    args = ap.parse_args()
    res = {True: [], False: []}
    for k in range(args.trials):
        for pauses in (True, False):
            d = trial(100 + k, pauses)
            res[pauses].append(d)
            print(f"seed {100 + k} {'with' if pauses else 'without'} listening pauses: "
                  f"{'never reported the person' if d is None else f'nobody after {d:.1f} s'}", flush=True)
    for pauses in (True, False):
        v = [x for x in res[pauses] if x is not None]
        if v:
            print(f"{'with' if pauses else 'without'} pauses: median {np.median(v):.1f} s, max {max(v):.1f} s over {len(v)} trials")


if __name__ == "__main__":
    main()
