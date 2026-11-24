"""Render an independent, same-stop empty/occupied radio challenge in S3DIS Area_5.

    python -m simulation.robot_testing.robot_link_crossing

Uses the interactive viewer's Sionna worker and single robot receiver. Selects the
two test links from map clearance alone, without running a detector.
"""
import argparse
import multiprocessing as mp
from pathlib import Path

import numpy as np
from scipy.ndimage import distance_transform_edt

from simulation import s3dis_robot_mission as sim
from slam.robot_rx_interactive import csi_worker


def links(win):
    clearance = distance_transform_edt(win.floor & ~win.occ) * win.res
    for axis in (0, 1):
        length = round(5 / win.res)
        lines = np.lib.stride_tricks.sliding_window_view(clearance, length, axis=axis)
        margin = lines.min(axis=-1)
        row, col = np.unravel_index(margin.argmax(), margin.shape)
        if margin[row, col] < .25:
            raise ValueError("Test link has insufficient walking clearance")
        tx = win.origin + np.array([col + .5, row + .5]) * win.res
        rx = tx.copy()
        rx[1 - axis] += (length - 1) * win.res
        yield tx, rx


def capture(area, bounds, tx, rx, route, rays, depth):
    parent, child = mp.Pipe()
    process = mp.Process(target=csi_worker, args=(child, area, bounds, np.r_[tx, sim.TX_HEIGHT],
                                                  rays, depth, route))
    process.start()
    child.close()

    def receive():
        if not parent.poll(180):
            raise TimeoutError("CSI worker timed out")
        msg = parent.recv()
        if msg[0] == "error":
            raise RuntimeError(msg[-1])
        return msg

    try:
        if receive()[0] != "ready":
            raise RuntimeError("CSI worker did not initialize")
        refs, recordings = [], []
        for stop, present in enumerate((False, True)):
            parent.send(("start", rx, 0, present, stop))
            segments = []
            while len(segments) * 50 < len(route):
                message = receive()
                if message[1] != stop:
                    continue
                if message[0] == "empty":
                    refs.append(message[2])
                elif message[0] == "seg":
                    segments.append(message[2])
            parent.send(("stop",))
            recordings.append(np.concatenate(segments)[:len(route)])
        return refs, recordings
    finally:
        if process.is_alive():
            parent.send(None)
            while process.is_alive() and parent.poll(1):
                try:
                    parent.recv()
                except EOFError:
                    break
        process.join(5)
        if process.is_alive():
            process.terminate()
            process.join()
        parent.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("datasets/robot_rx/area5_link_crossing.npz"))
    parser.add_argument("--rays", type=int, default=200000)
    args = parser.parse_args()
    area, bounds = "Area_5", (-19, -12, -3, 2)
    win = sim.load_window(area, bounds)
    refs, samples, routes, anchors = [], [], [], []
    t = np.arange(1200) / sim.FS
    for tx, rx in links(win):
        # Smooth out-and-back walk entirely between the antennas, at most 0.85 m/s.
        route = tx + (.5 + .32 * np.sin(2 * np.pi * t / 12))[:, None] * (rx - tx)
        empty, csi = capture(area, bounds, tx, rx, route, args.rays, 5)
        refs.append(empty)
        samples.append(csi)
        routes.append(route)
        anchors.append([tx, rx])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out, refs=refs, csi=samples, human_xy=routes, anchors=anchors,
                        states=["empty", "walking_between_radios"], area=area, bounds=bounds,
                        fs=sim.FS, rays=args.rays, depth=5)
    print(f"Saved {args.out}", flush=True)


if __name__ == "__main__":
    main()
