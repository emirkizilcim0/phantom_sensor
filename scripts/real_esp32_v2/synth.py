"""Synthetic (hardware-free) attempt generator for the pilot v2 rehearsal. ENGINEERING CHECK ONLY: its numbers say nothing
about real CSI. Writes attempts through the SAME AttemptWriter as the hardware recorder, in the same raw formats:
esp-csi CSV lines (raw Espressif-layout bytes, ESP32 local timestamps, channel), 5.5 Hz LiDAR scans of a room whose
lower wall hides the person, odometry, operator events.

cue='planted'  the hidden person modulates the CSI with a depth that depends smoothly on the person-to-stop distance
               (a learnable, position-generalizing cue - the positive control)
cue='none'     the same modulation with a random depth unrelated to position (noise-only control)
fault          None | 'csi_gap' (0.3 s hole in window 2) | 'abort' ('x' event) | 'lidar_gap' (1.2 s without scans)
"""
from __future__ import annotations

import numpy as np

from .common import fixture_row, start_from_route, planned_stops, SUBCARRIERS

WALLS_ROUTE = [((-4.0, -1.5), (5.0, -1.5)), ((5.0, -1.5), (5.0, 3.5)), ((5.0, 3.5), (-4.0, 3.5)), ((-4.0, 3.5), (-4.0, -1.5))]
BOXES_ROUTE = [((2.3, 2.3), (2.8, 2.8)), ((-3.3, 2.4), (-2.7, 2.8)), ((0.5, 2.9), (1.5, 3.2)), ((-1.6, -1.4), (-1.0, -1.1))]


def segments(leg):
    segs = [(start_from_route(a, leg), start_from_route(b, leg)) for a, b in WALLS_ROUTE]
    for (x0, y0), (x1, y1) in BOXES_ROUTE:
        c = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
        segs += [(start_from_route(c[i], leg), start_from_route(c[(i + 1) % 4], leg)) for i in range(4)]
    return segs


def cast(pose, segs, circles=()):
    """360 clockwise beams (deg) -> ranges (mm) from pose (x, y, heading) in the start frame."""
    x, y, th = pose
    ang = np.arange(360.0)
    d = th + np.radians(360.0 - ang)
    dx, dy = np.cos(d), np.sin(d)
    best = np.full(360, 12.0)
    for (ax, ay), (bx, by) in segs:
        ex, ey = bx - ax, by - ay
        den = dx * ey - dy * ex
        with np.errstate(divide="ignore", invalid="ignore"):
            t = ((ax - x) * ey - (ay - y) * ex) / den
            u = ((ax - x) * dy - (ay - y) * dx) / den
        hit = (np.abs(den) > 1e-9) & (t > 0.05) & (u >= 0) & (u <= 1)
        best = np.where(hit & (t < best), t, best)
    for (cx, cy), r in circles:
        fx, fy = x - cx, y - cy
        b = fx * dx + fy * dy
        c = fx * fx + fy * fy - r * r
        disc = b * b - c
        t = -b - np.sqrt(np.maximum(disc, 0))
        best = np.where((disc > 0) & (t > 0.05) & (t < best), t, best)
    return ang, np.where(best < 11.9, best * 1000.0, 0.0)


def timeline(route, leg):
    """Events (relative s) and a pose(t) function in the START frame."""
    ev = [(0.5, "b"), (1.0, "s"), (11.0, "e"), (11.3, "d")]
    t, segs = 11.3, []
    segs.append((t, t + 3.0, (0, 0, 0), (leg, 0, 0))); t += 4.0          # drive + 1 s settle
    ev += [(t, "s"), (t + 10.0, "e")]; t += 10.3
    if route == "straight":
        ev.append((t, "d")); segs.append((t, t + 3.0, (leg, 0, 0), (2 * leg, 0, 0))); t += 4.0; end = (2 * leg, 0, 0)
    else:
        ev.append((t, "t")); segs.append((t, t + 2.0, (leg, 0, 0), (leg, 0, np.pi / 2))); t += 2.2
        ev.append((t, "d")); segs.append((t, t + 3.0, (leg, 0, np.pi / 2), (leg, leg, np.pi / 2))); t += 4.0; end = (leg, leg, np.pi / 2)
    ev += [(t, "s"), (t + 10.0, "e"), (t + 10.5, "q")]

    def pose(tt):
        p = np.array([0.0, 0.0, 0.0])
        for a, b, p0, p1 in segs:
            if tt >= b:
                p = np.array(p1, float)
            elif tt > a:
                f = (tt - a) / (b - a)
                p = np.array(p0, float) + f * (np.array(p1, float) - np.array(p0, float))
                break
            else:
                break
        return p
    return ev, pose, t + 10.5


def synth_attempt(w, room, trial, cue, rng, fault=None, t0=1.0e9):
    leg = float(room["leg_m"])
    ev, pose, dur = timeline(trial["route"], leg)
    segs = segments(leg)
    k = np.arange(52)
    # static channel: a few virtual scatterers -> depends smoothly on the robot position (start frame)
    scat = rng.uniform([-3, -1], [5, 4], (6, 2)) + np.array([leg, 0]); amp_s = rng.uniform(0.3, 1.0, 6)
    tx = start_from_route(room["tx_route"]["TX1"], leg)
    person = start_from_route(room["positions_route"][trial["position"]], leg) if trial["kind"] == "occupied" else None
    fb, ph = rng.uniform(0.2, 0.33), rng.uniform(0, 2 * np.pi)
    noise_depth = rng.uniform(0.004, 0.03)
    pass_y = 2.8 if trial["disturbance"] == "passerby" or trial["kind"] == "visible_passerby" else None
    times = np.arange(0, dur, 0.01)
    if fault == "csi_gap":
        w2 = [e[0] for e in ev if e[1] == "s"][1]
        times = times[~((times > w2 + 4.0) & (times < w2 + 4.3))]
    seq = 0
    for tt in times:
        p = pose(tt)
        rx = p[:2]
        h = np.zeros(52, complex)
        for (sx, sy), a in zip(scat, amp_s):
            dist = np.linalg.norm(tx - [sx, sy]) + np.linalg.norm([sx, sy] - rx)
            h += a * np.exp(-2j * np.pi * dist * (1 + k / 400.0) / 0.122)
        h += 2.0 * np.exp(-2j * np.pi * np.linalg.norm(tx - rx) * (1 + k / 400.0) / 0.122)
        if person is not None:
            dpr = np.linalg.norm(person - rx)
            depth = (0.06 / (1.0 + dpr ** 2)) if cue == "planted" else noise_depth
            mot = np.sin(2 * np.pi * fb * tt + ph) + (0.4 * np.sin(2 * np.pi * 0.9 * tt) if trial["activity"] == "L" else 0)
            h *= 1 + depth * mot * np.cos(2 * np.pi * (np.linalg.norm(tx - person) + dpr) * (1 + k / 400.0) / 3.0)
        if trial["disturbance"] == "fan":
            h *= 1 + 0.01 * np.sin(2 * np.pi * 23.0 * tt) * (k % 3 == 0)
        h += (rng.normal(size=52) + 1j * rng.normal(size=52)) * 0.02 * np.abs(h).mean()
        h *= 13.3 / (np.median(np.abs(h)) + 1e-9) * np.exp(rng.normal(0, 0.03))
        row = fixture_row(np.round(h.real), np.round(h.imag))
        line = (f'CSI_DATA,{seq},aa:bb:cc:dd:ee:ff,-55,11,1,0,0,1,1,0,0,0,0,-95,0,{room["channel"]},1,{int(tt * 1e6)},0,128,0,128,0,'
                f'"[{",".join(map(str, row.tolist()))}]"')
        w.add_csi_line(t0 + tt, line)
        seq += 1
    for tt in np.arange(0.2, dur, 1 / 5.5):
        if fault == "lidar_gap" and 20.0 < tt < 21.2:
            continue
        circles = [((start_from_route((-3.0 + 7.0 * tt / dur, pass_y), leg)), 0.2)] if pass_y is not None else []
        a, d = cast(pose(tt), segs, circles)
        w.add_scan(t0 + tt + rng.normal(0, 0.003), a, d)
    # odometry: cumulative distance (mm) and heading (deg) along the commanded path
    last, dist = None, 0.0
    for tt in np.arange(0, dur, 0.02):
        p = pose(tt)
        if last is not None:
            dist += np.linalg.norm(p[:2] - last[:2]) * 1000.0
        w.add_odom(t0 + tt, dist, np.degrees(p[2]))
        last = p
    for tt, key in ev:
        w.add_event(t0 + tt, key)
    if fault == "abort":
        w.events.insert(len(w.events) - 1, dict(t=t0 + ev[-1][0] - 0.1, key="x"))
    return w.finish()
