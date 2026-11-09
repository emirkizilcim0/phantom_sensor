"""
human_trajectory.py: realistic walking trajectories and recording sessions (numpy only, no Sionna needed).

A person does not teleport between grid points with a random velocity. Here the person:
  * walks between random waypoints at 0.7-1.3 m/s, accelerating and decelerating smoothly (first-order lag),
  * turns smoothly (the heading follows the velocity, which relaxes towards the waypoint direction),
  * slows down when approaching a waypoint and often STANDS for a few seconds (then only fidgets / breathes),
  * keeps away from the TX and RX,
  * enters and leaves the sensing area: a session is  empty lead-in  ->  walking  ->  empty tail.
"""
import numpy as np


def walk(rng, region, duration_s, fs=100.0, avoid=(), avoid_r=0.7, speed=(0.7, 1.3), pause=(1.0, 5.0),
         p_pause=0.5, tau=0.6, min_leg=1.5):
    """Random-waypoint walk. region = (xmin, xmax, ymin, ymax) in metres. Returns pos (n, 2), vel (n, 2)."""
    n, dt = int(round(duration_s * fs)), 1.0 / fs
    xmin, xmax, ymin, ymax = region
    avoid = [np.asarray(a, float) for a in avoid]

    def free(p):
        return all(np.linalg.norm(p - a) > avoid_r for a in avoid)

    def pick(p):
        w = p
        for _ in range(100):
            w = np.array([rng.uniform(xmin, xmax), rng.uniform(ymin, ymax)])
            if np.linalg.norm(w - p) >= min_leg and free(w):
                return w
        return w

    p = pick(np.array([-1e3, -1e3]))
    v = np.zeros(2)
    wp, target, pause_left = pick(p), rng.uniform(*speed), 0.0
    pos, vel = np.empty((n, 2)), np.empty((n, 2))
    for i in range(n):
        desired = np.zeros(2)
        if pause_left > 0:
            pause_left -= dt
            if pause_left <= 0:
                wp, target = pick(p), rng.uniform(*speed)
        else:
            d = wp - p
            dist = float(np.linalg.norm(d))
            if dist < 0.2:                                   # arrived
                if rng.random() < p_pause:
                    pause_left = rng.uniform(*pause)
                else:
                    wp, target = pick(p), rng.uniform(*speed)
            else:
                desired = d / dist * target * min(1.0, dist / 0.9)       # slow down on approach
        v = v + (desired - v) * (dt / tau)                   # smooth acceleration, smooth turns
        for a in avoid:                                      # gentle repulsion from TX / RX
            da = p - a
            r = float(np.linalg.norm(da))
            if r < avoid_r:
                v = v + da / (r + 1e-9) * (avoid_r - r) * 3.0 * dt
        p = p + v * dt
        p = np.array([np.clip(p[0], xmin, xmax), np.clip(p[1], ymin, ymax)])
        pos[i], vel[i] = p, v
    return pos, vel


def make_session(rng, kind, region, avoid, fs=100.0, lead_s=8.0, walk_s=40.0, tail_s=6.0, calib_s=40.0, **walk_kw):
    """kind 'calib': empty room only.  kind 'walk': empty lead-in, person walks, empty tail.
    Returns per-sample arrays: present (n,), pos (n, 2) (0 when absent), vel (n, 2)."""
    if kind == "calib":
        n = int(round(calib_s * fs))
        return dict(present=np.zeros(n, np.int8), pos=np.zeros((n, 2), np.float32), vel=np.zeros((n, 2), np.float32))
    pos_w, vel_w = walk(rng, region, walk_s, fs, avoid, **walk_kw)
    n0, n2 = int(round(lead_s * fs)), int(round(tail_s * fs))
    z = lambda m: np.zeros((m, 2), np.float32)
    return dict(present=np.r_[np.zeros(n0), np.ones(len(pos_w)), np.zeros(n2)].astype(np.int8),
                pos=np.vstack([z(n0), pos_w, z(n2)]).astype(np.float32),
                vel=np.vstack([z(n0), vel_w, z(n2)]).astype(np.float32))