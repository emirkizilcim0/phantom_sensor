import numpy as np

def make_human_session(rng, region, fs=100.0, duration_s=20.0):
    n = int(duration_s * fs)
    dt = 1.0 / fs
    p = np.array([3.0, 3.0])
    v = np.zeros(2)
    pos = np.zeros((n, 2))
    vel = np.zeros((n, 2))
    target = np.array([6.0, 5.0])
    
    for i in range(n):
        if i % 150 == 0:
            target = np.array([rng.uniform(2.0, 6.0), rng.uniform(1.0, 5.0)])
        d = target - p
        dist = np.linalg.norm(d)
        if dist > 0.1:
            v = v + (d / dist * 1.0 - v) * (dt / 0.5)
        p = p + v * dt
        pos[i], vel[i] = p, v
    return pos, vel

def make_robot_session(rng, region, fs=100.0, duration_s=20.0):
    n = int(duration_s * fs)
    dt = 1.0 / fs
    pos = np.zeros((n, 2))
    vel = np.zeros((n, 2))
    p = np.array([2.5, 1.5])
    target = np.array([6.0, 1.5])
    speed = 1.5
    
    for i in range(n):
        d = target - p
        dist = np.linalg.norm(d)
        if dist < 0.2:
            target = np.array([rng.uniform(2.0, 6.0), rng.uniform(1.0, 5.0)])
            d = target - p
            dist = np.linalg.norm(d)
        v = (d / dist) * speed
        p = p + v * dt
        pos[i], vel[i] = p, v
    return pos, vel

def make_mixed_session(rng, region, fs=100.0, duration_s=20.0):
    h_pos, h_vel = make_human_session(rng, region, fs, duration_s)
    r_pos, r_vel = make_robot_session(rng, region, fs, duration_s)
    return h_pos, h_vel, r_pos, r_vel