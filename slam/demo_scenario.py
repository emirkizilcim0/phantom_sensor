"""Scripted presentation demo for slam/robot_rx_pygame.py --demo (11 Dec 2026).

Same building, physics, sensors and AI models as the normal simulator (Area_1, default window and Tx). Only the
story is fixed, so the demo plays the same way every time:

  1. the LiDAR sees a person walking down the corridor ("Human LoS");
  2. the person walks into a room, out of the LiDAR's view: the AI keeps them in memory ("Human NLoS");
  3. a second person sits in another room the whole time, never seen by the LiDAR: the Wi-Fi senses them;
  4. smoke: the scan cleaner removes the fake returns, the map and the robot's position stay right;
  5. both people come out (the LiDAR sees them again, also in smoke) and leave;
  6. empty building: the system reports nobody.

People are scripted as paths at 100 Hz, exactly the format of the random walks the simulator normally generates. A
seated person is not frozen: they sway by a few centimetres (breathing, shifting), as real people do; the real
ESP32 recordings of 3DO show the Wi-Fi network catches seated people 99% of the time.

The seat and the room were chosen by a line-of-sight search on the map: neither can be seen by the LiDAR from
anywhere in the corridor. The laptop (Tx) stands in the seated person's room, so when the robot stops in the corridor
next to that room's wall, the Wi-Fi link passes 0.1 m from the seat (through the wall).
"""
from __future__ import annotations

import numpy as np

FS = 100
DURATION = 1800.0                                   # seconds of path (the simulator loops after this)
AREA, WINDOW = "Area_1", (-21.6, 3.0, -8.0, 17.0)
TX = (-19.8, 8.4)                                   # the laptop with the transmitter, in the left room (through a wall)

SEAT_B = (-16.65, 8.72)                             # left room, hidden from the whole corridor
ROOM_A = (-12.55, 11.15)                            # upper-right room, hidden from the whole corridor

# Robot: (start time in simulated seconds, target in map coordinates or None = stand still, caption)
ROBOT = [
    (0.0, None, 0),
    (8.0, (-14.45, 11.6), 1),
    (30.0, None, 2),
    (45.0, (-14.45, 8.0), 3),                         # next to the left room's wall: the link passes the seat
    (95.0, (-14.45, 5.2), 4),
    (118.0, None, 5),
    (150.0, None, 6),
]
CONDITION = [(0.0, "clear"), (95.0, "smoke_medium"), (148.0, "clear")]
END = 178.0
CAPTIONS = {
    0: ("Starting", "The robot maps the corridor with its LiDAR; the Wi-Fi listens whenever it stands still."),
    1: ("1 · The LiDAR sees a person", "AI person detector on the LiDAR scan: position to a few centimetres (Human LoS)."),
    2: ("2 · Out of sight, not forgotten", "The person walked into a room. The AI's memory keeps them there (Human NLoS)."),
    3: ("3 · A hidden person, never seen", "Someone sits behind a wall the whole time. Only the Wi-Fi senses them (laptop in that room)."),
    4: ("4 · Smoke", "The AI scan cleaner removes the fake smoke returns: the map and the robot's position stay right."),
    5: ("5 · They come out", "The LiDAR sees both people again, also through the smoke, as they leave."),
    6: ("6 · Empty building", "Nobody is there, and the system says so."),
}


def _path(win, free, a, b):
    from simulation import s3dis_robot_mission as sim
    cells = np.argwhere(free)
    xy = sim.cell_xy(win, cells)
    ca = tuple(cells[np.argmin(np.linalg.norm(xy - np.asarray(a), axis=1))])
    cb = tuple(cells[np.argmin(np.linalg.norm(xy - np.asarray(b), axis=1))])
    pts = [sim.cell_xy(win, rc) for rc in sim.smooth_path(free, sim.astar(free, ca, cb))]
    return [np.asarray(a, float)] + pts[1:-1] + [np.asarray(b, float)]


def _walk(win, free, plan, speed=0.6):
    """plan: list of ('at', t, xy) / ('walk', t0, t1, xy_to) / ('sit', t0, t1) -> path [DURATION*FS, 2]."""
    n = int(DURATION * FS)
    out = np.zeros((n, 2))
    pos = np.asarray(plan[0][2], float)
    out[:] = pos
    rng = np.random.default_rng(3)
    for step in plan[1:]:
        if step[0] == "walk":
            _, t0, t1, to = step
            pts = _path(win, free, pos, to)
            seg = np.cumsum([0] + [np.linalg.norm(b - a) for a, b in zip(pts[:-1], pts[1:])])
            k0, k1 = int(t0 * FS), int(t1 * FS)
            s = np.linspace(0, seg[-1], k1 - k0)
            out[k0:k1] = np.column_stack([np.interp(s, seg, [p[0] for p in pts]), np.interp(s, seg, [p[1] for p in pts])])
            pos = np.asarray(to, float)
            out[k1:] = pos
        elif step[0] == "sit":                         # seated: a few cm of sway (breathing, shifting)
            _, t0, t1 = step
            k0, k1 = int(t0 * FS), int(t1 * FS)
            t = np.arange(k1 - k0) / FS
            lean = 0.10 * np.sin(2 * np.pi * t / 9.0) ** 3            # leaning, shifting in the chair
            sway = np.column_stack([lean + 0.03 * np.sin(2 * np.pi * 0.25 * t) + 0.02 * np.sin(2 * np.pi * 0.7 * t + 1),
                                    0.5 * lean + 0.03 * np.sin(2 * np.pi * 0.19 * t + 2) + 0.02 * np.sin(2 * np.pi * 1.1 * t)])
            jitter = np.cumsum(rng.normal(0, 0.0015, (k1 - k0, 2)), 0)
            jitter -= np.linspace(0, 1, k1 - k0)[:, None] * jitter[-1]          # returns to the seat
            out[k0:k1] = pos + sway + jitter
    return out


def build():
    """Paths and presence schedules (100 Hz) of the two people, for Simulator(args) via args.walks / args.schedules."""
    from simulation import s3dis_robot_mission as sim
    win = sim.load_window(AREA, WINDOW)
    free = sim.largest_component(sim.plan_grid(win, 0.20))
    a = _walk(win, free, [("at", 0, (-14.6, 15.6)),
                          ("walk", 4.0, 14.0, (-14.6, 12.9)),
                          ("sit", 14.0, 22.0),
                          ("walk", 22.0, 30.0, ROOM_A),
                          ("sit", 30.0, 102.0),
                          ("walk", 102.0, 110.0, (-14.6, 9.4)),
                          ("walk", 110.0, 126.0, (-14.6, 16.4))])
    b = _walk(win, free, [("at", 0, SEAT_B),
                          ("sit", 0.0, 122.0),
                          ("walk", 122.0, 128.0, (-14.7, 7.4)),
                          ("walk", 128.0, 140.0, (-14.6, 16.4))])
    n = int(DURATION * FS)
    present_a, present_b = np.zeros(n, bool), np.zeros(n, bool)
    present_a[:int(126 * FS)] = True
    present_b[:int(140 * FS)] = True
    return [a, b], [present_a, present_b]


def phase_at(t):
    """(start time, robot target or None, caption number) of the step active at simulated time t."""
    cur = ROBOT[0]
    for step in ROBOT:
        if t >= step[0]:
            cur = step
    return cur


def condition_at(t):
    cur = CONDITION[0][1]
    for t0, name in CONDITION:
        if t >= t0:
            cur = name
    return cur
