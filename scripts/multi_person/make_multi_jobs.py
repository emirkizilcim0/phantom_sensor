"""Job list for the multi-person missions (6 Dec): train / validation / unseen tests -> slam_out/multi_missions.json.

Windows come from the existing missions of each role, so the roles stay separated exactly as before:
train windows only from training missions, validation from validation, tests from the held-out windows of
Areas 1 and 5 (rooms never trained on), Area_6 (building never trained on) and Proc_49-56 (new floor plans,
generated today, never trained on)."""
import json
from pathlib import Path

import numpy as np

from simulation.s3dis_robot_mission import cell_xy, largest_component, load_window, plan_grid

ROOT = Path(__file__).resolve().parents[2]
rng = np.random.default_rng(20261206)


def window_of(name):
    z = np.load(ROOT / "datasets/robot_rx" / f"{name}.npz")
    return str(z["area"]), [round(float(v), 2) for v in z["window"]]


def random_tx(area, window):
    win = load_window(area, window)
    free = largest_component(plan_grid(win, 0.15))
    cells = np.argwhere(free)
    xy = cell_xy(win, cells[rng.integers(len(cells))])
    return [round(float(xy[0]), 2), round(float(xy[1]), 2)]


def proc_window(i):
    for log in ("procedural_buildings_v2.log", "procedural_buildings_test.log"):
        for line in (ROOT / "slam_out" / log).read_text().splitlines():
            if line.startswith(f"Proc_{i:02d} "):
                return json.loads(line.split(" ", 1)[1])["window"]
    raise KeyError(i)


MATERIALS = ["plasterboard", "brick", "concrete", "wood", "glass"]
M_P = [0.3, 0.25, 0.25, 0.1, 0.1]
jobs, seed = [], 700


def add(name, role, area, window, people):
    global seed
    seed += 1
    jobs.append(dict(name=name, role=role, area=area, window=window, tx=random_tx(area, window), seed=seed,
                     people=people, absent=0.5 if people == 1 else 0.3,
                     wall_material=str(rng.choice(MATERIALS, p=M_P)), wall_thickness=round(float(rng.uniform(0.08, 0.25)), 3),
                     wall_height=round(float(rng.uniform(2.5, 3.2)), 2),
                     walk_speed=[round(float(rng.uniform(0.4, 0.7)), 2), round(float(rng.uniform(0.8, 1.2)), 2)],
                     noise=round(float(rng.uniform(0.01, 0.04)), 3)))


train_windows = ["area1_mission", "area1_mideast_s11", "area1_midwest_s12", "area5_a_s21", "area5_b_s22", "area5_c_s23",
                 "area5_d_s24", "area5_e_s25", "area2_d200", "area2_d201", "area2_d202", "area2_d203", "area3_d210",
                 "area3_d211", "area4_d220", "area4_d222"]
for k, n in enumerate(train_windows):
    add(f"multi_tr{k:02d}", "train", *window_of(n), people=2 + k % 3)
for k, i in enumerate((25, 28, 31, 34, 37, 40, 43, 46)):
    add(f"multi_tr{16 + k:02d}", "train", f"Proc_{i:02d}", proc_window(i), people=2 + k % 3)
for k, n in enumerate(("area2_v204", "area3_v213", "area4_v224", "area5_d_v42")):
    add(f"multi_va{k:02d}", "validation", *window_of(n), people=2 + k % 3)
for k, n in enumerate(("area1_north_s3", "area1_north_s3", "area5_test_s31", "area5_test_s31")):
    add(f"multi_te{k:02d}", "test_rooms", *window_of(n), people=2 + k % 3)
for k, n in enumerate(("area6_a_u91", "area6_b_u92", "area6_c_u93", "area6_d_u94")):
    add(f"multi_u6{k:02d}", "test_area6", *window_of(n), people=2 + k % 3)
for k, i in enumerate(range(49, 57)):
    add(f"up{i:02d}", "test_procedural", f"Proc_{i:02d}", proc_window(i), people=1 if i % 2 else 2 + k % 3)

(ROOT / "slam_out/multi_missions.json").write_text(json.dumps(jobs, indent=1) + "\n")
print(len(jobs), "jobs;", {r: sum(j["role"] == r for j in jobs) for r in sorted({j["role"] for j in jobs})})
