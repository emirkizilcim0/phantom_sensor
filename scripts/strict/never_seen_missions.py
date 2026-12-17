"""Missions with a GENUINELY never-seen person (13 Dec 2026). PREPARED; rendering NOT launched.

Finding: in the step-2 test missions the LiDAR sees every person within the first 0-21 scans, so "never seen" moments do
not exist there; earlier "never seen" numbers meant "not seen for > 30 s". A first design (a pocket the route never sees)
failed: the patrol route sees ~all free space of every window (pocket >= 2 m2 in 1 of 6 rooms tested). Design used:
  1  split the window's free space into rooms at narrow doorways (free space eroded by 0.45 m, connected parts);
  2  choose one room of >= 3 m2 (not the one holding the Tx); CLOSE its doorway (those cells become wall in this
     mission's map, so LiDAR, route planning and the Sionna scene all see a closed door);
  3  the person walks (random waypoints, breathing / micro-motion pauses, no walk-out) only inside that room;
  4  after generation, simulated LiDAR scans along the whole patrol are re-checked: any beam hitting the person rejects
     the mission.
Candidate windows: slam_out/step2_missions.json (dev: Areas 1, 2, 4, 5; test: Area 6 only - the building held out
of all training; Area 3 rooms were in step-2 training).
The simulator file is not modified: its load_window / human_walk are wrapped in this process only.

    python scripts/strict/never_seen_missions.py plan [--n 24]      (CPU: closable-room check, no rendering)
    python scripts/strict/never_seen_missions.py generate --procs 2  (GPU, NOT launched)
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from simulation import s3dis_robot_mission as sim  # noqa: E402

PLAN = ROOT / "slam_out/strict/never_seen_missions.json"
_state = {}


def closed_room(win, tx_xy, rng=None):
    """(window with the chosen room's doorway closed, room mask) or None."""
    from scipy import ndimage
    free = win.floor & ~win.occ
    k = int(np.ceil(0.45 / win.res))
    core = ndimage.binary_erosion(free, iterations=k)
    lab, n = ndimage.label(core)
    if n < 2:
        return None
    rooms = []
    for i in range(1, n + 1):
        part = ndimage.binary_dilation(lab == i, iterations=k) & free
        area = part.sum() * win.res ** 2
        if 3.0 <= area <= 0.4 * free.sum() * win.res ** 2:            # a side room, not the main area
            rooms.append((area, i, part))
    tr, tc = win.to_cell(np.asarray(tx_xy, float)[None])
    rooms = [r for r in rooms if not r[2][tr[0], tc[0]]]
    if len(rooms) < 1:
        return None
    rooms.sort(key=lambda r: r[0])
    area, i, room = rooms[0] if rng is None else rooms[int(rng.integers(len(rooms)))]
    others = free & ~room
    door = ndimage.binary_dilation(room, iterations=3) & others        # the doorway strip just outside the room
    if not door.any():
        return None
    occ, wall = win.occ | door, win.wall | door
    out = sim.Window(occ, wall, win.floor & ~door, win.res, win.origin)
    try:                                                              # the robot must still have somewhere to go
        robot = sim.largest_component(sim.plan_grid(out, 0.25))
    except ValueError:
        return None
    if robot.sum() * sim.PLAN_RES ** 2 < 8.0:
        return None
    k2 = int(round(sim.PLAN_RES / win.res))                          # the robot's area must not reach into the room
    h, w = (room.shape[0] // k2) * k2, (room.shape[1] // k2) * k2
    room_c = room[:h, :w].reshape(h // k2, k2, w // k2, k2).any(axis=(1, 3))
    hh, ww = min(robot.shape[0], room_c.shape[0]), min(robot.shape[1], room_c.shape[1])
    if (robot[:hh, :ww] & room_c[:hh, :ww]).any():
        return None
    return out, room


_orig_load, _orig_walk = sim.load_window, sim.human_walk


def load_window(area, window):
    win = _orig_load(area, window)
    got = closed_room(win, _state["tx"], np.random.default_rng(_state["seed"]))
    if got is None:
        raise ValueError("no closable room")
    _state["room"] = got[1]
    _state["room_m2"] = float(got[1].sum() * win.res ** 2)
    return got[0]


def human_walk(win, duration, seed, *a, **k):
    wh = sim.Window(win.occ, win.wall, win.floor & _state["room"], win.res, win.origin)
    return _orig_walk(wh, duration, seed, *a, **k)


def visibility_audit(path):
    """EVERY patrol LiDAR scan of the mission (5.5 Hz, the person at its true breathing / micro-motion position):
    first visible scan, visible scans, person returns (beams), visible duration. (Fixed 13 Dec: the first version
    checked every third scan only.)"""
    d = np.load(path)
    win = sim.Window(d["occ"], d["wall"], d["floor"], float(d["res"]), np.asarray(d["origin"], float))
    pose, hxy, pres, t = d["patrol_pose"], d["patrol_human_xy"], d["patrol_human_present"], d["patrol_times"]
    out = dict(scans=int(len(pose)), scans_with_person_present=int(pres.sum()), visible_scans=0, person_returns=0,
               first_visible_scan=None, first_visible_s=None)
    for i in range(len(pose)):
        if not pres[i]:
            continue
        _a, _r, lab = sim.lidar_scan(win, pose[i], bodies=[(hxy[i], sim.HUMAN_LIDAR_RADIUS, 0)],
                                     rng=np.random.default_rng(i), return_hits=True)
        k = int((lab == 0).sum())
        if k:
            out["visible_scans"] += 1
            out["person_returns"] += k
            if out["first_visible_scan"] is None:
                out["first_visible_scan"], out["first_visible_s"] = i, round(float(t[i]), 2)
    out["visible_duration_s"] = round(out["visible_scans"] / float(d["scan_hz"]), 2)
    return out


def random_windows(area, rng, n, side=(7.0, 10.0), tries=600):
    d = np.load(sim.AREA_DIR / f"{area}.npz")
    lo = np.asarray(d["origin"], float)
    hi = lo + np.array(d["occ"].shape[::-1]) * float(d["res"])
    out = []
    for _ in range(tries):
        sd = float(rng.choice(side))
        if np.any(hi - lo < sd):
            continue
        c = rng.uniform(lo + sd / 2, hi - sd / 2)
        box = [round(float(v), 2) for v in (c[0] - sd / 2, c[1] - sd / 2, c[0] + sd / 2, c[1] + sd / 2)]
        win = sim.load_window(area, box)
        if not 0.03 <= float(win.wall[1:-1, 1:-1].mean()) <= 0.35:
            continue
        try:
            txf = sim.largest_component(sim.plan_grid(win, 0.15))
        except ValueError:
            continue
        tx = sim.cell_xy(win, np.argwhere(txf))[rng.integers(int(txf.sum()))]
        out.append(dict(area=area, window=box, tx=[round(float(v), 2) for v in tx], kind="small" if sd < 8 else "medium"))
        if len(out) >= n:
            break
    return out


def overlap(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    return ix * iy / min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1]))


# buildings outside the training lineage (13 Dec overlap audit: Area_3 and Proc_01-48 were used in training)
TEST_BUILDINGS = ["Area_6"] + [f"Proc_{i}" for i in range(49, 57)]
DEV_BUILDINGS = ["Area_1", "Area_2", "Area_4", "Area_5"]


def plan(args):
    """Dev: step-2 windows of Areas 1, 2, 4, 5 (development only). Test (confirmation): new windows in Area_6 and the
    procedural buildings Proc_49-56; a test window may overlap another test window by at most 10 % (independent
    units); never overlaps any training / validation / development window (different buildings)."""
    rng = np.random.default_rng(20261215)
    jobs = []

    def add(w, role):
        seed = int(9300 + len(jobs))
        got = closed_room(sim.load_window(w["area"], w["window"]), w["tx"], np.random.default_rng(seed))
        if got is None:
            return False
        jobs.append(dict(area=w["area"], window=w["window"], tx=w["tx"], kind=w.get("kind", "small"), role=role, seed=seed,
                         room_m2=round(float(got[1].sum() * 0.05 ** 2), 1), name=f"never_{len(jobs):03d}"))
        print(jobs[-1]["name"], w["area"], role, "closed room", jobs[-1]["room_m2"], "m2", flush=True)
        return True
    for w in json.loads((ROOT / "slam_out/step2_missions.json").read_text()):
        if w["area"] in DEV_BUILDINGS and sum(j["role"] == "dev" for j in jobs) < args.n_dev:
            add(w, "dev")
    for area in TEST_BUILDINGS:
        got = 0
        for w in random_windows(area, rng, 150, tries=2500):
            if got >= args.per_building:
                break
            if any(j["area"] == area and overlap(j["window"], w["window"]) > 0.10 for j in jobs if j["role"] == "test"):
                continue
            got += add(w, "test")
    PLAN.parent.mkdir(parents=True, exist_ok=True)
    PLAN.write_text(json.dumps(jobs, indent=1) + "\n")
    print("saved", PLAN, {r: sum(j["role"] == r for j in jobs) for r in ("dev", "test")},
          "test buildings:", sorted({j["area"] for j in jobs if j["role"] == "test"}))


def run_one(job):
    """In-process generation with the wrapped planner / walker (one mission per process)."""
    _state["tx"], _state["seed"] = job["tx"], job["seed"]
    sim.load_window, sim.human_walk = load_window, human_walk
    out = ROOT / "datasets/robot_rx" / f"{job['name']}.npz"
    sys.argv = ["s3dis_robot_mission", "--area", job["area"], "--window", *map(str, job["window"]), "--tx", *map(str, job["tx"]),
                "--stops", "6", "--seed", str(job["seed"]), "--micro-motion", "--pause-s", "1", "25", "--out", str(out)]
    sim.main()
    audit = visibility_audit(out)
    (out.parent / f"{out.stem}.visibility.json").write_text(json.dumps(audit, indent=1) + "\n")
    verdict = "PERSON_NEVER_SEEN" if audit["visible_scans"] == 0 else "PERSON_EVER_SEEN"
    print(verdict, _state.get("room_m2"), json.dumps(audit), flush=True)


def generate(args):
    from concurrent.futures import ThreadPoolExecutor
    jobs = json.loads(PLAN.read_text())

    def one(job):
        out = ROOT / "datasets/robot_rx" / f"{job['name']}.npz"
        if out.is_file():
            return job["name"], "exists"
        log = ROOT / "datasets/robot_rx" / f"{job['name']}.log"
        with open(log, "w") as f:
            p = subprocess.run([sys.executable, __file__, "one", json.dumps(job)], cwd=ROOT, stdout=f, stderr=subprocess.STDOUT)
        text = log.read_text()
        if p.returncode or "PERSON_NEVER_SEEN" not in text:
            out.unlink(missing_ok=True)                      # seen or failed: not a never-seen mission
            return job["name"], "rejected"
        return job["name"], "ok"
    with ThreadPoolExecutor(args.procs) as ex:
        for name, st in ex.map(one, jobs):
            print(name, st, flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=("plan", "generate", "one"))
    ap.add_argument("job", nargs="?")
    ap.add_argument("--n-dev", type=int, default=12)
    ap.add_argument("--per-building", type=int, default=3)
    ap.add_argument("--procs", type=int, default=2)
    args = ap.parse_args()
    if args.mode == "one":
        run_one(json.loads(args.job))
    else:
        {"plan": plan, "generate": generate}[args.mode](args)


if __name__ == "__main__":
    main()
