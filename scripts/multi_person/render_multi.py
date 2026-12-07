"""Render the multi-person job list with several workers at once (GPU and CPU). Each worker claims a job with
a lock file, so no job is rendered twice; a crashed CPU render (random LLVM JIT error) is retried up to 3 times.

    python slam_out/chain_scripts/render_multi.py --worker gpu
    KIROSHI_MI_CPU=1 CUDA_VISIBLE_DEVICES= python slam_out/chain_scripts/render_multi.py --worker cpu --reverse
"""
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ap = argparse.ArgumentParser()
ap.add_argument("--worker", required=True)
ap.add_argument("--reverse", action="store_true")
ap.add_argument("--jobs", default="slam_out/multi_missions.json")
args = ap.parse_args()
jobs = json.load(open(ROOT / args.jobs))
if args.reverse:
    jobs = jobs[::-1]
locks = ROOT / "slam_out/render_locks"
locks.mkdir(exist_ok=True)
for j in jobs:
    out = ROOT / "datasets/robot_rx" / f"{j['name']}.npz"
    if out.is_file():
        continue
    try:
        fd = os.open(locks / f"{j['name']}.lock", os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        os.write(fd, args.worker.encode())
        os.close(fd)
    except FileExistsError:
        continue
    cmd = [sys.executable, "-m", "simulation.s3dis_robot_mission", "--area", j["area"], "--window", *map(str, j["window"]),
           "--tx", *map(str, j["tx"]), "--seed", str(j["seed"]), "--absent", str(j["absent"]), "--noise", str(j["noise"]),
           "--wall-material", j["wall_material"], "--wall-thickness", str(j["wall_thickness"]),
           "--wall-height", str(j["wall_height"]), "--walk-speed", *map(str, j["walk_speed"]),
           "--people", str(j["people"]), "--out", str(out)]
    for attempt in range(3):
        t0 = time.time()
        with open(out.with_suffix(".log"), "w") as log:
            rc = subprocess.call(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
        print(f"[{args.worker}] {j['name']} ({j['role']}, {j['people']} people) try {attempt + 1} rc={rc} "
              f"({time.time() - t0:.0f} s)", flush=True)
        if rc == 0 and out.is_file():
            break
print(f"[{args.worker}] RENDER_MULTI_DONE", flush=True)
