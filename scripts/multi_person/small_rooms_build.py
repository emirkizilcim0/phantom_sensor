"""LiDAR builds of the small-room missions (slam_out/small_rooms.json), clear air + light fog, into
D:/kiroshi_cache/mp_small, with the installed scan cleaner and smoke-trained detector (as the v3/v4 builds).
CPU only, 3 workers.

    python scripts/multi_person/small_rooms_build.py
"""
import json
import os
import sys
from multiprocessing import Pool
from pathlib import Path

os.environ.setdefault("KIROSHI_MP_CACHE", "D:/kiroshi_cache/mp_small")
os.environ.setdefault("KIROSHI_BUILD_GPU", "0")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


def job(args):
    name, tag, cond_key = args
    import simulation.lidar_conditions as lc
    from models.multi_frames import CACHE, build_lidar
    if (CACHE / f"lidar_{name}_{tag}.npz").is_file():
        return f"{name} {tag} exists"
    try:
        build_lidar(name, tag, lc.TEST_CONDITIONS[cond_key] if cond_key else {})
        return f"{name} {tag} ok"
    except Exception as e:  # report and keep going
        return f"{name} {tag} FAILED {e}"


if __name__ == "__main__":
    os.chdir(ROOT)
    names = [j["name"] for j in json.loads(Path("slam_out/small_rooms.json").read_text())
             if (ROOT / "datasets/robot_rx" / f"{j['name']}.npz").is_file()]
    jobs = [(n, t, c) for n in names for t, c in (("clear", None), ("v_fog_light", "fog_light"))]
    print(f"{len(jobs)} builds", flush=True)
    with Pool(3, maxtasksperchild=4) as pool:
        for r in pool.imap_unordered(job, jobs):
            print(r, flush=True)
    print("SMALL_BUILDS_DONE", flush=True)
