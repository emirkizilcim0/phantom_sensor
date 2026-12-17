"""Transfer 08 phase 2: render multi-stop missions with the ORIGINAL Pygame worker (robot_rx_interactive.csi_worker,
unmodified). In the render process only, the worker's noise draw returns zeros, so clean |CFR| is recorded; receiver
noise is added offline (RULES.md). One fresh process per building; resumable; metered.
    python simulation/v6next/t8p2_render.py pilot | all"""
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "slam"), str(ROOT / "simulation"), str(ROOT / "simulation/v6next")]
CACHE = Path("D:/kiroshi_cache/v6_next/transfer_08_phase2")
OUT = ROOT / "slam_out/v6_next/transfer_08_phase2"
GAP = 2000                                         # packet offset between missions in the concatenated person walk
SEG = 50


class ZeroNoise:
    """Stands in for the worker's np.random.default_rng(0): normal() returns zeros, everything else is a real RNG."""
    def __init__(self, *a, **k):
        import numpy.random as nr
        self._g = _real(0)

    def normal(self, loc=0.0, scale=1.0, size=None):
        return np.zeros(size) + loc

    def __getattr__(self, n):
        return getattr(self._g, n)


_real = np.random.default_rng


class Driver:
    """Pipe stand-in: queue of listens (robot_xy, k0, nseg, id); collects the worker's segments and empty traces."""
    def __init__(self, jobs):
        self.jobs = list(jobs)[::-1]; self.cur = None; self.segs = []; self.out = {}; self.empty = {}

    def poll(self):
        return self.cur is not None and len(self.segs) >= self.cur[2]

    def send(self, msg):
        if msg[0] == "error":
            raise RuntimeError(msg[1])
        if msg[0] == "seg":
            self.segs.append(msg[2])
        elif msg[0] == "empty":
            self.empty[msg[1]] = msg[2][0]

    def recv(self):
        if self.cur is not None:
            self.out[self.cur[3]] = np.concatenate(self.segs)[: self.cur[2] * SEG]
        if not self.jobs:
            return None
        self.cur = self.jobs.pop(); self.segs = []
        return ("start", self.cur[0], self.cur[1], [True, False, False, False], self.cur[3])


def render_room(name, limit=None, only=None):
    import t6_walk as w
    import robot_rx_interactive as live
    mf = "missions_v2.npy" if only is not None and min(only) >= 12 else "missions.npy"   # R2 extension
    M = {r["name"]: r for r in np.load(CACHE / mf, allow_pickle=True)}[name]
    w.sim.AREA_DIR = w.AREAS
    n = len(M["traj"]) if limit is None else limit
    sel = list(range(n)) if only is None else list(only)
    n = len(M["traj"])
    walk = np.zeros((n * GAP, 2))
    for m in range(n):
        walk[m * GAP:m * GAP + 1900] = M["traj"][m]
        walk[m * GAP + 1900:(m + 1) * GAP] = M["traj"][m][-1]
    st = M["stops"]
    jobs = []
    for m in sel:
        b = m * GAP
        jobs += [(st["B"][0], b, 38, f"{m}_s0"), (st["C"][1], b + 750, 8, f"{m}_s1"), (st["C"][2], b + 1500, 8, f"{m}_s2"), (st["D"][2], b + 1500, 8, f"{m}_s3")]
    drv = Driver(jobs)
    np.random.default_rng = ZeroNoise                  # render process only: the worker's single noise generator
    try:
        live.csi_worker(drv, name, M["window"], [*M["tx"], w.sim.TX_HEIGHT], 200000, 5, [walk] * 4)
    finally:
        np.random.default_rng = _real
    out = {k: v.astype("float32") for k, v in drv.out.items()}
    out.update({f"empty_{k}": v.astype("float32") for k, v in drv.empty.items()})
    assert all(np.isfinite(v).all() for v in out.values())
    tag = "_pilot" if limit else ("_" + "-".join(map(str, sel)) if only is not None else "")
    dst = CACHE / "renders" / f"{name}{tag}.npz"
    dst.parent.mkdir(exist_ok=True)
    np.savez_compressed(dst, **out)


def budget():
    import gpu_budget as g
    g.LEDGER, g.HEART = OUT / "gpu.jsonl", OUT / ".heartbeat.json"
    g.CAP_S, g.PHASE_CAP_S = 2700., None
    return g


def main():
    mode = sys.argv[1]
    if mode == "one":
        render_room(sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else None); return
    if mode == "subset":
        render_room(sys.argv[2], only=[int(x) for x in sys.argv[3].split(",")]); return
    names = json.loads((OUT / "missions.json").read_text())["selected"]
    g = budget()
    with g.Budget(f"T8p2 render {mode}", 60 if mode == "pilot" else 600 if mode != "walk2" else 900) as b:
        b.watchdog()
        if mode == "gate":                                  # R1: one breathing (index 0) + one small-motion (index 4) mission
            for nm in names[:4]:
                b.check(60); t = time.time()
                subprocess.run([sys.executable, "-B", __file__, "subset", nm, "0,4"], check=True)
                print(nm, round(time.time() - t, 1), "left", round(b.left()), flush=True)
            return
        if mode == "walk2":                                 # R2: extra walking missions 12.. per building
            M2 = {r["name"]: len(r["traj"]) for r in np.load(CACHE / "missions_v2.npy", allow_pickle=True)}
            for nm in names:
                sub = ",".join(map(str, range(12, M2[nm])))
                if not sub or (CACHE / "renders" / f"{nm}_{sub.replace(',', '-')}.npz").exists():
                    continue
                b.check(100); t = time.time()
                subprocess.run([sys.executable, "-B", __file__, "subset", nm, sub], check=True)
                print(nm, round(time.time() - t, 1), "left", round(b.left()), flush=True)
            return
        if mode in ("walk", "small"):                       # R1: walking (8-11) / small-motion (4-7) missions, all 16 buildings
            sub = "8,9,10,11" if mode == "walk" else "4,5,6,7"
            for nm in names:
                if (CACHE / "renders" / f"{nm}_{sub.replace(',', '-')}.npz").exists():
                    continue
                b.check(150); t = time.time()
                subprocess.run([sys.executable, "-B", __file__, "subset", nm, sub], check=True)
                print(nm, round(time.time() - t, 1), "left", round(b.left()), flush=True)
            return
        for nm in (names[:1] if mode == "pilot" else names):
            if mode != "pilot" and (CACHE / "renders" / f"{nm}.npz").exists():
                continue
            b.check(150)
            t = time.time()
            subprocess.run([sys.executable, "-B", __file__, "one", nm] + (["1"] if mode == "pilot" else []), check=True)
            print(nm, round(time.time() - t, 1), "left", round(b.left()), flush=True)


if __name__ == "__main__":
    main()
