"""A/B: segment velocity 0.1 s (mission generator) vs 0.5 s (spatial experiment) for a still, breathing person
in line of sight of the robot, plus the empty room. Same room / micro-motion / noise. -> slam_out/velocity_check.json"""
import json, sys
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
ROOT = Path(__file__).resolve().parents[2]; sys.path[:0] = [str(ROOT)]
from simulation import s3dis_robot_mission as sim
from models.breathing_realism import band_powers
from simulation.robot_testing import sionna_robot_experiment as rt

room = json.loads((ROOT / "slam_out/spatial/plan.json").read_text())["dev"][0]
win = sim.load_window(room["area"], room["window"])
walls, furn = sim.scene_boxes(win)
c, u = np.array(room["c"]), np.array(room["u"])
out = {}
for trial in range(3):
    rng = np.random.default_rng(trial)
    micro = sim.micro_motion(1200, rng, 0.01)
    noise = np.random.default_rng(100 + trial)
    with TemporaryDirectory(dir="D:/kiroshi_cache") as md:
        scene, movers = sim.build_scene(rt, Path(md), win, walls, furn, with_human=1)
        tx = rt.Transmitter(name="tx", position=[*room["tx"]["robot_side"], sim.TX_HEIGHT]); scene.add(tx)
        rx = rt.Receiver(name="rx", position=[*room["stops"][0], sim.RX_HEIGHT]); scene.add(rx)
        movers["robot"][0].position = [*room["stops"][0], movers["robot"][1]]
        body, zb = movers[sim.human_names(1)[0]]
        base = c + 0.0 * u                               # the person stands at c (in line of sight of s1)
        solver = rt.PathSolver(deterministic=True)
        freqs = rt.subcarrier_frequencies(52, 312.5e3)
        for name, lag in (("empty", None), ("velocity 0.1 s", 10), ("velocity 0.5 s", 50)):
            amp = np.zeros((1000, 52), np.float32)
            for j in range(0, 1000, 50):
                if lag is None:
                    body.position = [1e3, 1e3, zb]; body.velocity = [0.0, 0.0, 0.0]
                else:
                    h = base + micro[j]; v = (micro[j + lag] - micro[j]) / (lag / 100)
                    body.position = [float(h[0]), float(h[1]), zb]; body.velocity = [float(v[0]), float(v[1]), 0.0]
                paths = solver(scene=scene, max_depth=5, samples_per_src=200000, los=True, specular_reflection=True,
                               diffuse_reflection=False, refraction=True, seed=1)
                amp[j:j + 50] = np.abs(paths.cfr(frequencies=freqs, sampling_frequency=100, num_time_steps=50, out_type="numpy")[0, 0, 0, 0])
            amp = np.abs(amp + noise.normal(0, 0.02 * amp.mean(), amp.shape))
            out.setdefault(name, []).append(band_powers(amp))
res = {n: {b: float(np.median([w[b] for w in v])) for b in v[0]} for n, v in out.items()}
res = {n: {b: dict(power=v[b], over_empty=round(v[b] / res["empty"][b], 2)) for b in v} for n, v in res.items()}
(ROOT / "slam_out/velocity_check.json").write_text(json.dumps(res, indent=1) + "\n")
print(json.dumps({n: {b: x["over_empty"] for b, x in v.items()} for n, v in res.items()}, indent=1))
