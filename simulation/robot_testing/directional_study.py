"""Does a turning DIRECTIONAL receiver point at a person the LiDAR cannot see? (11 Dec 2026)

Replays stops of the existing simulated validation missions (same rooms, Tx, robot stops and people walks; the
mission generator and its data are not changed). At each stop with someone present, the radio paths are traced
once per 0.5 s with Sionna (as the generator does), and the receiver's antenna pattern is applied to every path
afterwards for 24 headings, 15 degrees apart: a 10 dBi patch (65 deg beam, -15 dB behind) and, for comparison, an
omni antenna. A heading's "motion energy" = how much the CSI amplitude changes over the 2 s window (mean over
subcarriers, relative to its mean). The estimated direction is the heading with the most motion energy.
No network and no training: this checks whether the information is in the signal at all.

Rule written before any result: slam_out/directional/pass_rule.txt. Data: D:/kiroshi_cache/directional/.

    python -m simulation.robot_testing.directional_study --missions 10 --stops 6
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from simulation import s3dis_robot_mission as sm  # noqa: E402

OUT = Path("D:/kiroshi_cache/directional")
HEADINGS = np.deg2rad(np.arange(0, 360, 15))
WINDOW_S, SEG = 2.0, 50                                # 2 s window, one trace per 50 packets (as the generator)


def patch_gain(dphi, hpbw_deg=65.0, floor_db=-15.0):
    """Amplitude gain of a 10 dBi patch in azimuth: Gaussian main lobe, -15 dB floor (back and side lobes)."""
    d = np.angle(np.exp(1j * dphi))
    power = np.maximum(np.exp(-4 * np.log(2) * (np.rad2deg(d) / hpbw_deg) ** 2), 10 ** (floor_db / 10))
    return np.sqrt(power)


def blocked(win, a, b, step=0.05, skip=0.35):
    """True if a wall or furniture cell (the LiDAR's world) lies on the straight line a -> b."""
    d = np.linalg.norm(b - a)
    if d <= 2 * skip:
        return False
    for s in np.arange(skip, d - skip, step):
        p = a + (b - a) * s / d
        c = int((p[0] - win.origin[0]) / win.res)
        r = int((p[1] - win.origin[1]) / win.res)
        if 0 <= r < win.occ.shape[0] and 0 <= c < win.occ.shape[1] and win.occ[r, c]:
            return True
    return False


def as_np(x):
    return np.asarray(x.numpy() if hasattr(x, "numpy") else x)


def heading_csi(paths, freqs, steps):
    """[headings + omni, time, subcarrier] amplitudes from one trace: antenna pattern applied per path."""
    a, tau = paths.cir(sampling_frequency=sm.FS, num_time_steps=steps, normalize_delays=True, out_type="numpy")
    a = np.asarray(a).reshape(-1, steps)                       # [paths, time] (one Tx, one Rx, one antenna each)
    tau = np.asarray(tau).reshape(-1)
    phi = as_np(paths.phi_r).reshape(-1)
    n = min(len(a), len(tau), len(phi))
    a, tau, phi = a[:n], tau[:n], phi[:n]
    ok = np.isfinite(tau) & (np.abs(a).sum(1) > 0)
    a, tau, phi = a[ok], tau[ok], phi[ok]
    ph = np.exp(-2j * np.pi * np.outer(tau, freqs))            # [paths, subcarrier]
    g = np.stack([patch_gain(phi - h) for h in HEADINGS] + [np.ones_like(phi)])   # [H+1, paths]
    return np.abs(np.einsum("hp,pt,pf->htf", g, a, ph))


def motion_energy(amp, rng, noise=0.02):
    """amp [H+1, T, F] -> [H+1]: power of the person band (0.5-12 Hz) above the noise floor, which is measured in
    the 20-50 Hz band where a walking person puts almost nothing (white receiver noise is flat), relative to the
    mean power. The generator's receiver noise (2% of the mean omni amplitude) is added first."""
    amp = np.abs(amp + rng.normal(0, noise * amp[-1].mean(), amp.shape))
    x = amp - amp.mean(1, keepdims=True)
    p = np.abs(np.fft.rfft(x, axis=1)) ** 2                        # [H+1, freq, F]
    f = np.fft.rfftfreq(amp.shape[1], 1 / sm.FS)
    band, quiet = (f >= 0.5) & (f <= 12), (f >= 20) & (f <= 50)
    excess = np.maximum(p[:, band].sum(1) - p[:, quiet].mean(1) * band.sum(), 0)
    return (excess / np.maximum((amp.mean(1) ** 2) * amp.shape[1] ** 2, 1e-30)).mean(-1)


def bearing(a, b):
    v = b - a
    return float(np.arctan2(v[1], v[0]))


def angdiff(x, y):
    return float(np.rad2deg(abs(np.angle(np.exp(1j * (x - y))))))


def main():
    from simulation.robot_testing import sionna_robot_experiment as rt
    from models.multi_frames import names_of
    ap = argparse.ArgumentParser()
    ap.add_argument("--missions", type=int, default=10)
    ap.add_argument("--stops", type=int, default=6, help="stops per mission with someone present")
    ap.add_argument("--rays", type=int, default=200000)
    ap.add_argument("--depth", type=int, default=5)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(5)
    freqs = np.asarray(as_np(rt.subcarrier_frequencies(sm.SUBCARRIERS, sm.SPACING_HZ)), float)
    solver = rt.PathSolver(deterministic=True)
    rows, t0 = [], time.time()
    for name in names_of("validation")[:args.missions]:
        z = np.load(ROOT / "datasets/robot_rx" / f"{name}.npz")
        win = sm.load_window(str(z["area"]), tuple(np.asarray(z["window"], float)))
        walls, furniture = sm.scene_boxes(win)
        K = int(z["n_people"]) if "n_people" in z.files else 1
        if "people_xy_100hz" in z.files:
            people, present = z["people_xy_100hz"], z["people_present_100hz"]
        else:
            people, present = z["human_xy_100hz"][:, None], z["human_present_100hz"][:, None]
        tx = np.asarray(z["tx"], float)
        stops, poses = z["stops_patrol"], z["stop_patrol_pose"]
        cand = [s for s in range(len(stops)) if present[int(stops[s, 0] * sm.FS):int(stops[s, 0] * sm.FS) + 300].any()]
        pick = rng.permutation(cand)[:args.stops]
        with TemporaryDirectory(prefix="dir_rt_", dir=OUT) as mesh_dir:
            scene, movers = sm.build_scene(rt, Path(mesh_dir), win, walls, furniture, with_human=K)
            scene.add(rt.Transmitter(name="tx", position=[float(v) for v in tx]))
            rx = rt.Receiver(name="rx", position=[float(tx[0] + 1.0), float(tx[1]), sm.RX_HEIGHT])
            scene.add(rx)
            names = sm.human_names(K)
            for s in sorted(int(x) for x in pick):
                robot = np.asarray(poses[s], float)[:2]
                body, zr = movers["robot"]
                body.position = [float(robot[0]), float(robot[1]), zr]
                rx.position = [float(robot[0]), float(robot[1]), sm.RX_HEIGHT]
                k0 = int(stops[s, 0] * sm.FS) + 100                      # 1 s into the stop
                n = int(WINDOW_S * sm.FS)
                amps = []
                for j in range(0, n, SEG):
                    k = k0 + j
                    for q, hn in enumerate(names):
                        b, zz = movers[hn]
                        if present[min(k, len(present) - 1), q]:
                            hxy = people[k, q]
                            vel = (people[min(k + 10, len(people) - 1), q] - hxy) / 0.1
                            b.position = [float(hxy[0]), float(hxy[1]), zz]
                            b.velocity = [float(vel[0]), float(vel[1]), 0.0]
                        else:
                            far = win.origin + win.size / 2 + np.array([sm.AWAY + 5.0 * q, 0.0])
                            b.position = [float(far[0]), float(far[1]), zz]
                            b.velocity = [0.0, 0.0, 0.0]
                    paths = solver(scene=scene, max_depth=args.depth, samples_per_src=args.rays, los=True,
                                   specular_reflection=True, diffuse_reflection=False, refraction=True, seed=1)
                    amps.append(heading_csi(paths, freqs, SEG))
                amp = np.concatenate(amps, 1)                            # [H+1, T, F]
                e = motion_energy(amp, rng)
                here = [q for q in range(K) if present[k0 + n // 2, q]]
                ppl = [dict(xy=people[k0 + n // 2, q].tolist(), bearing=bearing(robot, people[k0 + n // 2, q]),
                            dist=float(np.linalg.norm(people[k0 + n // 2, q] - robot)),
                            hidden=bool(blocked(win, robot, people[k0 + n // 2, q]))) for q in here]
                rows.append(dict(mission=name, stop=s, robot=robot.tolist(), tx_bearing=bearing(robot, tx[:2]),
                                 energy=e[:-1].tolist(), omni_energy=float(e[-1]), people=ppl))
                np.save(OUT / f"{name}_stop{s}_amp.npy", amp.astype(np.float16))
                print(f"{name} stop {s}: {len(ppl)} present ({sum(p['hidden'] for p in ppl)} hidden)  "
                      f"best heading {np.rad2deg(HEADINGS[np.argmax(e[:-1])]):.0f} deg  ({time.time() - t0:.0f} s)", flush=True)
        (OUT / "study.json").write_text(json.dumps(rows) + "\n")
    print("STUDY_DONE", flush=True)


if __name__ == "__main__":
    main()
