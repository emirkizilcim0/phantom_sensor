"""
sionna_test_experiment.py: ray-traced CSI of a person WALKING through a room (continuous sessions).

Dataset v2. Instead of independent snapshots on a grid, it records sessions:
  session 0        : empty-room calibration recording (no person)
  sessions 1..N    : empty lead-in -> a person walks a realistic path (human_trajectory.py) -> empty tail

The CSI is a continuous 100 Hz stream per session. The person's position is re-solved every SEG_STEPS packets (0.5 s),
with the person's real velocity for the Doppler within that segment; between segments the geometry updates, so you will
see small steps in amplitude every 0.5 s (a known approximation of per-packet ray tracing, which would take hours).
Noise is added to the whole stream, so overlapping windows share it like in a real recording.
Sliding windows are cut when the dataset is loaded (sionna_common.load_sionna), so any window/hop can be used.

Keep human_trajectory.py next to this file.
"""
import argparse
import time
from pathlib import Path
import numpy as np
import mitsuba as mi

_ap = argparse.ArgumentParser()
_ap.add_argument("--variant", choices=["auto", "llvm", "cuda"], default="auto",
                 help="Mitsuba/Dr.Jit backend. 'cuda' avoids the LLVM JIT (needs an NVIDIA GPU).")
_ap.add_argument("--geometry", choices=["top", "legacy"], default="top",
                 help="top: link along the top wall, people anywhere the 3DO localizer covers. "
                      "legacy: the original link coordinates, people only on the side the model covers.")
_ap.add_argument("--human", choices=["wood", "metal"], default="wood",
                 help="material of the person-box. 'metal' is unrealistically strong: use it only as a sanity check.")
_ap.add_argument("--no-wall", action="store_true", help="remove the internal wall (clean line-of-sight link, like the 3DO rooms)")
_ap.add_argument("--noise", type=float, default=0.02, help="relative measurement noise baked into the stream")
_ap.add_argument("--out-name", default="synthetic_csi_dataset.npz", help="output file inside datasets/sionna_results")
_ap.add_argument("--sessions", type=int, default=8, help="number of walking sessions (plus one empty calibration session)")
_ap.add_argument("--walk-s", type=float, default=40.0, help="seconds the person walks per session")
_ap.add_argument("--lead-s", type=float, default=8.0, help="empty seconds before the person enters")
_ap.add_argument("--tail-s", type=float, default=6.0, help="empty seconds after the person leaves")
_ap.add_argument("--calib-s", type=float, default=40.0, help="length of the empty calibration session")
_ap.add_argument("--seed", type=int, default=0)
ARGS, _ = _ap.parse_known_args()

def _pick_variants():
    """'auto' prefers the CUDA backend when PyTorch sees an NVIDIA GPU: Dr.Jit's LLVM JIT is unreliable on Windows
    ('JIT session error: Failed to materialize symbols ...')."""
    if ARGS.variant != "auto":
        return [ARGS.variant]
    try:
        import torch
        if torch.cuda.is_available():
            return ["cuda", "llvm"]
    except Exception:
        pass
    return ["llvm", "cuda"]


for _v in _pick_variants():
    try:
        mi.set_variant(f"{_v}_ad_mono_polarized")
        print(f"[mitsuba] variant {mi.variant()}  geometry '{ARGS.geometry}'")
        if _v == "llvm":
            print("[mitsuba] note: the LLVM JIT often fails on Windows; if you see 'JIT session error', re-run with --variant cuda")
        break
    except (ImportError, RuntimeError, ValueError):
        continue
else:
    raise SystemExit("no usable Mitsuba variant")

from sionna.rt import (
    load_scene, SceneObject, ITURadioMaterial, PlanarArray,
    Transmitter, Receiver, PathSolver, subcarrier_frequencies
)
from human_trajectory import make_session

OUTPUT_DIR = Path("datasets/sionna_results")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

CARRIER_FREQUENCY = 2.4e9
NUM_SUBCARRIERS = 52
SUBCARRIER_SPACING = 312.5e3
MAX_DEPTH = 3
ROOM_X, ROOM_Y, ROOM_Z = 8.0, 6.0, 3.0
TX_POSITION = [0.8, 5.0, 1.2] if ARGS.geometry == "top" else [0.5, 3.0, 1.2]
RX_POSITION = [7.3, 5.0, 1.2] if ARGS.geometry == "top" else [7.0, 3.2, 1.2]
WALL_X = 2.0

SAMPLE_RATE = 100.0
SEG_STEPS = 50                       # re-solve the person's position every 0.5 s
# area where the person may walk = where the 3DO localizer can output positions
REGION = (2.5, 6.0, 0.6, 5.4) if ARGS.geometry == "top" else (2.5, 5.8, 0.5, 3.6)

FREQUENCIES = subcarrier_frequencies(NUM_SUBCARRIERS, SUBCARRIER_SPACING)
rng = np.random.default_rng(ARGS.seed)


def write_box_obj(path: Path, size):
    sx, sy, sz = [float(v) / 2.0 for v in size]
    vertices = [(-sx, -sy, -sz), (sx, -sy, -sz), (sx, sy, -sz), (-sx, sy, -sz),
                (-sx, -sy, sz), (sx, -sy, sz), (sx, sy, sz), (-sx, sy, sz)]
    normals = [(0, 0, -1), (0, 0, 1), (0, -1, 0), (1, 0, 0), (0, 1, 0), (-1, 0, 0)]
    quad_faces = [((1, 2, 3, 4), 1), ((5, 8, 7, 6), 2), ((1, 5, 6, 2), 3),
                  ((2, 6, 7, 3), 4), ((3, 7, 8, 4), 5), ((4, 8, 5, 1), 6)]
    with open(path, "w") as f:
        for x, y, z in vertices: f.write(f"v {x} {y} {z}\n")
        for nx, ny, nz in normals: f.write(f"vn {nx} {ny} {nz}\n")
        for (a, b, c, d), ni in quad_faces:
            f.write(f"f {a}//{ni} {b}//{ni} {c}//{ni}\n")
            f.write(f"f {a}//{ni} {c}//{ni} {d}//{ni}\n")
    return str(path.resolve())


def build_scene(human_x=None, human_y=None, human_vx=0.0, human_vy=0.0):
    scene = load_scene()
    scene.frequency = CARRIER_FREQUENCY
    ROOM_MAT = ITURadioMaterial(name="room_mat", itu_type="plasterboard", thickness=0.15, color=[1, 1, 1], scattering_coefficient=0.5)
    HUMAN_MAT = ITURadioMaterial(name="human_mat", itu_type=ARGS.human, thickness=0.20, color=[1, 1, 1], scattering_coefficient=0.5)

    floor_m = write_box_obj(OUTPUT_DIR / "floor.obj", (ROOM_X, ROOM_Y, 0.1))
    wall_x_m = write_box_obj(OUTPUT_DIR / "wall_x.obj", (0.1, ROOM_Y, ROOM_Z))
    wall_y_m = write_box_obj(OUTPUT_DIR / "wall_y.obj", (ROOM_X, 0.1, ROOM_Z))
    internal_wall_m = write_box_obj(OUTPUT_DIR / "internal_wall.obj", (0.1, ROOM_Y, ROOM_Z))

    if not ARGS.no_wall:
        scene.add(SceneObject(fname=internal_wall_m, name="internal_wall", radio_material=ROOM_MAT, position=[WALL_X, ROOM_Y / 2, ROOM_Z / 2]))
    scene.add(SceneObject(fname=floor_m, name="floor", radio_material=ROOM_MAT, position=[ROOM_X / 2, ROOM_Y / 2, -0.05]))
    scene.add(SceneObject(fname=wall_x_m, name="wall_l", radio_material=ROOM_MAT, position=[0, ROOM_Y / 2, ROOM_Z / 2]))
    scene.add(SceneObject(fname=wall_x_m, name="wall_r", radio_material=ROOM_MAT, position=[ROOM_X, ROOM_Y / 2, ROOM_Z / 2]))
    scene.add(SceneObject(fname=wall_y_m, name="wall_f", radio_material=ROOM_MAT, position=[ROOM_X / 2, 0, ROOM_Z / 2]))
    scene.add(SceneObject(fname=wall_y_m, name="wall_b", radio_material=ROOM_MAT, position=[ROOM_X / 2, ROOM_Y, ROOM_Z / 2]))

    scene.tx_array = PlanarArray(num_rows=1, num_cols=1, vertical_spacing=0.5, horizontal_spacing=0.5, pattern="iso", polarization="V")
    scene.rx_array = PlanarArray(num_rows=1, num_cols=2, vertical_spacing=0.5, horizontal_spacing=0.0625, pattern="iso", polarization="V")

    tx = Transmitter(name="tx", position=TX_POSITION)
    rx = Receiver(name="rx", position=RX_POSITION)
    scene.add(tx)
    scene.add(rx)
    tx.look_at(rx)

    if human_x is not None and human_y is not None:
        human_m = write_box_obj(OUTPUT_DIR / "human.obj", (0.4, 0.2, 1.7))
        human_obj = SceneObject(fname=human_m, name="human", radio_material=HUMAN_MAT, position=[float(human_x), float(human_y), 0.85])
        human_obj.velocity = [float(human_vx), float(human_vy), 0.0]
        scene.add(human_obj)
    return scene


def solve_cfr(scene, steps=SEG_STEPS):
    """Complex CFR of one segment: (rx_ant=2, 52 subcarriers, steps)."""
    solver = PathSolver(deterministic=True)
    paths = solver(scene=scene, max_depth=MAX_DEPTH, los=True, specular_reflection=True, diffuse_reflection=False, refraction=True, seed=42)
    h = paths.cfr(frequencies=FREQUENCIES, sampling_frequency=SAMPLE_RATE, num_time_steps=steps, out_type="numpy")
    cfr = np.asarray(h[0, :, 0, 0, :, :], dtype=np.complex64)         # (2, steps, 52)
    return cfr.transpose(0, 2, 1)                                      # (2, 52, steps)


def record_session(sess, empty_c):
    """Complex CSI stream (n, 2, 52) for one session plan."""
    n = len(sess["present"])
    stream = np.repeat(empty_c[None], n, axis=0).astype(np.complex64)   # empty room: constant
    for k in range(0, n - n % SEG_STEPS, SEG_STEPS):
        if not sess["present"][k:k + SEG_STEPS].all():
            continue
        x, y = sess["pos"][k]
        v = sess["vel"][k:k + SEG_STEPS].mean(0)
        if np.linalg.norm(v) < 0.05:                                    # standing: breathing / fidgeting micro-motion
            v = rng.normal(0.0, 0.03, 2)
        seg = solve_cfr(build_scene(x, y, v[0], v[1]))                  # (2, 52, SEG_STEPS)
        stream[k:k + SEG_STEPS] = seg.transpose(2, 0, 1)
    return stream


if __name__ == "__main__":
    t0 = time.time()
    print("Generating trajectory dataset...")
    empty_c = solve_cfr(build_scene())[:, :, 0]                         # (2, 52)
    avoid = [TX_POSITION[:2], RX_POSITION[:2]]
    plans = [make_session(rng, "calib", REGION, avoid, SAMPLE_RATE, calib_s=ARGS.calib_s)]
    plans += [make_session(rng, "walk", REGION, avoid, SAMPLE_RATE, ARGS.lead_s, ARGS.walk_s, ARGS.tail_s) for _ in range(ARGS.sessions)]

    S, ses, pres, xy, vel = [], [], [], [], []
    for sid, plan in enumerate(plans):
        stream = record_session(plan, empty_c)
        amp = np.abs(stream)
        amp = np.abs(amp + ARGS.noise * float(amp.mean()) * rng.standard_normal(amp.shape))   # one noise realisation per stream
        S.append(amp.astype(np.float32)); n = len(amp)
        ses.append(np.full(n, sid, np.int16)); pres.append(plan["present"]); xy.append(plan["pos"]); vel.append(plan["vel"])
        print(f"  session {sid}: {n / SAMPLE_RATE:.0f} s, person present {plan['present'].mean() * 100:.0f}% | {time.time() - t0:.0f} s elapsed")

    S = np.concatenate(S)
    print(f"stream {S.shape}; empty mean {S[np.concatenate(pres) == 0].mean():.3e}, person mean {S[np.concatenate(pres) == 1].mean():.3e}")
    np.savez_compressed(OUTPUT_DIR / ARGS.out_name,
                        csi_stream=S, session_t=np.concatenate(ses), present_t=np.concatenate(pres),
                        xy_t=np.concatenate(xy), vel_t=np.concatenate(vel), fs=np.array(SAMPLE_RATE),
                        tx=np.array(TX_POSITION[:2]), rx=np.array(RX_POSITION[:2]),
                        room=np.array([ROOM_X, ROOM_Y]), wall_x=np.array(np.nan if ARGS.no_wall else WALL_X))
    print("Dataset Saved!")