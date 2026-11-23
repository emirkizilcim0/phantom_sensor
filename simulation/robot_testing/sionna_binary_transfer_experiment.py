"""Generate a new Sionna RT room for binary human-presence transfer tests."""

from __future__ import annotations

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np


ROOM = np.array([10.5, 7.5, 2.8])
TX = np.array([0.9, 1.1, 1.25])
RX = np.array([9.4, 6.5, 1.25])
PARTITION = np.array([7.9, 4.1, 0.9])
PARTITION_SIZE = np.array([0.2, 2.0, 1.8])
FS = 100
CARRIER_HZ = 2.4e9
SUBCARRIERS = 52
SPACING_HZ = 312.5e3
DEFAULT_OUT = Path("datasets/robot_test/sionna_binary_transfer.npz")


def trajectory(seconds, actor, phase, rng=None):
    """Smooth analytic track and velocity, with distinct routes for both human phases."""
    t = np.arange(seconds * FS) / FS
    if actor == 1:
        center, radii, period = [4.0, 3.7], [2.1, 1.4], 15.0
    else:
        center, radii, period = [5.4, 3.2], [1.8, 1.5], 10.0
    if rng is not None:
        # Perturb actual paths, not just receiver noise. Keep mover boxes clear
        # of the partition and within the room for all sampled trajectories.
        center = np.asarray(center) + rng.uniform(
            [-0.45, -0.40], [0.40 if actor == 1 else 0.10, 0.40])
        radii = np.asarray(radii) * rng.uniform(0.84, 1.08, size=2)
        period *= rng.uniform(0.85, 1.20)
        phase = rng.uniform(0, 2 * np.pi)
    frequency = 2 * np.pi / period
    angle = frequency * t + phase
    xy = np.asarray(center) + np.column_stack((np.cos(angle), np.sin(angle))) * radii
    velocity = frequency * np.column_stack((-np.sin(angle), np.cos(angle))) * radii
    return xy, velocity


def build_scene(mesh_dir, actor, rt):
    scene = rt.load_scene()
    scene.frequency = CARRIER_HZ
    room = rt.ITURadioMaterial(name="room_mat", itu_type="plasterboard", thickness=0.15)
    partition = rt.ITURadioMaterial(name="partition_mat", itu_type="concrete", thickness=0.2)
    width, depth, height = ROOM

    def box(name, size, position, material):
        mesh = rt.write_box_obj(mesh_dir / f"{name}.obj", size)
        obj = rt.SceneObject(fname=mesh, name=name, radio_material=material,
                             position=[float(value) for value in position])
        scene.add(obj)
        return obj

    box("floor", (width, depth, 0.1), [width / 2, depth / 2, -0.05], room)
    box("west", (0.1, depth, height), [0, depth / 2, height / 2], room)
    box("east", (0.1, depth, height), [width, depth / 2, height / 2], room)
    box("south", (width, 0.1, height), [width / 2, 0, height / 2], room)
    box("north", (width, 0.1, height), [width / 2, depth, height / 2], room)
    box("partition", PARTITION_SIZE, PARTITION.tolist(), partition)
    scene.tx_array = rt.PlanarArray(num_rows=1, num_cols=1, pattern="iso", polarization="V")
    scene.rx_array = rt.PlanarArray(num_rows=1, num_cols=2, horizontal_spacing=0.0625,
                                    pattern="iso", polarization="V")
    tx = rt.Transmitter(name="tx", position=TX.tolist())
    rx = rt.Receiver(name="rx", position=RX.tolist())
    scene.add(tx)
    scene.add(rx)
    tx.look_at(rx)

    mover = None
    if actor:
        name, material, size = (
            ("human", "wood", (0.45, 0.24, 1.72)) if actor == 1
            else ("robot", "metal", (0.55, 0.36, 0.37))
        )
        radio = rt.ITURadioMaterial(name=f"{name}_mat", itu_type=material, thickness=0.08)
        mover = box(name, size, [4.0, 3.5, size[2] / 2], radio)
    return scene, mover


def generate(args):
    # Importing the original experiment reuses its OBJ writer and selects the
    # supported Mitsuba backend before importing the Sionna RT API.
    from simulation.robot_testing import sionna_robot_experiment as rt

    n = args.phase_seconds * FS
    total = 5 * n
    rng = np.random.default_rng(args.seed)
    trajectory_rng = np.random.default_rng(args.seed) if args.vary_trajectories else None
    phases = (0, 1, 2, 1, 0)
    phase_angles = (0.3, 1.4, 2.7)
    state = np.repeat(phases, n)
    human_xy = np.zeros((total, 2), dtype=np.float32)
    robot_xy = np.zeros_like(human_xy)
    csi = np.empty((total, 2, SUBCARRIERS), dtype=np.float32)
    solver = rt.PathSolver(deterministic=True)
    frequencies = rt.subcarrier_frequencies(SUBCARRIERS, SPACING_HZ)

    def trace(scene, steps):
        paths = solver(scene=scene, max_depth=3, samples_per_src=args.rays,
                       los=True, specular_reflection=True, diffuse_reflection=False,
                       refraction=True, seed=args.seed)
        cfr = paths.cfr(frequencies=frequencies, sampling_frequency=FS,
                        num_time_steps=steps, out_type="numpy")
        return np.abs(cfr[0, :, 0, 0]).transpose(1, 0, 2)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    start = perf_counter()
    with TemporaryDirectory(prefix="binary_rt_", dir=args.out.parent) as mesh_dir:
        mesh_dir = Path(mesh_dir)
        empty_scene, _ = build_scene(mesh_dir, 0, rt)
        empty = trace(empty_scene, 1)[0]
        for phase, actor in enumerate(phases):
            offset = phase * n
            if actor == 0:
                csi[offset:offset + n] = empty
            else:
                scene, mover = build_scene(mesh_dir, actor, rt)
                xy, velocity = trajectory(args.phase_seconds, actor, phase_angles[phase - 1], trajectory_rng)
                (human_xy if actor == 1 else robot_xy)[offset:offset + n] = xy
                height = 0.86 if actor == 1 else 0.185
                for sample in range(0, n, args.segment_packets):
                    stop = min(sample + args.segment_packets, n)
                    mover.position = [*xy[sample].tolist(), height]
                    mover.velocity = [*velocity[sample].tolist(), 0.0]
                    csi[offset + sample:offset + stop] = trace(scene, stop - sample)
            print(f"Ray-traced {phase + 1}/5 phases in {perf_counter() - start:.1f}s", flush=True)

    # Add comparable receiver noise across all states. No synthetic robot
    # motor signature is applied; the detector sees the ray-traced movement.
    csi += rng.standard_normal(csi.shape, dtype=np.float32) * (args.noise * empty.mean())
    np.abs(csi, out=csi)
    if not np.isfinite(csi).all() or not csi.any():
        raise RuntimeError("Sionna RT produced an invalid CSI recording")
    np.savez_compressed(
        args.out, csi_stream=csi, session_t=np.zeros(total, dtype=np.int16),
        present_t=state == 1, robot_present_t=state == 2,
        xy_t=human_xy, robot_xy_t=robot_xy, tx=TX, rx=RX, room=ROOM, fs=FS,
        calibration_packets=args.calibration_seconds * FS,
        partition_xy=PARTITION[:2], partition_size=PARTITION_SIZE[:2],
        seed=args.seed, segment_packets=args.segment_packets,
        samples_per_src=args.rays, relative_noise=args.noise,
        varied_trajectories=args.vary_trajectories,
    )
    print(f"Saved {args.out} | {total} packets | {perf_counter() - start:.1f}s", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--phase-seconds", type=int, default=16, help="duration of each timeline block")
    parser.add_argument("--calibration-seconds", type=int, default=8, help="initial empty packets reserved for calibration")
    parser.add_argument("--segment-packets", type=int, default=50, help="packet interval between path solver updates")
    parser.add_argument("--rays", type=int, default=50000, help="Sionna samples per transmitter")
    parser.add_argument("--noise", type=float, default=0.02, help="receiver noise relative to mean empty-room amplitude")
    parser.add_argument("--seed", type=int, default=41)
    parser.add_argument("--vary-trajectories", action="store_true",
                        help="use seeded, distinct mover paths for independent development recordings")
    args = parser.parse_args()
    if not 4 <= args.calibration_seconds < args.phase_seconds:
        parser.error("Calibration must span at least four seconds and end within the first empty phase")
    if args.segment_packets < 1 or args.rays < 1 or args.noise < 0 or not np.isfinite(args.noise):
        parser.error("Use positive segment and ray counts and finite, nonnegative noise")
    generate(args)


if __name__ == "__main__":
    main()
