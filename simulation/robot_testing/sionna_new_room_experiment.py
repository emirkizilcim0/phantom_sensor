"""Generate CSI recordings of Sionna RT rooms B and C for cross-room tests.

Room B differs from the robot test room (room A, 10.5 x 7.5 m) in every way the models
could have memorised:

* size 7.0 x 9.0 x 2.6 m, brick outer walls instead of plasterboard,
* a concrete partition in another place and a metal cabinet,
* the link runs diagonally: Tx at (0.8, 8.2) 1.0 m high, Rx at (6.3, 0.8) 1.6 m high.

Two kinds of recording, each 5 blocks of ``--phase-seconds`` (16 s by default):

* ``--timeline test``   empty -> human -> robot -> human + robot -> empty
* ``--timeline survey`` empty -> human -> robot -> human -> empty
  (the calibration recordings the room models are fitted on; same layout as
  datasets/robot_test/transfer_development, so the existing trainers read them)

The first ``--calibration-seconds`` of every recording are empty and serve as the
empty-room reference. Commands (Sionna must be installed; about the same time as the
earlier robot recordings):

    python -m simulation.robot_testing.sionna_new_room_experiment --timeline test --seed 251 --out datasets/robot_test/new_room/test_seed_251.npz
    python -m simulation.robot_testing.sionna_new_room_experiment --timeline survey --seed 201 --out datasets/robot_test/new_room/survey_seed_201.npz
    (repeat the survey line for seeds 203, 207, 209 and 211)

Room C is reserved for evaluating models trained on other rooms. Its single-actor
timeline visits empty, human, robot, human and empty for 16 seconds each.

    python -m simulation.robot_testing.sionna_new_room_experiment --room c --timeline single --seed 317 --out datasets/robot_test/room_c/test_seed_317.npz

Procedural source rooms (size, walls, Tx/Rx, obstacles and routes drawn from --layout-seed)
use the ``train`` timeline: empty, human, robot, human, human + robot, robot, empty.

    python -m simulation.robot_testing.sionna_new_room_experiment --room random --layout-seed 1 --timeline train --seed 1001 --out datasets/robot_test/random_rooms/layout_01_seed_1001.npz
    python -m simulation.generate_room_suite      (renders the whole source and held-out suite)

Calibration captures (no test labels are used to make them):

* ``--timeline robot_survey``: 8 s empty, then the robot alone drives four loops covering the room
  (the LiDAR mapping run) - used by models/robot_survey_calibration.py.
* ``--timeline human_walk``: 8 s empty, then one person walks four loops (positions stand in for
  LiDAR leg tracks) - tested for localizer calibration and rejected (no gain).

Every recording stores ``csi_links`` [T, K, 52] for all ``--receivers`` (default 4) and ``rx_list``.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass, replace
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np


ROOM = np.array([7.0, 9.0, 2.6])
TX = np.array([0.8, 8.2, 1.0])
RX = np.array([6.3, 0.8, 1.6])
# (name, ITU material, centre xyz, size xyz)
OBSTACLES = (
    ("partition", "concrete", (1.5, 5.2, 1.0), (1.8, 0.2, 2.0)),
    ("cabinet", "metal", (5.9, 6.6, 0.95), (0.6, 1.2, 1.9)),
)
FS = 100
CARRIER_HZ = 2.4e9
SUBCARRIERS = 52
SPACING_HZ = 312.5e3
HUMAN = ("human", "wood", (0.45, 0.24, 1.72), 0.86)
ROBOT = ("robot", "metal", (0.55, 0.36, 0.37), 0.185)
# Routes (ellipse centre, radii, period in s), all clear of the walls, partition and cabinet.
ROUTES = {
    "human_a": ((3.6, 3.2), (1.9, 1.5), 15.0),
    "human_b": ((4.0, 6.5), (1.1, 1.0), 11.0),
    "robot": ((4.5, 2.6), (1.5, 1.1), 10.0),
}
TIMELINES = {
    # per block: (human route or None, robot route or None)
    "test": ((None, None), ("human_a", None), (None, "robot"), ("human_b", "robot"), (None, None)),
    "survey": ((None, None), ("human_a", None), (None, "robot"), ("human_b", None), (None, None)),
}
TIMELINES["single"] = TIMELINES["survey"]
# Source-room training recordings: every state, including human + robot, and two robot runs.
TIMELINES["train"] = ((None, None), ("human_a", None), (None, "robot"), ("human_b", None),
                      ("human_a", "robot"), (None, "robot"), (None, None))
# Setup drive: the robot alone covers the room (as during LiDAR mapping) after 8 s of empty room.
# Used for robot-survey calibration; never contains a person.
TIMELINES["robot_survey"] = ((None, None), (None, "survey_0"), (None, "survey_1"), (None, "survey_2"),
                             (None, "survey_3"))
# Setup walk: one person walks four loops while the robot (parked) tracks them with LiDAR.
# Used for human-walk calibration of the localizer; the positions stand in for LiDAR tracks.
TIMELINES["human_walk"] = ((None, None), ("walk_0", None), ("walk_1", None), ("walk_2", None), ("walk_3", None))
WALL_MATERIALS = ("plasterboard", "brick", "concrete", "wood", "chipboard")
OBSTACLE_MATERIALS = ("concrete", "metal", "wood", "plasterboard", "glass", "chipboard")


@dataclass(frozen=True)
class Room:
    size: np.ndarray
    tx: np.ndarray
    rx: np.ndarray
    wall_material: str
    obstacles: tuple
    routes: dict
    extra_rx: tuple = ()      # additional ESP32 receivers (x, y, z); Rx 0 is ``rx``


ROOM_B = Room(ROOM, TX, RX, "brick", OBSTACLES, ROUTES,
              ((0.5, 1.5, 1.2), (6.6, 7.6, 1.3), (3.4, 8.7, 1.0)))
ROOM_C = Room(
    np.array([9.0, 6.5, 3.1]), np.array([4.4, 0.55, 1.35]), np.array([4.8, 5.95, 0.9]),
    "concrete",
    (("partition", "plasterboard", (1.2, 4.5, 1.1), (1.6, 0.18, 2.2)),
     ("shelf", "wood", (8.4, 1.3, 0.7), (0.55, 1.8, 1.4))),
    {"human_a": ((4.1, 2.2), (2.1, 1.05), 14.0),
     "human_b": ((5.4, 4.3), (2.15, 1.05), 17.0),
     "robot": ((4.7, 3.2), (1.95, 1.15), 12.0)},
    ((0.5, 1.0, 1.2), (8.6, 4.6, 1.3), (0.5, 5.7, 1.0)),
)
ROOMS = {"b": ROOM_B, "c": ROOM_C}


def random_room(layout_seed):
    """Procedural room: size, wall material, Tx/Rx placement, obstacles and routes all vary.

    Routes are rejection-sampled so the seeded perturbation in ``route`` (centre +-0.25 m)
    still keeps movers clear of walls, obstacles and the radios.
    """
    rng = np.random.default_rng(10_000 + layout_seed)
    for _ in range(500):
        size = np.array([rng.uniform(5.0, 11.0), rng.uniform(5.0, 10.0), rng.uniform(2.5, 3.2)])
        w, d = size[:2]

        def wall_point():
            side = rng.integers(4)
            inset = rng.uniform(0.3, 0.7)
            along = rng.uniform(0.15, 0.85)
            return np.array([(inset, along * d), (w - inset, along * d),
                             (along * w, inset), (along * w, d - inset)][side])

        tx_xy, rx_xy = wall_point(), wall_point()
        if np.linalg.norm(tx_xy - rx_xy) < 0.45 * np.hypot(w, d):
            continue
        tx = np.r_[tx_xy, rng.uniform(0.8, 1.8)]
        rx = np.r_[rx_xy, rng.uniform(0.8, 1.8)]
        obstacles = []
        for k in range(rng.integers(0, 4)):
            footprint = rng.uniform([0.2, 0.2], [2.0, 1.2])
            if rng.random() < 0.5:
                footprint = footprint[::-1]
            height = rng.uniform(0.8, min(2.2, size[2] - 0.2))
            centre = rng.uniform(footprint / 2 + 0.3, size[:2] - footprint / 2 - 0.3)
            gap = np.maximum(np.abs(np.stack([tx_xy, rx_xy]) - centre) - footprint / 2, 0)
            if np.linalg.norm(gap, axis=1).min() < 0.8:
                continue
            obstacles.append((f"obstacle_{k}", str(rng.choice(OBSTACLE_MATERIALS)),
                              (*centre, height / 2), (*footprint, height)))

        def clear(center, radii):
            angle = np.linspace(0, 2 * np.pi, 72, endpoint=False)
            pts = center + np.column_stack((np.cos(angle), np.sin(angle))) * radii
            if np.any(pts < 0.75) or np.any(pts > size[:2] - 0.75):
                return False
            for _, _, c, s in obstacles:
                gap = np.maximum(np.abs(pts - np.asarray(c[:2])) - np.asarray(s[:2]) / 2, 0)
                if np.linalg.norm(gap, axis=1).min() < 0.75:
                    return False
            return np.linalg.norm(pts[:, None] - np.stack([tx_xy, rx_xy])[None], axis=2).min() >= 0.9

        routes = {}
        for name, low, high, period in (("human_a", 0.8, 2.3, (11, 17)), ("human_b", 0.8, 2.3, (10, 17)),
                                        ("robot", 0.7, 2.0, (9, 14))):
            for _ in range(400):
                radii = rng.uniform(low, high, 2)
                center = rng.uniform(radii + 0.75, size[:2] - radii - 0.75) if np.all(size[:2] > 2 * radii + 1.5) else None
                if center is not None and clear(center, radii):
                    routes[name] = (tuple(center), tuple(radii), float(rng.uniform(*period)))
                    break
        if len(routes) == 3:
            return Room(size, tx, rx, str(rng.choice(WALL_MATERIALS)), tuple(obstacles), routes)
    raise RuntimeError(f"Could not place a valid random layout for seed {layout_seed}")


def extra_receivers(room, layout_seed, count=3):
    """Extra wall-mounted receivers for a procedural room, drawn from their own seed so the
    layout, Tx/Rx 0 and routes stay exactly as in single-receiver recordings."""
    rng = np.random.default_rng(20_000 + layout_seed)
    w, d = room.size[:2]
    anchors = [room.tx[:2], room.rx[:2]]
    angle = np.linspace(0, 2 * np.pi, 72, endpoint=False)
    route_pts = np.vstack([np.asarray(c) + np.column_stack((np.cos(angle), np.sin(angle))) * np.asarray(r)
                           for c, r, _ in room.routes.values()])
    chosen = []
    for _ in range(4000):
        if len(chosen) == count:
            break
        side, inset, along = rng.integers(4), rng.uniform(0.3, 0.7), rng.uniform(0.1, 0.9)
        xy = np.array([(inset, along * d), (w - inset, along * d), (along * w, inset), (along * w, d - inset)][side])
        if min(np.linalg.norm(xy - a) for a in anchors) < 2.2:
            continue
        if np.linalg.norm(route_pts - xy, axis=1).min() < 1.0:
            continue
        if any(np.linalg.norm(np.maximum(np.abs(xy - np.asarray(c[:2])) - np.asarray(s_[:2]) / 2, 0)) < 0.6
               for _, _, c, s_ in room.obstacles):
            continue
        anchors.append(xy)
        chosen.append((float(xy[0]), float(xy[1]), float(rng.uniform(0.8, 1.8))))
    return tuple(chosen)


def route_is_clear(room, center, radii, margin=0.75, anchor_gap=0.9):
    """True when an elliptical route stays ``margin`` from walls/obstacles and ``anchor_gap`` from radios."""
    angle = np.linspace(0, 2 * np.pi, 72, endpoint=False)
    pts = np.asarray(center) + np.column_stack((np.cos(angle), np.sin(angle))) * np.asarray(radii)
    if np.any(pts < margin) or np.any(pts > room.size[:2] - margin):
        return False
    for _, _, c, s_ in room.obstacles:
        gap = np.maximum(np.abs(pts - np.asarray(c[:2])) - np.asarray(s_[:2]) / 2, 0)
        if np.linalg.norm(gap, axis=1).min() < margin:
            return False
    radios = np.vstack([room.tx[:2], room.rx[:2], *[np.asarray(r)[:2] for r in room.extra_rx]])
    return np.linalg.norm(pts[:, None] - radios[None], axis=2).min() >= anchor_gap


def survey_routes(room, seed, count=4):
    """Robot setup-drive loops, one per quadrant of the floor where possible, from their own seed."""
    rng = np.random.default_rng(30_000 + seed)
    w, d = room.size[:2]
    quadrants = [((0, 0), (w / 2, d / 2)), ((w / 2, 0), (w, d / 2)), ((0, d / 2), (w / 2, d)), ((w / 2, d / 2), (w, d))]
    routes = {}
    for k in range(count):
        low, high = quadrants[k % 4]
        for attempt in range(2000):
            radii = rng.uniform(0.5, 1.6, 2)
            box_low, box_high = (low, high) if attempt < 1500 else ((0, 0), (w, d))
            span_low = np.maximum(np.asarray(box_low) + radii * 0.3, radii + 0.75)
            span_high = np.minimum(np.asarray(box_high) - radii * 0.3, room.size[:2] - radii - 0.75)
            if np.any(span_low >= span_high):
                continue
            center = rng.uniform(span_low, span_high)
            if route_is_clear(room, center, radii):
                routes[f"survey_{k}"] = (tuple(center), tuple(radii), float(rng.uniform(9, 14)))
                break
        else:
            raise RuntimeError(f"Could not place survey loop {k}")
    return routes


def get_room(name, layout_seed=None):
    if name == "random":
        if layout_seed is None:
            raise ValueError("--room random requires --layout-seed")
        room = random_room(layout_seed)
        return replace(room, extra_rx=extra_receivers(room, layout_seed))
    return ROOMS[name]


def receivers(room, count):
    return np.vstack([room.rx, *[np.asarray(r, float) for r in room.extra_rx]])[:count]


def route(name, seconds, rng=None, room=ROOM_B):
    """Smooth elliptical track and velocity; seeded runs perturb centre, size, speed and start."""
    center, radii, period = room.routes[name]
    center, radii = np.asarray(center, float), np.asarray(radii, float)
    phase = {"human_a": 0.3, "human_b": 1.4, "robot": 2.7}.get(name, 0.9)
    if rng is not None:
        center = center + rng.uniform(-0.25, 0.25, 2)
        radii = radii * rng.uniform(0.85, 1.0, 2)
        period *= rng.uniform(0.85, 1.2)
        phase = rng.uniform(0, 2 * np.pi)
    t = np.arange(seconds * FS) / FS
    angle = 2 * np.pi / period * t + phase
    xy = center + np.column_stack((np.cos(angle), np.sin(angle))) * radii
    velocity = 2 * np.pi / period * np.column_stack((-np.sin(angle), np.cos(angle))) * radii
    return xy, velocity


def build_scene(mesh_dir, rt, human=False, robot=False, room=ROOM_B, n_rx=1):
    scene = rt.load_scene()
    scene.frequency = CARRIER_HZ
    walls = rt.ITURadioMaterial(name="wall_mat", itu_type=room.wall_material, thickness=0.2)
    floor = rt.ITURadioMaterial(name="floor_mat", itu_type="concrete", thickness=0.2)
    width, depth, height = room.size

    def box(name, size, position, material):
        mesh = rt.write_box_obj(mesh_dir / f"{name}.obj", size)
        obj = rt.SceneObject(fname=mesh, name=name, radio_material=material,
                             position=[float(value) for value in position])
        scene.add(obj)
        return obj

    box("floor", (width, depth, 0.1), (width / 2, depth / 2, -0.05), floor)
    box("west", (0.1, depth, height), (0, depth / 2, height / 2), walls)
    box("east", (0.1, depth, height), (width, depth / 2, height / 2), walls)
    box("south", (width, 0.1, height), (width / 2, 0, height / 2), walls)
    box("north", (width, 0.1, height), (width / 2, depth, height / 2), walls)
    for name, material, centre, size in room.obstacles:
        box(name, size, centre, rt.ITURadioMaterial(name=f"{name}_mat", itu_type=material, thickness=0.1))
    scene.tx_array = rt.PlanarArray(num_rows=1, num_cols=1, pattern="iso", polarization="V")
    scene.rx_array = rt.PlanarArray(num_rows=1, num_cols=2, horizontal_spacing=0.0625,
                                    pattern="iso", polarization="V")
    tx = rt.Transmitter(name="tx", position=room.tx.tolist())
    scene.add(tx)
    for k, position in enumerate(receivers(room, n_rx)):
        scene.add(rt.Receiver(name="rx" if k == 0 else f"rx{k}", position=position.tolist()))
    tx.look_at(room.rx.tolist())
    movers = {}
    for wanted, (name, material, size, z) in ((human, HUMAN), (robot, ROBOT)):
        if wanted:
            radio = rt.ITURadioMaterial(name=f"{name}_mat", itu_type=material, thickness=0.08)
            movers[name] = (box(name, size, (3.5, 4.5, z), radio), z)
    return scene, movers


def generate(args):
    # The original experiment module selects the Mitsuba backend and exposes the Sionna API.
    from simulation.robot_testing import sionna_robot_experiment as rt

    blocks = TIMELINES[args.timeline]
    room = get_room(args.room, args.layout_seed)
    room_name = f"random_{args.layout_seed}" if args.room == "random" else f"room_{args.room}"
    if args.timeline == "robot_survey":
        room = replace(room, routes={**room.routes, **survey_routes(room, args.seed)})
    elif args.timeline == "human_walk":
        walks = {name.replace("survey", "walk"): r for name, r in survey_routes(room, args.seed).items()}
        room = replace(room, routes={**room.routes, **walks})
    n = args.phase_seconds * FS
    total = len(blocks) * n
    rng = np.random.default_rng(args.seed)
    route_rng = np.random.default_rng(args.seed) if args.vary_trajectories else None
    human_t = np.zeros(total, dtype=bool)
    robot_t = np.zeros(total, dtype=bool)
    human_xy = np.zeros((total, 2), dtype=np.float32)
    robot_xy = np.zeros_like(human_xy)
    n_rx = len(receivers(room, args.receivers))
    csi = np.empty((total, n_rx, 2, SUBCARRIERS), dtype=np.float32)   # [time, receiver, antenna, subcarrier]
    solver = rt.PathSolver(deterministic=True)
    frequencies = rt.subcarrier_frequencies(SUBCARRIERS, SPACING_HZ)

    def trace(scene, steps):
        paths = solver(scene=scene, max_depth=3, samples_per_src=args.rays,
                       los=True, specular_reflection=True, diffuse_reflection=False,
                       refraction=True, seed=args.seed)
        cfr = paths.cfr(frequencies=frequencies, sampling_frequency=FS,
                        num_time_steps=steps, out_type="numpy")
        # cfr: [rx, rx_ant, tx, tx_ant, time, subcarrier] -> [time, rx, rx_ant, subcarrier]
        return np.abs(cfr[:, :, 0, 0]).transpose(2, 0, 1, 3)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    start = perf_counter()
    with TemporaryDirectory(prefix=f"room_{args.room}_rt_", dir=args.out.parent) as mesh_dir:
        mesh_dir = Path(mesh_dir)
        empty_scene, _ = build_scene(mesh_dir, rt, room=room, n_rx=n_rx)
        empty = trace(empty_scene, 1)[0]
        for index, (human_route, robot_route) in enumerate(blocks):
            span = slice(index * n, (index + 1) * n)
            if human_route is None and robot_route is None:
                csi[span] = empty
            else:
                scene, movers = build_scene(mesh_dir, rt, human_route is not None, robot_route is not None, room,
                                            n_rx)
                tracks = {}
                if human_route is not None:
                    tracks["human"] = route(human_route, args.phase_seconds, route_rng, room)
                    human_t[span], human_xy[span] = True, tracks["human"][0]
                if robot_route is not None:
                    tracks["robot"] = route(robot_route, args.phase_seconds, route_rng, room)
                    robot_t[span], robot_xy[span] = True, tracks["robot"][0]
                for sample in range(0, n, args.segment_packets):
                    stop = min(sample + args.segment_packets, n)
                    for name, (xy, velocity) in tracks.items():
                        mover, z = movers[name]
                        mover.position = [*xy[sample].tolist(), z]
                        mover.velocity = [*velocity[sample].tolist(), 0.0]
                    csi[span.start + sample:span.start + stop] = trace(scene, stop - sample)
            print(f"Ray-traced {index + 1}/{len(blocks)} blocks in {perf_counter() - start:.1f}s", flush=True)

    # Same receiver noise model as the room-A recordings; no synthetic motor signature.
    csi += rng.standard_normal(csi.shape, dtype=np.float32) * (args.noise * empty.mean(axis=(1, 2), keepdims=True))
    np.abs(csi, out=csi)
    if not np.isfinite(csi).all() or not csi.any():
        raise RuntimeError("Sionna RT produced an invalid CSI recording")
    np.savez_compressed(
        # csi_stream keeps the original single-link layout (Rx 0, both antennas) for older tools;
        # csi_links holds antenna 0 of every receiver, rx_list their positions.
        args.out, csi_stream=csi[:, 0], csi_links=csi[:, :, 0], rx_list=receivers(room, n_rx),
        session_t=np.zeros(total, dtype=np.int16),
        present_t=human_t, robot_present_t=robot_t, xy_t=human_xy, robot_xy_t=robot_xy,
        tx=room.tx, rx=room.rx, room=room.size, fs=FS, calibration_packets=args.calibration_seconds * FS,
        obstacle_xy=np.array([o[2][:2] for o in room.obstacles], dtype=float).reshape(-1, 2),
        obstacle_size=np.array([o[3][:2] for o in room.obstacles], dtype=float).reshape(-1, 2),
        timeline=args.timeline, room_name=room_name, seed=args.seed,
        wall_material=room.wall_material, layout_seed=-1 if args.layout_seed is None else args.layout_seed,
        segment_packets=args.segment_packets, samples_per_src=args.rays,
        relative_noise=args.noise, varied_trajectories=args.vary_trajectories,
    )
    print(f"Saved {args.out} | {total} packets | {perf_counter() - start:.1f}s", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--room", choices=(*ROOMS, "random"), default="b")
    parser.add_argument("--layout-seed", type=int, help="procedural layout for --room random")
    parser.add_argument("--timeline", choices=tuple(TIMELINES), default="test")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=251)
    parser.add_argument("--phase-seconds", type=int, default=16)
    parser.add_argument("--calibration-seconds", type=int, default=8)
    parser.add_argument("--segment-packets", type=int, default=50, help="packets between path solver updates")
    parser.add_argument("--rays", type=int, default=50000, help="Sionna samples per transmitter")
    parser.add_argument("--noise", type=float, default=0.02, help="receiver noise relative to the empty amplitude")
    parser.add_argument("--receivers", type=int, default=4,
                        help="ESP32 receivers to simulate (Rx 0 plus up to 3 extra wall-mounted ones)")
    routes = parser.add_mutually_exclusive_group()
    routes.add_argument("--vary-trajectories", dest="vary_trajectories", action="store_true",
                        help="perturb the routes using the recording seed (default)")
    routes.add_argument("--fixed-routes", dest="vary_trajectories", action="store_false",
                        help="use the nominal routes instead of seeded, perturbed ones")
    parser.set_defaults(vary_trajectories=True)
    args = parser.parse_args()
    if not 4 <= args.calibration_seconds < args.phase_seconds:
        parser.error("Calibration must span at least four seconds and end within the first empty block")
    if args.segment_packets < 1 or args.rays < 1 or args.noise < 0 or not np.isfinite(args.noise):
        parser.error("Use positive segment and ray counts and finite, nonnegative noise")
    if args.room == "random" and args.layout_seed is None:
        parser.error("--room random requires --layout-seed")
    generate(args)


if __name__ == "__main__":
    main()
