"""Opt-in adapter for a fresh v6_geometry_audit.Scene6 diagnostic scene only."""
from pathlib import Path
from dataclasses import asdict
import hashlib
import json

import numpy as np

from .phantom import Breath, VERSION, export


def cache_key(spec, base_xy, shift, breath, *, scene_sha256, solver, tx, rx,
              seed, start, count):
    """For future cache writers. Supply scene digest and full solver/version config."""
    if not scene_sha256 or not solver:
        raise ValueError("Missing scene or solver identity")
    code = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in
            [Path(__file__), Path(__file__).with_name("phantom.py")]}
    fields = dict(body=spec, code=code, scene=scene_sha256, solver=solver,
                  tx=list(tx), rx=list(rx), seed=int(seed), start=int(start), count=int(count),
                  base=list(base_xy), breath=asdict(breath) if breath else None)
    digest = hashlib.sha256(json.dumps(fields, sort_keys=True, allow_nan=False).encode())
    digest.update(np.asarray(shift, dtype="<f8").tobytes())
    return digest.hexdigest()


def mission_boxes(walls, furniture):
    """World-space bounds for the room's original occupied boxes."""
    rows = []
    for group, height in ((walls, 2.8), (furniture, .8)):
        for centre, size in group:
            half = np.asarray(size, float)/2
            rows.append([np.r_[centre-half, 0.], np.r_[centre+half, height]])
    return np.asarray(rows, dtype=float).reshape(-1, 2, 3)


def check_clearance(spec, base_xy, shift, boxes, breath=None, segments=()):
    """Conservative swept bounds over the entire mission, including between packets."""
    track = np.asarray(shift, float)
    boxes = np.asarray(boxes, float)
    if (np.shape(base_xy) != (2,) or track.ndim != 2 or track.shape[1] != 2 or
            len(track) < 2 or boxes.ndim != 3 or boxes.shape[1:] != (2,3) or
            not all(np.isfinite(a).all() for a in (base_xy, track, boxes)) or
            np.any(boxes[:,0] > boxes[:,1])):
        raise ValueError("Invalid mission bounds")
    track = track + base_xy
    sweep = np.array([np.r_[track.min(0), 0.], np.r_[track.max(0), 0.]])
    for p in spec["parts"]:
        bounds = sweep + p["bounds_m"]
        if breath and p["name"] in ("thorax", "abdomen"):
            breath.offset(0., spec["yaw_deg"], p["name"])  # validate ranges
            excursion = breath.excursion_m if p["name"] == "thorax" else breath.abdomen_m
            bounds[:,:2] += np.array([[-1.], [1.]]) * excursion * .5 * (1+breath.drift)
        hit = ((bounds[1] >= boxes[:,0]) & (bounds[0] <= boxes[:,1])).all(axis=1)
        if hit.any():
            raise ValueError(f"Possible collision of {p['name']} with box {hit.argmax()}")
        # Centre-line simplification can leave the raster near corners.
        middle = bounds[:,:2].mean(0)
        half = (bounds[1,:2]-bounds[0,:2])/2
        for i,(a,b,_) in enumerate(segments):
            a,b = np.asarray(a),np.asarray(b)
            span = (b-a)/2
            delta = middle - (a+b)/2
            normal = np.array([-span[1],span[0]])
            if (np.abs(delta) <= half+np.abs(span)).all() and abs(delta@normal) <= half@np.abs(normal):
                raise ValueError(f"Possible collision of {p['name']} with wall segment {i}")


def segment_motion(spec, base_xy, shift, k, steps, breath):
    """Linear motion over one trace. shift is absolute mission sway, excluding respiration."""
    if k < 0 or steps <= 0 or k + steps >= len(shift):
        raise ValueError("Need a position at both segment endpoints")
    xy = np.asarray(base_xy, float) + np.asarray(shift, float)[[k, k + steps]]
    if xy.shape != (2, 2) or not np.isfinite(xy).all():
        raise ValueError("Expected two finite (x,y) positions")
    if breath is not None and spec["kind"] != "segmented":
        raise ValueError("Only the segmented body supports regional breathing")
    for part in spec["parts"]:
        xyz = np.column_stack([xy, np.zeros(2)]) + part["centre_m"]
        if part["name"] in ("thorax", "abdomen") and breath is not None:
            xyz += [breath.offset(t/100, spec["yaw_deg"], part["name"]) for t in (k, k+steps)]
        yield xyz[0], (xyz[1] - xyz[0]) * (100 / steps)


class DiagnosticBody:
    """Replace E in a disposable Scene6. Never pass a production or running scene.

    Use a separate instance per body, yaw and empty control. No file caches.
    The caller selects the solver settings, including global diffraction.
    """
    def __init__(self, scene6, folder, kind, yaw_deg=0.):
        from sionna.rt import RadioMaterial
        if len(scene6.parts) != 1 or scene6.cfg.get("body", "box") != "box":
            raise ValueError("Start with an unmodified single-box Scene6")
        if scene6.cfg.get("scatter", 0) or scene6.cfg.get("geometry") != "centreline":
            raise ValueError("Use centreline walls and no diffuse scattering")
        self.base = scene6
        self.objects = []
        self.spec = dict(version=VERSION, kind="empty", parts=[]) if kind == "empty" else export(folder, kind, yaw_deg)
        from simulation.s3dis_robot_mission import scene_boxes
        from simulation.robot_testing.v6_geometry_audit import centreline_walls
        self.boxes = mission_boxes(*scene_boxes(scene6.win))
        self.segments = centreline_walls(scene6.win)
        old = scene6.parts[0][0]
        for p in self.spec["parts"]:
            name = "candidate_" + p["name"]
            mat = RadioMaterial(name=name + "_mat",
                                relative_permittivity=self.spec["relative_permittivity"],
                                conductivity=self.spec["conductivity_S_m"], thickness=p["slab_m"])
            obj = scene6.rt.SceneObject(fname=str((Path(folder)/(p["name"]+".obj")).resolve()),
                                        name=name, radio_material=mat, position=p["centre_m"])
            self.objects.append(obj)
        scene6.scene.edit(remove=[old], add=self.objects or None)
        if old.name in scene6.scene.objects:
            raise RuntimeError("Original human object still present")
        scene6.parts = []  # This adapter owns motion. Do not also call Scene6.observe.
        scene6.human_ids = {int(obj.object_id) for obj in self.objects}
        if len(scene6.human_ids) != len(self.objects):
            raise RuntimeError("Object IDs were not preserved")
        for obj, p in zip(self.objects, self.spec["parts"]):
            centre = np.asarray(obj.position).reshape(-1)
            if not np.allclose(centre, p["centre_m"], atol=1e-5, rtol=0):
                raise RuntimeError(f"Placement mismatch for {p['name']}")

    def observe(self, xy, shift, seed, k0, n, breath: Breath | None = None):
        """Return CFR, valid-path counts and body-touch counts for one listening stop.

        xy is the world-space floor anchor. For rigid comparisons use the same
        E1 motion track for all meshes and breath=None. For regional motion tests
        use zero shift and a Breath. Never stack two breathing motions.
        """
        if n <= 0 or k0 < 0 or len(shift) < k0+n+1:
            raise ValueError("Supply a continuous 100 Hz track plus its endpoint")
        if self.spec["kind"] != "segmented" and breath is not None:
            raise ValueError("Only the segmented body supports chest motion")
        check_clearance(self.spec, xy, shift, self.boxes, breath, self.segments)
        seg = int(self.base.cfg["seg"])
        if not 1 <= seg <= 10:
            raise ValueError("Use at most 10 packets per trace")
        frames, valid, touches = [], [], []
        for j in range(0, n, seg):
            steps = min(seg, n-j)
            moves = segment_motion(self.spec, xy, shift, k0+j, steps, breath)
            for obj, (pos, vel) in zip(self.objects, moves, strict=True):
                obj.position = pos.tolist()
                obj.velocity = vel.tolist()
            h, count, hit = self.base.trace(steps, seed)
            if h.shape != (steps, 52) or not np.isfinite(h).all():
                raise ValueError("Invalid channel response")
            frames.append(h)
            valid.append(count)
            touches.append(hit)
        return np.concatenate(frames), valid, touches
