"""Standing, source-independent mesh candidates for the Phantom Sensor radio simulator.

Metres, +Z up, origin between the feet. At yaw zero the chest faces +Y.
All dimensions are simulation assumptions. See README.md for limitations.
"""
from dataclasses import dataclass
from pathlib import Path
import hashlib
import json
import math

import numpy as np

VERSION = "body-v2"
LIFT = .002
EPS_R, SIGMA = 52.7, 1.74  # match the project's G control


@dataclass(frozen=True)
class Part:
    name: str
    vertices: np.ndarray
    faces: np.ndarray
    slab_m: float

    @property
    def centre(self):
        return (self.vertices.min(0) + self.vertices.max(0)) / 2

    def write_obj(self, path, centered=False):
        # SceneObject.position uses AABB centres. OBJ for the adapter is
        # centred per object. The display OBJ uses the common ground frame.
        with Path(path).open("x", encoding="ascii") as out:
            out.write(f"o {self.name}\n")
            for x, y, z in self.vertices - (self.centre if centered else 0):
                out.write(f"v {x:.9f} {y:.9f} {z:.9f}\n")
            for a, b, c in self.faces + 1:
                out.write(f"f {a} {b} {c}\n")


def _strip(n, levels, closed):
    """Join successive horizontal rings or pairs of silhouette points."""
    faces = []
    for i in range(levels - 1):
        for j in range(n if closed else 1):
            a, b = i * n + j, i * n + (j + 1) % n
            faces.extend([(a, b, b + n), (a, b + n, a + n)])
    if closed:
        top = (levels - 1) * n
        for j in range(1, n - 1):
            faces.extend([(0, j + 1, j), (top, top + j, top + j + 1)])
    return np.asarray(faces, dtype=int)


def _solid(name, rings):
    # Each row specifies z, x, y, full width and full front-to-back depth.
    # Six faces keep edge counts low. Normalize both axes for exact spans.
    t = np.arange(6) * math.pi / 3
    u, v = np.cos(t), np.sin(t) / math.sin(math.pi / 3)
    pts = [[x + w * a / 2, y + d * b / 2, z]
           for z, x, y, w, d in rings for a, b in zip(u, v)]
    # Sionna applies a slab per face crossing. A central broadside ray
    # intersects the front and rear. This approximation is angle dependent.
    return Part(name, np.array(pts), _strip(6, len(rings), True),
                max(r[4] for r in rings) / 2)


def _segmented():
    yield _solid("head", [(1.485, 0, .013, .105, .130),
                          (1.55, 0, .012, .165, .202),
                          (1.645, 0, .002, .172, .206),
                          (1.705, 0, 0, .128, .158),
                          (1.72, 0, 0, .062, .074)])
    yield _solid("neck", [(1.414, 0, 0, .110, .116),
                          (1.491, 0, .004, .102, .110)])
    yield _solid("thorax", [(1.050, 0, 0, .266, .198),
                            (1.245, 0, 0, .320, .240),
                            (1.375, 0, 0, .334, .204),
                            (1.420, 0, 0, .165, .148)])
    yield _solid("abdomen", [(.777, 0, -.010, .294, .190),
                             (.88, 0, -.008, .312, .222),
                             (.99, 0, 0, .256, .194),
                             (1.056, 0, 0, .264, .196)])
    for sign, side in ((-1, "right"), (1, "left")):
        def limb(name, rings):
            return _solid(side + "_" + name,
                          [(z, sign * x, y, w, d) for z, x, y, w, d in rings])
        yield limb("upper_arm", [(1.04, .198, -.018, .076, .081),
                                 (1.30, .224, 0, .102, .117),
                                 (1.375, .197, 0, .096, .092)])
        yield limb("forearm", [(.759, .201, .055, .052, .054),
                               (.975, .199, .004, .080, .085),
                               (1.046, .198, -.018, .075, .080)])
        yield limb("hand", [(.604, .194, .065, .040, .058),
                            (.708, .197, .066, .052, .085),
                            (.765, .201, .055, .050, .053)])
        yield limb("thigh", [(.448, .100, .010, .100, .111),
                             (.730, .082, -.010, .152, .175),
                             (.783, .080, -.010, .148, .166)])
        yield limb("calf", [(.080, .106, 0, .073, .080),
                            (.321, .103, -.015, .108, .129),
                            (.454, .100, .010, .098, .110)])
        yield limb("foot", [(0, .106, .065, .094, .240),
                            (.050, .106, .065, .094, .240),
                            (.086, .106, 0, .074, .090)])


def _screen():
    # One connected sheet, no crossing plates, no internal seams.
    outline = [(0, .287), (.78, .316), (1.34, .468), (1.43, .155),
               (1.64, .172), (1.72, .100)]
    vertices = [[x, 0, z] for z, width in outline for x in (width/2, -width/2)]
    return Part("screen", np.array(vertices), _strip(2, len(outline), False), .24)


def _compact():
    # One watertight 20-vertex loft. No internal segment caps or slits.
    rings = [(0., .28, .18), (.80, .32, .21), (1.34, .46, .24),
             (1.45, .16, .15), (1.72, .16, .19)]
    pts = [[i*w/2, j*d/2, z] for z,w,d in rings
           for i,j in [(1,1),(-1,1),(-1,-1),(1,-1)]]
    return Part("compact", np.array(pts), _strip(4, len(rings), True), .12)


def make_body(kind="segmented", yaw_deg=0.0):
    """Fixed orientation per mission. Never orient toward the transmitter or receiver."""
    if kind not in ("screen", "segmented", "compact") or not math.isfinite(yaw_deg):
        raise ValueError("Choose screen, compact or segmented and a finite yaw")
    theta = math.radians(yaw_deg)
    c, s = math.cos(theta), math.sin(theta)
    rotation = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    parts = list(_segmented()) if kind == "segmented" else [(_screen if kind == "screen" else _compact)()]
    return [Part(p.name, p.vertices @ rotation.T + [0,0,LIFT], p.faces, p.slab_m) for p in parts]


@dataclass(frozen=True)
class Breath:
    """Peak-to-peak ventral travel in m. Phase is anchored to mission time."""
    excursion_m: float = .004
    hz: float = .25
    phase_rad: float = 0.
    abdomen_m: float = .005
    drift: float = 0.

    @classmethod
    def for_mission(cls, seed):
        """Reproducible assumptions for a separate motion ablation."""
        rng = np.random.default_rng(seed)
        return cls(excursion_m=rng.uniform(.0035, .006),
                   hz=rng.uniform(.215, .31), phase_rad=rng.uniform(0, 2*math.pi),
                   abdomen_m=rng.uniform(.004, .0075), drift=.05)

    def offset(self, time_s, yaw_deg, region="thorax"):
        if region not in ("thorax","abdomen"):
            raise ValueError("Unknown moving region")
        excursion = self.excursion_m if region == "thorax" else self.abdomen_m
        if not (0 <= excursion <= .010 and 0 < self.hz <= 1 and 0 <= self.drift <= .1 and
                math.isfinite(self.phase_rad)):
            raise ValueError("Invalid breathing parameters")
        theta = math.radians(yaw_deg)
        t = 2*math.pi*time_s
        phase = self.hz*t + self.phase_rad + self.drift*self.hz/.03*math.sin(.03*t)
        d = excursion * .5 * (1+self.drift*math.sin(.04*t)) * math.sin(phase)
        return d * np.array([-math.sin(theta), math.cos(theta), 0.])


def export(directory, kind, yaw_deg=0.):
    """Ground-frame merged OBJ for inspection, centred parts for the adapter."""
    folder = Path(directory)
    parts = make_body(kind, yaw_deg)
    folder.mkdir(parents=True, exist_ok=False)
    specs = []
    with (folder / "body.obj").open("x", encoding="ascii") as out:
        base = 1
        for part in parts:
            part.write_obj(folder / (part.name + ".obj"), centered=True)
            edges = {tuple(sorted((int(i),int(j)))) for f in part.faces for i,j in zip(f,np.roll(f,-1))}
            specs.append(dict(name=part.name, centre_m=part.centre.tolist(),
                              bounds_m=[part.vertices.min(0).tolist(), part.vertices.max(0).tolist()],
                              edges=len(edges),
                              sha256=hashlib.sha256((folder/(part.name+".obj")).read_bytes()).hexdigest(),
                              slab_m=part.slab_m, triangles=len(part.faces)))
            out.write(f"o {part.name}\n")
            for x, y, z in part.vertices:
                out.write(f"v {x:.9f} {y:.9f} {z:.9f}\n")
            for a, b, c in part.faces + base:
                out.write(f"f {a} {b} {c}\n")
            base += len(part.vertices)
    radius = max(np.linalg.norm(p.vertices[:, :2], axis=1).max() for p in parts)
    spec = dict(version=VERSION, kind=kind, yaw_deg=yaw_deg, dimensions="metres", parts=specs,
                mesh_sha256=hashlib.sha256((folder/"body.obj").read_bytes()).hexdigest(),
                floor_gap_m=LIFT, edges=sum(p["edges"] for p in specs),
                rest_envelope_radius_m=float(radius),
                validated_rf=False, relative_permittivity=EPS_R, conductivity_S_m=SIGMA)
    (folder / "body.json").write_text(json.dumps(spec, indent=2) + "\n")
    return spec
