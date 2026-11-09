"""
export_sionna_to_xml.py — writes a Sionna-RT-GUI-loadable scene XML.

Self-contained: does not import anything from the generation script.
Requires that the OBJ meshes already exist (run the generation script first,
or this script will create them on the spot).
"""

from pathlib import Path

OUTPUT_DIR = Path("datasets/sionna_results")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# ---- Geometry (must match your generation script) ----
ROOM_X, ROOM_Y, ROOM_Z = 8.0, 6.0, 3.0
WALL_X       = 2.0
HUMAN_X      = 4.0
HUMAN_Y      = 3.0
HUMAN_Z      = 0.85
TX_POSITION  = (0.5, 3.0, 1.2)
RX_POSITION  = (7.0, 3.2, 1.2)


# ---------- OBJ writer (same as in generation script) ----------
def write_box_obj(path: Path, size):
    sx, sy, sz = [float(v) / 2.0 for v in size]
    vertices = [(-sx, -sy, -sz), (sx, -sy, -sz), (sx, sy, -sz), (-sx, sy, -sz),
                (-sx, -sy,  sz), (sx, -sy,  sz), (sx, sy,  sz), (-sx, sy,  sz)]
    normals = [(0, 0, -1), (0, 0, 1), (0, -1, 0), (1, 0, 0), (0, 1, 0), (-1, 0, 0)]
    quad_faces = [
        ((1, 2, 3, 4), 1), ((5, 8, 7, 6), 2), ((1, 5, 6, 2), 3),
        ((2, 6, 7, 3), 4), ((3, 7, 8, 4), 5), ((4, 8, 5, 1), 6),
    ]
    with open(path, "w") as f:
        for x, y, z in vertices:
            f.write(f"v {x} {y} {z}\n")
        for nx, ny, nz in normals:
            f.write(f"vn {nx} {ny} {nz}\n")
        for (a, b, c, d), ni in quad_faces:
            f.write(f"f {a}//{ni} {b}//{ni} {c}//{ni}\n")
            f.write(f"f {a}//{ni} {c}//{ni} {d}//{ni}\n")
    return path


# ---------- Make sure every OBJ exists ----------
objs = {
    "floor":         OUTPUT_DIR / "floor.obj",
    "wall_x":        OUTPUT_DIR / "wall_x.obj",
    "wall_y":        OUTPUT_DIR / "wall_y.obj",
    "internal_wall": OUTPUT_DIR / "internal_wall.obj",
    "human":         OUTPUT_DIR / "human.obj",
}
specs = {
    "floor":         (ROOM_X, ROOM_Y, 0.1),
    "wall_x":        (0.1,    ROOM_Y, ROOM_Z),
    "wall_y":        (ROOM_X, 0.1,    ROOM_Z),
    "internal_wall": (0.1,    ROOM_Y, ROOM_Z),
    "human":         (0.4,    0.2,    1.7),
}
for key, p in objs.items():
    if not p.exists():
        print(f"Creating missing mesh: {p}")
        write_box_obj(p, specs[key])

# ---------- Write Sionna-RT-compatible XML ----------
# Note: <bsdf type="itu-radio-material"> is a Sionna extension of Mitsuba 3.
# Plain <bsdf type="diffuse"> would load but NOT be treated as a radio material.
xml = f"""<?xml version='1.0' encoding='utf-8'?>
<scene version="3.0.0">

    <!-- ============ Sionna radio materials ============ -->
    <bsdf type="itu-radio-material" id="mat-room">
        <string name="type" value="plasterboard"/>
        <float  name="thickness" value="0.15"/>
        <rgb    name="color" value="1.0 1.0 1.0"/>
        <float  name="scattering_coefficient" value="0.5"/>
    </bsdf>
    <bsdf type="itu-radio-material" id="mat-human">
        <string name="type" value="wood"/>
        <float  name="thickness" value="0.20"/>
        <rgb    name="color" value="1.0 1.0 1.0"/>
        <float  name="scattering_coefficient" value="0.5"/>
    </bsdf>

    <!-- ============ Floor ============ -->
    <shape type="obj">
        <string name="filename" value="{objs['floor'].resolve()}"/>
        <ref id="mat-room"/>
        <transform name="to_world">
            <translate x="{ROOM_X/2}" y="{ROOM_Y/2}" z="-0.05"/>
        </transform>
    </shape>

    <!-- ============ Left wall (x = 0) ============ -->
    <shape type="obj">
        <string name="filename" value="{objs['wall_x'].resolve()}"/>
        <ref id="mat-room"/>
        <transform name="to_world">
            <translate x="0" y="{ROOM_Y/2}" z="{ROOM_Z/2}"/>
        </transform>
    </shape>

    <!-- ============ Right wall (x = ROOM_X) ============ -->
    <shape type="obj">
        <string name="filename" value="{objs['wall_x'].resolve()}"/>
        <ref id="mat-room"/>
        <transform name="to_world">
            <translate x="{ROOM_X}" y="{ROOM_Y/2}" z="{ROOM_Z/2}"/>
        </transform>
    </shape>

    <!-- ============ Front wall (y = 0) ============ -->
    <shape type="obj">
        <string name="filename" value="{objs['wall_y'].resolve()}"/>
        <ref id="mat-room"/>
        <transform name="to_world">
            <translate x="{ROOM_X/2}" y="0" z="{ROOM_Z/2}"/>
        </transform>
    </shape>

    <!-- ============ Back wall (y = ROOM_Y) ============ -->
    <shape type="obj">
        <string name="filename" value="{objs['wall_y'].resolve()}"/>
        <ref id="mat-room"/>
        <transform name="to_world">
            <translate x="{ROOM_X/2}" y="{ROOM_Y}" z="{ROOM_Z/2}"/>
        </transform>
    </shape>

    <!-- ============ Internal wall (x = WALL_X) ============ -->
    <shape type="obj">
        <string name="filename" value="{objs['internal_wall'].resolve()}"/>
        <ref id="mat-room"/>
        <transform name="to_world">
            <translate x="{WALL_X}" y="{ROOM_Y/2}" z="{ROOM_Z/2}"/>
        </transform>
    </shape>

    <!-- ============ Human (static, for visualization) ============ -->
    <shape type="obj">
        <string name="filename" value="{objs['human'].resolve()}"/>
        <ref id="mat-human"/>
        <transform name="to_world">
            <translate x="{HUMAN_X}" y="{HUMAN_Y}" z="{HUMAN_Z}"/>
        </transform>
    </shape>

</scene>
"""

out_path = OUTPUT_DIR / "scene_for_gui.xml"
out_path.write_text(xml)

print(f"\nWrote: {out_path.resolve()}")
print(f"TX expected at {TX_POSITION}, RX at {RX_POSITION} (add them in the GUI).")
print(f"\nLaunch with:\n    sionna-rt-gui \"{out_path}\"")