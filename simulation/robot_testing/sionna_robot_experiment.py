import time
import sys
from pathlib import Path
import numpy as np
import mitsuba as mi

sys.path.append(str(Path(__file__).resolve().parent))

import os
try:
    if os.environ.get("KIROSHI_MI_CPU") == "1":          # render on the CPU (e.g. while the GPU trains)
        raise RuntimeError("CPU requested")
    mi.set_variant('cuda_ad_mono_polarized')
except Exception:
    mi.set_variant('llvm_ad_mono_polarized')

from sionna.rt import load_scene, SceneObject, ITURadioMaterial, PlanarArray, Transmitter, Receiver, PathSolver, subcarrier_frequencies
from human_robot_trajectory import make_human_session, make_robot_session, make_mixed_session

OUTPUT_DIR = Path(__file__).resolve().parent.parent.parent / "datasets" / "robot_test"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

CARRIER_FREQUENCY = 2.4e9
NUM_SUBCARRIERS = 52
SUBCARRIER_SPACING = 312.5e3
MAX_DEPTH = 3
ROOM_X, ROOM_Y, ROOM_Z = 8.0, 6.0, 3.0
TX_POSITION = [0.5, 3.0, 1.2]
RX_POSITION = [7.0, 3.2, 1.2]
SAMPLE_RATE = 100.0
SEG_STEPS = 50

FREQUENCIES = subcarrier_frequencies(NUM_SUBCARRIERS, SUBCARRIER_SPACING)
rng = np.random.default_rng(0)

def write_box_obj(path, size):
    sx, sy, sz = [float(v)/2 for v in size]
    vertices = [(-sx,-sy,-sz),(sx,-sy,-sz),(sx,sy,-sz),(-sx,sy,-sz),(-sx,-sy,sz),(sx,-sy,sz),(sx,sy,sz),(-sx,sy,sz)]
    normals = [(0,0,-1),(0,0,1),(0,-1,0),(1,0,0),(0,1,0),(-1,0,0)]
    with open(path, "w") as f:
        for x,y,z in vertices: f.write(f"v {x} {y} {z}\n")
        for nx,ny,nz in normals: f.write(f"vn {nx} {ny} {nz}\n")
        for a,b,c,d,ni in [(1,2,3,4,1),(5,8,7,6,2),(1,5,6,2,3),(2,6,7,3,4),(3,7,8,4,5),(4,8,5,1,6)]:
            f.write(f"f {a}//{ni} {b}//{ni} {c}//{ni}\n")
            f.write(f"f {a}//{ni} {c}//{ni} {d}//{ni}\n")
    return str(path.resolve())

def build_scene(hx=None, hy=None, hvx=0, hvy=0, rx=None, ry=None, rvx=0, rvy=0):
    scene = load_scene()
    scene.frequency = CARRIER_FREQUENCY
    ROOM_MAT = ITURadioMaterial(name="room_mat", itu_type="plasterboard", thickness=0.15, color=[1,1,1], scattering_coefficient=0.5)
    HUMAN_MAT = ITURadioMaterial(name="human_mat", itu_type="wood", thickness=0.20, color=[1,1,1], scattering_coefficient=0.5)
    ROBOT_MAT = ITURadioMaterial(name="robot_mat", itu_type="metal", thickness=0.05, color=[0.5,0.5,0.5], scattering_coefficient=0.1)

    floor_m = write_box_obj(OUTPUT_DIR / "floor.obj", (ROOM_X, ROOM_Y, 0.1))
    wall_x_m = write_box_obj(OUTPUT_DIR / "wall_x.obj", (0.1, ROOM_Y, ROOM_Z))
    wall_y_m = write_box_obj(OUTPUT_DIR / "wall_y.obj", (ROOM_X, 0.1, ROOM_Z))
    
    scene.add(SceneObject(fname=floor_m, name="floor", radio_material=ROOM_MAT, position=[ROOM_X/2, ROOM_Y/2, -0.05]))
    scene.add(SceneObject(fname=wall_x_m, name="wall_l", radio_material=ROOM_MAT, position=[0, ROOM_Y/2, ROOM_Z/2]))
    scene.add(SceneObject(fname=wall_x_m, name="wall_r", radio_material=ROOM_MAT, position=[ROOM_X, ROOM_Y/2, ROOM_Z/2]))
    scene.add(SceneObject(fname=wall_y_m, name="wall_f", radio_material=ROOM_MAT, position=[ROOM_X/2, 0, ROOM_Z/2]))
    scene.add(SceneObject(fname=wall_y_m, name="wall_b", radio_material=ROOM_MAT, position=[ROOM_X/2, ROOM_Y, ROOM_Z/2]))

    scene.tx_array = PlanarArray(num_rows=1, num_cols=1, vertical_spacing=0.5, horizontal_spacing=0.5, pattern="iso", polarization="V")
    scene.rx_array = PlanarArray(num_rows=1, num_cols=2, vertical_spacing=0.5, horizontal_spacing=0.0625, pattern="iso", polarization="V")

    tx = Transmitter(name="tx", position=TX_POSITION)
    rx_obj = Receiver(name="rx", position=RX_POSITION)
    scene.add(tx); scene.add(rx_obj); tx.look_at(rx_obj)

    if hx is not None:
        human_m = write_box_obj(OUTPUT_DIR / "human.obj", (0.4, 0.2, 1.7))
        h_obj = SceneObject(fname=human_m, name="human", radio_material=HUMAN_MAT, position=[float(hx), float(hy), 0.85])
        h_obj.velocity = [float(hvx), float(hvy), 0.0]
        scene.add(h_obj)
        
    if rx is not None:
        robot_m = write_box_obj(OUTPUT_DIR / "robot.obj", (0.6, 0.4, 0.3))
        r_obj = SceneObject(fname=robot_m, name="robot", radio_material=ROBOT_MAT, position=[float(rx), float(ry), 0.15])
        r_obj.velocity = [float(rvx), float(rvy), 0.0]
        scene.add(r_obj)
    return scene

def solve_cfr(scene, steps=SEG_STEPS):
    solver = PathSolver(deterministic=True)
    paths = solver(scene=scene, max_depth=MAX_DEPTH, los=True, specular_reflection=True, diffuse_reflection=False, refraction=True, seed=42)
    h = paths.cfr(frequencies=FREQUENCIES, sampling_frequency=SAMPLE_RATE, num_time_steps=steps, out_type="numpy")
    cfr = np.asarray(h[0, :, 0, 0, :, :], dtype=np.complex64)
    return cfr.transpose(0, 2, 1)

if __name__ == "__main__":
    print("Generating 500-second continuous timeline (1000 windows at hop=25)...")
    t0 = time.time()
    
    total_packets = 50000 # 500 seconds
    region = (2.5, 6.0, 0.6, 5.4)
    
    # 100s Human, 100s Robot, 100s Both
    hp, hv = make_human_session(rng, region, fs=100, duration_s=100.0)
    rp, rv = make_robot_session(rng, region, fs=100, duration_s=100.0)
    hp2, hv2, rp2, rv2 = make_mixed_session(rng, region, fs=100, duration_s=100.0)
    
    empty_c = solve_cfr(build_scene())[:, :, 0]
    stream = np.repeat(empty_c[None], total_packets, axis=0).astype(np.complex64)
    
    human_present = np.zeros(total_packets, dtype=int)
    robot_present = np.zeros(total_packets, dtype=int)
    xy_true = np.zeros((total_packets, 2))
    
    for k in range(0, total_packets - SEG_STEPS, SEG_STEPS):
        t = k / SAMPLE_RATE
        hx, hy = None, None
        rx, ry = None, None
        
        # Timeline: Empty(0-100) -> Human(100-200) -> Robot(200-300) -> Both(300-400) -> Empty(400-500)
        if 100 <= t < 200:
            idx = k - 10000
            hx, hy = hp[idx]
            human_present[k:k+SEG_STEPS] = 1
            xy_true[k:k+SEG_STEPS] = [hx, hy]
        elif 200 <= t < 300:
            idx = k - 20000
            rx, ry = rp[idx]
            robot_present[k:k+SEG_STEPS] = 1
        elif 300 <= t < 400:
            idx = k - 30000
            hx, hy = hp2[idx]
            rx, ry = rp2[idx]
            human_present[k:k+SEG_STEPS] = 1
            robot_present[k:k+SEG_STEPS] = 1
            xy_true[k:k+SEG_STEPS] = [hx, hy]
            
        if hx is not None or rx is not None:
            seg = solve_cfr(build_scene(hx, hy, 0, 0, rx, ry, 0, 0))
            stream[k:k+SEG_STEPS] = seg.transpose(2, 0, 1)
            
        if k % 5000 == 0:
            print(f"  {t:.1f}s / 500s processed")

    amp = np.abs(stream)
    amp = np.abs(amp + 0.02 * float(amp.mean()) * rng.standard_normal(amp.shape))
    
    t_arr = np.arange(total_packets) / SAMPLE_RATE
    vibration = 1.0 + 0.20 * np.sin(2 * np.pi * 25.0 * t_arr)
    amp[robot_present == 1] = amp[robot_present == 1] * vibration[robot_present == 1, None, None]

    np.savez_compressed(OUTPUT_DIR / "sionna_robot.npz",
                        csi_stream=amp.astype(np.float32),
                        session_t=np.zeros(total_packets, dtype=np.int16),
                        present_t=human_present,
                        xy_t=xy_true,
                        robot_present_t=robot_present)
    print(f"Saved to {OUTPUT_DIR / 'sionna_robot.npz'} in {time.time()-t0:.1f}s")