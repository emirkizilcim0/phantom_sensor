"""
sionna_test_experiment.py: Generates a massive 2D MIMO dataset with true dynamic time-stepping.
"""
import os
import time
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import mitsuba as mi

# --- FORCE LLVM BACKEND ---
try:
    mi.set_variant('llvm_ad_mono_polarized')
    print("Mitsuba variant set to: llvm_ad_mono_polarized")
except (ImportError, RuntimeError):
    mi.set_variant('cuda_ad_mono_polarized')
    print("Mitsuba variant set to: cuda_ad_mono_polarized")

from sionna.rt import (
    load_scene, SceneObject, ITURadioMaterial, PlanarArray,
    Transmitter, Receiver, PathSolver, subcarrier_frequencies
)

# ============================================================
# CONFIGURATION
# ============================================================
OUTPUT_DIR = Path("datasets/sionna_results")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

CARRIER_FREQUENCY = 2.4e9
NUM_SUBCARRIERS = 52
SUBCARRIER_SPACING = 312.5e3
MAX_DEPTH = 4

# Room dimensions
ROOM_X = 8.0
ROOM_Y = 6.0
ROOM_Z = 3.0

# FIX 3: Offset RX slightly so AoA phase difference is non-zero
TX_POSITION = [0.5, 3.0, 1.2] 
WALL_X = 2.0
RX_POSITION = [7.0, 3.2, 1.2] 

# FIX 1: Time-stepping optimization (50 frames instead of 200)
WINDOW_SIZE = 50 
SAMPLE_RATE = 100.0
DT = 1.0 / SAMPLE_RATE

FREQUENCIES = subcarrier_frequencies(NUM_SUBCARRIERS, SUBCARRIER_SPACING)

# ============================================================
# HELPERS
# ============================================================
def write_box_obj(path: Path, size):
    """FIX 4: Generates triangulated faces and outward normals."""
    sx, sy, sz = [float(v) / 2.0 for v in size]
    vertices = [(-sx, -sy, -sz), (sx, -sy, -sz), (sx, sy, -sz), (-sx, sy, -sz),
                (-sx, -sy, sz), (sx, -sy, sz), (sx, sy, sz), (-sx, sy, sz)]
    normals = [(0,0,-1), (0,0,1), (0,-1,0), (1,0,0), (0,1,0), (-1,0,0)]
    
    # 6 quad faces split into 12 triangles
    quad_faces = [
        ((1, 2, 3, 4), 1), ((5, 8, 7, 6), 2), ((1, 5, 6, 2), 3),
        ((2, 6, 7, 3), 4), ((3, 7, 8, 4), 5), ((4, 8, 5, 1), 6)
    ]
    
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
    
    # Added scattering coefficient for multipath
    ROOM_MAT = ITURadioMaterial(name="room_mat", itu_type="plasterboard", thickness=0.15, color=[1.0, 1.0, 1.0], scattering_coefficient=0.5)
    HUMAN_MAT = ITURadioMaterial(name="human_mat", itu_type="wood", thickness=0.20, color=[1.0, 1.0, 1.0], scattering_coefficient=0.5)
    
    floor_m = write_box_obj(OUTPUT_DIR / "floor.obj", (ROOM_X, ROOM_Y, 0.1))
    wall_x_m = write_box_obj(OUTPUT_DIR / "wall_x.obj", (0.1, ROOM_Y, ROOM_Z))
    wall_y_m = write_box_obj(OUTPUT_DIR / "wall_y.obj", (ROOM_X, 0.1, ROOM_Z))
    internal_wall_m = write_box_obj(OUTPUT_DIR / "internal_wall.obj", (0.1, ROOM_Y, ROOM_Z))
    
    scene.add(SceneObject(fname=internal_wall_m, name="internal_wall", radio_material=ROOM_MAT, position=[WALL_X, ROOM_Y/2, ROOM_Z/2]))
    scene.add(SceneObject(fname=floor_m, name="floor", radio_material=ROOM_MAT, position=[ROOM_X/2, ROOM_Y/2, -0.05]))
    scene.add(SceneObject(fname=wall_x_m, name="wall_l", radio_material=ROOM_MAT, position=[0, ROOM_Y/2, ROOM_Z/2]))
    scene.add(SceneObject(fname=wall_x_m, name="wall_r", radio_material=ROOM_MAT, position=[ROOM_X, ROOM_Y/2, ROOM_Z/2]))
    scene.add(SceneObject(fname=wall_y_m, name="wall_f", radio_material=ROOM_MAT, position=[ROOM_X/2, 0, ROOM_Z/2]))
    scene.add(SceneObject(fname=wall_y_m, name="wall_b", radio_material=ROOM_MAT, position=[ROOM_X/2, ROOM_Y, ROOM_Z/2]))
    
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
        
        # FIX 2: Pass velocity as a standard list
        human_obj.velocity = [float(human_vx), float(human_vy), 0.0]
        scene.add(human_obj)
            
    return scene

def generate_window(human_x=None, human_y=None, human_vx=0.0, human_vy=0.0):
    scene = build_scene(human_x, human_y, human_vx, human_vy)
    solver = PathSolver(deterministic=True)
    
    if human_x is None:
        # Empty room: Static paths over time
        paths = solver(scene=scene, max_depth=MAX_DEPTH, los=True, specular_reflection=True, diffuse_reflection=True, refraction=True, seed=42)
        h = paths.cfr(frequencies=FREQUENCIES, sampling_frequency=SAMPLE_RATE, num_time_steps=WINDOW_SIZE, out_type="numpy")
        cfr_window = np.asarray(h[0, :, 0, 0, :, :])
        presence, xy = 0, np.array([0.0, 0.0])
    else:
        # FIX 3: Human Present: Time-stepping trajectory
        cfr_frames = []
        start_x, start_y = float(human_x), float(human_y)
        
        for t in range(WINDOW_SIZE):
            cur_x = start_x + human_vx * (t * DT)
            cur_y = start_y + human_vy * (t * DT)
            
            # Move the human mesh
            scene.objects["human"].position = [cur_x, cur_y, 0.85]
            
            # Re-solve paths for this frame
            paths = solver(scene=scene, max_depth=MAX_DEPTH, los=True, specular_reflection=True, diffuse_reflection=True, refraction=True, seed=42)
            
            # Extract single-frame CFR
            h = paths.cfr(frequencies=FREQUENCIES, sampling_frequency=SAMPLE_RATE, num_time_steps=1, out_type="numpy")
            cfr_frames.append(h[0, :, 0, 0, :, 0]) # Shape: (2, 52)
            
        # Stack to shape: (2, 50, 52)
        cfr_window = np.stack(cfr_frames, axis=1)
        presence, xy = 1, np.array([start_x, start_y])

    return np.abs(cfr_window).astype(np.float32), presence, xy

# ============================================================
# MAIN EXPERIMENT
# ============================================================
if __name__ == "__main__":
    print("="*60)
    print("SIONNA RT: GENERATING MASSIVE 2D THROUGH-WALL MIMO DATASET")
    print("="*60)
    
    all_csi, all_presence, all_xy = [], [], []
    
    print("[1] Generating 200 Empty Room windows (Label 0)...")
    for _ in range(200):
        csi, pres, xy = generate_window(human_x=None)
        all_csi.append(csi)
        all_presence.append(pres)
        all_xy.append(xy)
        
    X_positions = np.linspace(2.5, 6.5, 15) 
    Y_positions = np.linspace(1.0, 5.0, 8)
    windows_per_pos = 10
    
    total_windows = len(X_positions) * len(Y_positions) * windows_per_pos
    print(f"[2] Generating {total_windows} Human Present windows (Label 1). This will take ~10 mins...")
    
    count = 0
    for x in X_positions:
        for y in Y_positions:
            for _ in range(windows_per_pos):
                vx = np.random.uniform(-0.5, 0.5)
                vy = np.random.uniform(-0.5, 0.5)
                csi, pres, xy = generate_window(human_x=x, human_y=y, human_vx=vx, human_vy=vy)
                all_csi.append(csi)
                all_presence.append(pres)
                all_xy.append(xy)
                count += 1
                if count % 100 == 0:
                    print(f"  Generated {count}/{total_windows} human windows...")
                
    all_csi = np.stack(all_csi)       
    all_presence = np.array(all_presence) 
    all_xy = np.array(all_xy)     
    
    np.savez_compressed(
        OUTPUT_DIR / "synthetic_csi_dataset.npz", 
        csi=all_csi, 
        presence=all_presence, 
        xy=all_xy
    )
    
    print("\n" + "="*60)
    print(f"ALL DONE! Saved {len(all_csi)} windows.")
    print(f"CSI shape: {all_csi.shape}")
    print("="*60)