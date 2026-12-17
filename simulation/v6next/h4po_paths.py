"""H4-PO path extraction (GPU, Sionna RT 2.2.0). Corrected 16 Dec 2026 after review (reviewed copy:
reviewed_2026-12-15/h4po_paths_REVIEWED.py.txt).

Corrections
  * Antenna positions are read from the LOADED scene objects. The reciprocal source of stop s is placed exactly at
    the receiver's actual position (x, y, z = sim.RX_HEIGHT = 0.8 m), not at a fallback 0.3 m (which was inside the
    0.37 m metal robot). Asserted: rx == src, rx z == 0.8, tx z == 1.3, antenna >= 0.3 m above the robot top.
  * Phase/delay convention: rows store the RAW coefficient p.a (Sionna applies the carrier phase only in cir()/cfr())
    and the ABSOLUTE delay. Every term is synthesized as  a_raw * exp(-j 2 pi (f_c + df) tau)  (h4po_dataset.py);
    the empty CFR is rebuilt from its own rows with the same rule (= p.cfr(normalize_delays=False), checked in
    preflight test C).
  * Incoming Tx -> body paths are stored for EVERY stop (the metal robot moves with the receiver).
Per room: for each stop: solve T (source tx; receivers rx + body points) and solve S (source at the receiver
position; receivers body points; tx and rx removed during S so nothing is co-located or retraced).

Row format [N, 6] float64: (Re a_raw, Im a_raw, tau_abs [s], kx, ky, kz); k = PROPAGATION direction at the receiving
point (= minus Sionna's arrival-angle unit vector; checked against LoS geometry in preflight test A).
"""
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "simulation/robot_testing"), str(ROOT / "simulation/v6next")]
SETTINGS = dict(geometry="centreline", depth=10, rays=1_000_000, seed=1, scatter=0.0, diffraction=False, seg=10,
                material="wood", body="box")
REF_Z = (0.45, 1.10, 1.60)                                  # leg, torso, head reference points of the PO body
CODE = ["simulation/v6next/h4po_paths.py", "simulation/robot_testing/v6_geometry_audit.py", "simulation/s3dis_robot_mission.py"]


def arr(x):
    return np.asarray(x.numpy() if hasattr(x, "numpy") else x)


def rows_of(p, rx_i, tx_i):
    """Raw path rows for one (receiver, transmitter) pair of a Sionna Paths object."""
    ar, ai = (arr(t) for t in p.a)
    a = (ar + 1j * ai)[rx_i, 0, tx_i, 0]
    T = arr(p.tau)
    sel = (lambda X: X[rx_i, tx_i]) if T.ndim == 3 else (lambda X: X[rx_i, 0, tx_i, 0])
    tau, th, ph = sel(T), sel(arr(p.theta_r)), sel(arr(p.phi_r))
    ok = (np.abs(a) > 0) & np.isfinite(tau) & (tau >= 0)
    r = np.stack([np.sin(th) * np.cos(ph), np.sin(th) * np.sin(ph), np.cos(th)], -1)   # arrival-angle unit vector
    return np.column_stack([a.real, a.imag, tau, -r]).astype(np.float64)[ok]


def device_pos(scene, name):
    return arr(scene.get(name).position).astype(np.float64).reshape(3)


def solve(sc, rays, seed):
    return sc.solver(scene=sc.scene, max_depth=SETTINGS["depth"], samples_per_src=int(rays), los=True,
                     specular_reflection=True, diffuse_reflection=False, refraction=True, seed=int(seed))


class RoomTracer:
    """Empty-scene tracer for one room and Tx placement (human geometry removed, never parked)."""

    def __init__(self, room_name, room, tx_key, mesh_dir):
        import v6_geometry_audit as g
        from simulation.robot_testing import sionna_robot_experiment as rt
        from simulation import s3dis_robot_mission as sim
        import sionna.rt as srt
        self.sim, self.srt = sim, srt
        self.sc = g.Scene6(rt, dict(room=room_name, tx_key=tx_key, room_dict=room), dict(SETTINGS), mesh_dir)
        import h4po_dataset as D
        fq = float(np.asarray(self.sc.scene.frequency).reshape(-1)[0])
        assert abs(fq / D.FC - 1) < 1e-6, f"scene carrier {fq} != synthesis carrier {D.FC}"   # float32: 128 Hz
        human = [n for n in self.sc.scene.objects if n.startswith("human")]
        self.sc.scene.edit(remove=human)
        assert not [n for n in self.sc.scene.objects if n.startswith("human")], "human geometry still in the scene"
        self.tx_pos = device_pos(self.sc.scene, "tx")
        assert abs(self.tx_pos[2] - sim.TX_HEIGHT) < 1e-5, self.tx_pos
        self.scene_sha = hashlib.sha256(json.dumps(dict(room=room, tx_key=tx_key, objects=sorted(self.sc.scene.objects)),
                                                   sort_keys=True).encode()).hexdigest()

    def geometry_check(self, stop_xy):
        """Move the robot + receiver; return the actual antenna position and robot clearance (asserted)."""
        self.sc.move_receiver(stop_xy)
        rx = device_pos(self.sc.scene, "rx")
        rob = arr(self.sc.robot.position).reshape(3)
        name, mat, size, zc = self.sim.ROBOT
        top = rob[2] + size[2] / 2
        assert abs(rx[0] - stop_xy[0]) < 1e-5 and abs(rx[1] - stop_xy[1]) < 1e-5, (rx, stop_xy)
        assert abs(rx[2] - self.sim.RX_HEIGHT) < 1e-5, rx
        assert abs(rob[0] - stop_xy[0]) < 1e-5 and abs(rob[1] - stop_xy[1]) < 1e-5, rob
        clearance = rx[2] - top
        assert clearance >= 0.3, f"antenna {clearance:.3f} m above the robot top"
        return rx, dict(robot_center=rob.tolist(), robot_size=list(size), robot_top=float(top), antenna_clearance_m=float(clearance))

    def trace_stop(self, stop_xy, pts, rays, seed, do_src=True):
        """Solve T and (optionally) S at one stop. Returns dict(rx, geom, txrx rows, inc rows per point, out rows)."""
        srt, scene = self.srt, self.sc.scene
        rx, geom = self.geometry_check(stop_xy)
        names = [f"pt{q}" for q in range(len(pts))]
        for q, p in enumerate(pts):
            scene.add(srt.Receiver(name=names[q], position=[float(v) for v in p]))
        try:
            pT = solve(self.sc, rays, seed)
            R, T = list(scene.receivers), list(scene.transmitters)
            it = T.index("tx")
            out = dict(rx=rx, geom=geom, txrx=rows_of(pT, R.index("rx"), it), inc=[rows_of(pT, R.index(n), it) for n in names])
            cfr_abs = arr(pT.cfr(frequencies=self.sc.freqs, sampling_frequency=100, num_time_steps=1, normalize_delays=False,
                                 out_type="numpy"))[R.index("rx"), 0, it, 0, 0]
            out["cfr_sionna_abs"] = cfr_abs
            if do_src:
                scene.remove("tx")
                scene.remove("rx")
                scene.add(srt.Transmitter(name="src", position=[float(v) for v in rx]))
                src = device_pos(scene, "src")
                assert np.array_equal(src, rx), (src, rx)                       # exactly co-located with the receiver
                try:
                    pS = solve(self.sc, rays, seed)
                    R2, T2 = list(scene.receivers), list(scene.transmitters)
                    out["out"] = [rows_of(pS, R2.index(n), T2.index("src")) for n in names]
                    out["src"] = src
                finally:
                    scene.remove("src")
                    scene.add(srt.Transmitter(name="tx", position=[float(v) for v in self.tx_pos]))
                    scene.add(srt.Receiver(name="rx", position=[float(v) for v in rx]))
                assert np.allclose(device_pos(scene, "tx"), self.tx_pos)
        finally:
            for n in names:
                scene.remove(n)
        return out


def cache_key(**fields):
    import sionna.rt as srt
    import mitsuba
    f = dict(fields, settings=SETTINGS, ref_z=REF_Z, geometry_version="v6-centreline-2", sionna=srt.__version__,
             mitsuba=mitsuba.__version__, code={c: hashlib.sha256((ROOT / c).read_bytes()).hexdigest() for c in CODE})
    return hashlib.sha256(json.dumps(f, sort_keys=True, default=lambda o: np.asarray(o).round(5).tolist()).encode()).hexdigest()


def body_points(positions_world):
    return np.array([[x, y, z] for x, y in positions_world for z in REF_Z], float)


def pack(d):
    """Flatten a trace_stop result into npz-able arrays."""
    o = {"rx": d["rx"], "txrx": d["txrx"], "cfr_sionna_abs": d["cfr_sionna_abs"], "geom": json.dumps(d["geom"])}
    for q, r in enumerate(d["inc"]):
        o[f"inc/{q}"] = r
    if "out" in d:
        o["src"] = d["src"]
        for q, r in enumerate(d["out"]):
            o[f"out/{q}"] = r
    return o


def timed(fn, *a, **k):
    t = time.time()
    r = fn(*a, **k)
    return r, time.time() - t
