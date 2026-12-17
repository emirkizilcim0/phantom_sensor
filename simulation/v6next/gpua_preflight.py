"""GPU-A preflight (GPU; budget-guarded): phase/delay tests A-E, geometry assertions, solve timing.
Tolerances are frozen in slam_out/v6_next/GPU_A_PREFLIGHT.md (Part 1). Output: slam_out/v6_next/gpua/preflight.json

    python simulation/v6next/gpua_preflight.py
"""
import json
import sys
import time
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "simulation/robot_testing"), str(ROOT / "simulation/v6next")]
from gpu_budget import Budget  # noqa: E402

OUT = ROOT / "slam_out/v6_next/gpua"
TOL = dict(A_rel=1e-4, A_db=0.05, A_rad=0.01, A_dir=0.9999, B_db=0.05, B_rad=0.01, C_rel=1e-3, D_med=0.05, D_tau_ns=0.1, E_rel=1e-3)


def wrap(x):
    return (x + np.pi) % (2 * np.pi) - np.pi


class FreeSpaceTracer:
    """Empty free-space scene with the same arrays, solver and extraction path (h4po_paths.RoomTracer.trace_stop)."""

    def __init__(self, tx_pos, rx_pos):
        import h4po_paths as HP
        from simulation.robot_testing import sionna_robot_experiment as rt
        from simulation import s3dis_robot_mission as sim
        import sionna.rt as srt
        scene = rt.load_scene()
        import h4po_dataset as D
        scene.frequency = D.FC                                     # 2.462 GHz, as Scene6 / E1 (sim.CARRIER_HZ is 2.4 GHz)
        assert abs(float(np.asarray(scene.frequency).reshape(-1)[0]) / D.FC - 1) < 1e-6   # float32 carrier
        scene.tx_array = rt.PlanarArray(num_rows=1, num_cols=1, pattern="iso", polarization="V")
        scene.rx_array = rt.PlanarArray(num_rows=1, num_cols=1, pattern="iso", polarization="V")
        scene.add(srt.Transmitter(name="tx", position=[float(v) for v in tx_pos]))
        scene.add(srt.Receiver(name="rx", position=[float(v) for v in rx_pos]))
        self.srt, self.sim = srt, sim
        self.sc = SimpleNamespace(scene=scene, solver=srt.PathSolver(), freqs=srt.subcarrier_frequencies(52, 312.5e3))
        self.tx_pos = np.asarray(tx_pos, float)
        self.trace_stop = HP.RoomTracer.trace_stop.__get__(self)

    def geometry_check(self, stop_xy):
        self.sc.scene.get("rx").position = [float(stop_xy[0]), float(stop_xy[1]), self.sim.RX_HEIGHT]
        import h4po_paths as HP
        return HP.device_pos(self.sc.scene, "rx"), {}


def rebuilt(rows, f_abs):
    a = rows[:, 0] + 1j * rows[:, 1]
    return (a[:, None] * np.exp(-2j * np.pi * f_abs[None] * rows[:, 2][:, None])).sum(0)


def main():
    import h4po_paths as HP
    import h4po_dataset as D
    import body_hybrid_po as BH
    OUT.mkdir(parents=True, exist_ok=True)
    res = dict(tolerances=TOL)
    with Budget("preflight A-E + geometry + timing", 300) as bud:
        import sionna.rt as srt
        f_abs = D.F_ABS
        # ---------------- A, B: free space
        ft = FreeSpaceTracer([0, 0, 1.3], [3, 1, 0.8])
        sc = ft.sc
        A = {}
        for d_target in (None, 1, 2, 3, 5, 8):
            rxp = np.array([3.0, 1.0, 0.8]) if d_target is None else np.array([0.0, 0.0, 1.3]) + d_target * np.array([0.8, 0.6, 0.0])
            sc.scene.get("rx").position = [float(v) for v in rxp]
            p = HP.solve(sc, 1_000_000, 1)
            rows = HP.rows_of(p, 0, 0)
            cfr = HP.arr(p.cfr(frequencies=sc.freqs, normalize_delays=False, out_type="numpy"))[0, 0, 0, 0, 0]
            H = rebuilt(rows, f_abs)
            d = np.linalg.norm(rxp - np.array([0, 0, 1.3]))
            ana = D.H.LAM / (4 * np.pi * d) * np.exp(-2j * np.pi * f_abs * d / D.C0)
            k = (rxp - np.array([0, 0, 1.3])) / d
            r = dict(n_paths=int(len(rows)), rel_vs_sionna=float(np.abs(H - cfr).max() / np.abs(cfr).max()),
                     amp_db=float(np.abs(20 * np.log10(np.abs(H) / np.abs(ana))).max()), phase_rad=float(np.abs(wrap(np.angle(H / ana))).max()),
                     dir_cos=float(rows[0, 3:6] @ k) if len(rows) else None)
            A["A" if d_target is None else f"B_{d_target}m"] = r
        A_pass = (A["A"]["rel_vs_sionna"] <= TOL["A_rel"] and A["A"]["amp_db"] <= TOL["A_db"] and A["A"]["phase_rad"] <= TOL["A_rad"]
                  and A["A"]["dir_cos"] >= TOL["A_dir"])
        B_pass = all(v["amp_db"] <= TOL["B_db"] and v["phase_rad"] <= TOL["B_rad"] for k, v in A.items() if k.startswith("B_"))
        res["A_B"] = A
        res["A_pass"], res["B_pass"] = bool(A_pass), bool(B_pass)
        print("A", A_pass, "B", B_pass, json.dumps(A), flush=True)
        bud.check(60)
        # ---------------- E: hybrid through the real extraction path, free space
        tx = np.array([2.5, 2.0, 1.3])
        ft = FreeSpaceTracer(tx, [-1, 3, 0.8])
        refs = HP.body_points([[0.0, 0.0]])
        groups = D.body_groups("parts")
        errs = []
        delta = np.array([[0, 0, 0], [0, 0.004, 0]], float)
        for sx in (-1.0, 0.0, 1.0):
            o = ft.trace_stop(np.array([sx, 3.0]), refs, 1_000_000, 1, do_src=True)
            body = D.body_window({r: o["inc"][r] for r in range(3)}, {r: o["out"][r] for r in range(3)}, refs, groups, 0.0, delta)
            rx = np.array([sx, 3.0, 0.8])
            ref = np.zeros((2, 52), complex)
            for r, parts in groups:
                a, ki, li = BH.free_space_path(tx, refs[r])
                bb, e, lo = BH.free_space_path(rx, refs[r])
                S = BH.scatter_matrix(parts, ki[None], -e[None], refs[r], 0.0, [li], [lo])[0, 0]
                ph = BH.translation_phase(ki[None], -e[None], delta)[:, 0, 0]
                ref += (abs(a) * abs(bb) * S) * np.exp(-2j * np.pi * f_abs * (li + lo) / D.C0)[None] * ph[:, None]
            errs.append(float(np.abs(body - ref).max() / np.abs(ref).max()))
            assert np.array_equal(o["src"], o["rx"])
        res["E"] = dict(rel_err_per_stop=errs)
        res["E_pass"] = bool(max(errs) <= TOL["E_rel"])
        print("E", res["E_pass"], errs, flush=True)
        bud.check(120)
        # ---------------- C, D, geometry, timing: real room
        man = json.loads((ROOT / "slam_out/v6_next/04_dataset_design/gpua_manifest.json").read_text())
        room = next(r for r in man["rooms"] if r["room"] == "proc_01")
        plan = {r["name"]: r for f in ("slam_out/spatial/plan.json", "slam_out/v6/e1/plan_proc.json")
                for r in json.loads((ROOT / f).read_text())["dev"]}
        with TemporaryDirectory(prefix="gpua_pf_", dir="D:/kiroshi_cache") as md:
            rt_ = HP.RoomTracer("proc_01", plan["proc_01"], "robot_side", md)
            scene = rt_.sc.scene
            geo = {}
            t_build = time.time()
            for name, xy in room["stops"].items():
                rx, g = rt_.geometry_check(np.asarray(xy, float))
                geo[name] = dict(rx=rx.tolist(), **g)
            from gpua_plan import route_frame                        # orthonormal frame (the plan's u, n are rounded)
            c = np.asarray(room["c"]); u, n = route_frame(room)
            errs = []
            for pw in np.asarray(room["positions_world"]):
                pr = np.array([(pw - c) @ u, (pw - c) @ n])
                errs.append(float(np.linalg.norm(c + pr[0] * u + pr[1] * n - pw)))
            geo["frame_roundtrip_m"] = max(errs)
            assert geo["frame_roundtrip_m"] <= 1e-9, geo["frame_roundtrip_m"]
            geo["tx"] = rt_.tx_pos.tolist()
            res["geometry"] = geo
            # C
            rt_.geometry_check(np.asarray(room["stops"]["c"], float))
            p = HP.solve(rt_.sc, 1_000_000, 1)
            R, T = list(scene.receivers), list(scene.transmitters)
            rows = HP.rows_of(p, R.index("rx"), T.index("tx"))
            H = rebuilt(rows, f_abs)
            c_abs = HP.arr(p.cfr(frequencies=rt_.sc.freqs, normalize_delays=False, out_type="numpy"))[R.index("rx"), 0, T.index("tx"), 0, 0]
            c_nrm = HP.arr(p.cfr(frequencies=rt_.sc.freqs, normalize_delays=True, out_type="numpy"))[R.index("rx"), 0, T.index("tx"), 0, 0]
            tmin = rows[:, 2].min()
            res["C"] = dict(n_paths=int(len(rows)), rel_abs=float(np.abs(H - c_abs).max() / np.abs(c_abs).max()),
                            rel_norm=float(np.abs(H * np.exp(2j * np.pi * f_abs * tmin) - c_nrm).max() / np.abs(c_nrm).max()))
            res["C_pass"] = bool(res["C"]["rel_abs"] <= TOL["C_rel"] and res["C"]["rel_norm"] <= TOL["C_rel"])
            print("C", res["C_pass"], res["C"], flush=True)
            bud.check(120)
            # D: reciprocity tx <-> torso point of position 0
            bp = np.r_[pw, 1.10]
            scene.add(srt.Receiver(name="bp", position=[float(v) for v in bp]))
            p = HP.solve(rt_.sc, 1_000_000, 1)
            R, T = list(scene.receivers), list(scene.transmitters)
            fwd = HP.rows_of(p, R.index("bp"), T.index("tx"))
            scene.remove("bp"); scene.remove("tx"); scene.remove("rx")
            scene.add(srt.Transmitter(name="bpsrc", position=[float(v) for v in bp]))
            scene.add(srt.Receiver(name="txrx", position=[float(v) for v in rt_.tx_pos]))
            p = HP.solve(rt_.sc, 1_000_000, 1)
            R, T = list(scene.receivers), list(scene.transmitters)
            rev = HP.rows_of(p, R.index("txrx"), T.index("bpsrc"))
            Hf, Hr = rebuilt(fwd, f_abs), rebuilt(rev, f_abs)
            res["D"] = dict(n_fwd=int(len(fwd)), n_rev=int(len(rev)), median_rel=float(np.median(np.abs(Hf - Hr) / np.abs(Hf))),
                            strongest_tau_diff_ns=float(abs(fwd[np.argmax(np.hypot(fwd[:, 0], fwd[:, 1])), 2] - rev[np.argmax(np.hypot(rev[:, 0], rev[:, 1])), 2]) * 1e9))
            res["D_pass"] = bool(res["D"]["median_rel"] <= TOL["D_med"] and res["D"]["strongest_tau_diff_ns"] <= TOL["D_tau_ns"])
            print("D", res["D_pass"], res["D"], flush=True)
            scene.remove("bpsrc"); scene.remove("txrx")
            scene.add(srt.Transmitter(name="tx", position=[float(v) for v in rt_.tx_pos]))
            scene.add(srt.Receiver(name="rx", position=[float(v) for v in np.r_[room["c"], 0.8]]))
            bud.check(120)
            # timing: one stop with all positions as body points (T + S solves)
            pts = HP.body_points(room["positions_world"])[1::3][:12]          # 12 torso points (chunk size used in GPU-A)
            t0 = time.time()
            o = rt_.trace_stop(np.asarray(room["stops"]["c"], float), pts, 1_000_000, 1, do_src=True)
            res["timing"] = dict(stop_T_plus_S_s=round(time.time() - t0, 2), n_points=int(len(pts)),
                                 paths_inc_median=float(np.median([len(r) for r in o["inc"]])),
                                 paths_out_median=float(np.median([len(r) for r in o["out"]])), build_s=round(time.time() - t_build, 2))
            print("timing", res["timing"], flush=True)
        res["all_pass"] = bool(res["A_pass"] and res["B_pass"] and res["C_pass"] and res["D_pass"] and res["E_pass"])
    (OUT / "preflight.json").write_text(json.dumps(res, indent=1))
    print("ALL PASS" if res["all_pass"] else "PREFLIGHT FAILED", flush=True)


if __name__ == "__main__":
    main()
