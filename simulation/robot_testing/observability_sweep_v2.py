"""Controlled simulator observability sweep, v2 (13 Dec 2026). Rules: slam_out/observability_sweep/rule_v2.txt.
Development links only (frozen in slam_out/observability_sweep/links.json); data-generation study, no model involved.

Per link and configuration, with IDENTICAL person position, breathing / micro-motion seed and robot position:
  occupied 2 s at the centre stop (4 segments), the MIRRORED partner position (matched left / right) 2 s, the empty
  channel, and - for the seed study - the same occupied render with another ray-sampling seed and an exact repeat.
Measured: valid paths, paths touching the person (Paths.objects), zero / exactly identical / nearly identical (1e-5)
occupied vs empty, static amplitude and static complex CFR separately, person-induced amplitude variation, person-induced
phase change, person power vs receiver noise (clean, simulated 2 % noise, measured ESP32 model), left-vs-right difference
vs same-position variability (another ray seed + ESP32 impairment draws), render time.

Configurations (one change at a time from the baseline):
  rays 100k / 200k (baseline) / 500k / 1M / 2M | depth 3 / 5 (baseline) / 8 / 10 | ray seed 1 / 2 / 3 |
  body: single box (baseline) vs 4 segments (torso, head, 2 legs) | material: ITU wood (baseline, eps_r ~2),
  muscle-like tissue (eps_r 52.7, sigma 1.74 S/m @ 2.45 GHz, Gabriel et al. 1996), average soft tissue (eps_r 38,
  sigma 1.3 S/m: ~2/3 muscle-equivalent, standard phantom value) | diffuse scattering on the person 0 / 0.2 / 0.5.

    python simulation/robot_testing/observability_sweep_v2.py run [--links 12] [--only rays]   (GPU)
    python simulation/robot_testing/observability_sweep_v2.py summary
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "simulation/robot_testing")]
from simulation import s3dis_robot_mission as sim  # noqa: E402

OUT = ROOT / "slam_out/observability_sweep"
TOL = 1e-5
BASE = dict(rays=200000, depth=5, seed=1, body="box", material="wood", scatter=0.0)
CARRIER = 2.462e9                                            # channel 11, as the original complex renders
CAND_A = dict(body="segments", material="tissue_average", scatter=0.2)
CAND_B = dict(body="box", material="tissue_muscle", scatter=0.5)          # v1's passing setting
MATERIALS = {"wood": None, "tissue_muscle": (52.7, 1.74), "tissue_average": (38.0, 1.3)}
SWEEPS = {   # in priority order: the GPU budget may stop the later ones
    "candidate A seeds": [dict(CAND_A, seed=k) for k in (1, 2, 3)],
    "candidate A rays": [dict(CAND_A, rays=r) for r in (500000, 1000000, 2000000)],
    "candidate B seeds": [dict(CAND_B, seed=k) for k in (1, 2, 3)],
    "candidate B rays": [dict(CAND_B, rays=r) for r in (500000, 1000000, 2000000)],
    "material": [dict(material=m) for m in MATERIALS],
    "body": [dict(body="box"), dict(body="segments")],
    "scatter": [dict(material="tissue_average", scatter=s) for s in (0.0, 0.2, 0.5)],
    "depth": [dict(depth=d) for d in (3, 8, 10)],
    "rays (wood)": [dict(rays=r) for r in (100000, 500000, 1000000, 2000000)],
    "seed (wood)": [dict(seed=s) for s in (2, 3)],
}
SEGMENTS = [  # (size xyz m, offset from the body centre xy (lateral along the box's long side), centre height z)
    ((0.36, 0.22, 0.60), (0.0, 0.0), 1.15), ((0.18, 0.18, 0.22), (0.0, 0.0), 1.58),
    ((0.14, 0.14, 0.85), (-0.10, 0.0), 0.43), ((0.14, 0.14, 0.85), (0.10, 0.0), 0.43)]


def material(rt, cfg, name):
    from sionna.rt import RadioMaterial
    if cfg["material"] == "wood":
        return rt.ITURadioMaterial(name=name, itu_type="wood", thickness=0.08, scattering_coefficient=cfg["scatter"])
    eps, sig = MATERIALS[cfg["material"]]
    return RadioMaterial(name=name, relative_permittivity=eps, conductivity=sig, thickness=0.24, scattering_coefficient=cfg["scatter"])


class Scene:
    def __init__(self, rt, link, cfg, mesh_dir):
        plan = json.loads((ROOT / "slam_out/spatial/plan.json").read_text())
        self.room = next(r for r in plan["dev"] if r["name"] == link["room"])
        self.rt, self.cfg = rt, cfg
        self.win = sim.load_window(self.room["area"], self.room["window"])
        walls, furn = sim.scene_boxes(self.win)
        self.scene, movers = sim.build_scene(rt, Path(mesh_dir), self.win, walls, furn, with_human=1,
                                             wall_material=self.room["wall_material"])
        self.scene.frequency = CARRIER                          # 13 Dec fix: the original complex renders used 2.462 GHz
        box, self.zb = movers[sim.human_names(1)[0]]
        self.far = self.win.origin + self.win.size / 2 + np.array([sim.AWAY, 0.0])
        if cfg["body"] == "box":
            box.radio_material = material(rt, cfg, "human_mat_v2")
            self.parts = [(box, (0.0, 0.0), self.zb)]
        else:
            box.position = [float(self.far[0]), float(self.far[1]), self.zb]      # the single box is parked away
            self.parts = []
            for k, (size, off, z) in enumerate(SEGMENTS):
                mesh = rt.write_box_obj(Path(mesh_dir) / f"seg{k}.obj", size)
                obj = rt.SceneObject(fname=mesh, name=f"seg{k}", radio_material=material(rt, cfg, f"seg_mat{k}"),
                                     position=[float(self.far[0]), float(self.far[1]), z])
                self.scene.add(obj)
                self.parts.append((obj, off, z))
        self.human_ids = {int(o.object_id) for o, _, _ in self.parts}
        txy = self.room["tx"][link["tx_key"]]
        self.scene.add(rt.Transmitter(name="tx", position=[float(txy[0]), float(txy[1]), sim.TX_HEIGHT]))
        c = self.room["stops"][1]
        self.scene.add(rt.Receiver(name="rx", position=[float(c[0]), float(c[1]), sim.RX_HEIGHT]))
        robot, zr = movers["robot"]
        robot.position = [float(c[0]), float(c[1]), zr]
        self.solver = rt.PathSolver(deterministic=True)
        self.freqs = rt.subcarrier_frequencies(sim.SUBCARRIERS, sim.SPACING_HZ)

    def place(self, xy, vel):
        for obj, off, z in self.parts:
            p = [float(self.far[0]), float(self.far[1]), z] if xy is None else [float(xy[0] + off[0]), float(xy[1] + off[1]), z]
            obj.position = p
            obj.velocity = [0.0, 0.0, 0.0] if xy is None else [float(vel[0]), float(vel[1]), 0.0]

    def trace(self, steps, seed):
        p = self.solver(scene=self.scene, max_depth=self.cfg["depth"], samples_per_src=self.cfg["rays"], los=True,
                        specular_reflection=True, diffuse_reflection=self.cfg["scatter"] > 0, refraction=True, seed=seed)
        cfr = p.cfr(frequencies=self.freqs, sampling_frequency=100, num_time_steps=steps, out_type="numpy")[0, 0, 0, 0]
        obj = np.asarray(p.objects.numpy() if hasattr(p.objects, "numpy") else p.objects)
        valid = np.asarray(p.valid.numpy() if hasattr(p.valid, "numpy") else p.valid).reshape(-1).astype(bool)
        obj = obj.reshape(obj.shape[0], -1)[:, :valid.size]
        touch = np.isin(obj, list(self.human_ids)).any(0) & valid
        return cfr, int(valid.sum()), int(touch.sum())

    def observe(self, person, micro, seed, k0=1200, n=200, detail=False):
        """n packets starting at packet k0 of the ORIGINAL micro-motion trajectory (centre stop c starts at 12 s), in
        50-packet segments exactly like the original renderer."""
        out, paths, touch = [], [], []
        for j in range(0, n, 50):
            k = k0 + j
            if person is None:
                self.place(None, None)
            else:
                self.place(np.asarray(person) + micro[k], (micro[k + 10] - micro[k]) / 0.1)
            c, nv, t = self.trace(50, seed)
            out.append(c)
            paths.append(nv)
            touch.append(t)
        if detail:
            return np.concatenate(out), paths, touch
        return np.concatenate(out), int(np.median(paths)), int(np.median(touch))


def original(link, plan):
    """The link's original scenario index in the rendered list (matched + empty, rep 0), its breathing trajectory
    (seed [room seed, index, 7], as complex_csi_study.render_room) and the matching empty scenario index."""
    import spatial_feasibility as sf
    room = next(r for r in plan["dev"] if r["name"] == link["room"])
    scen = [x for x in sf.scenarios(room) if x["kind"] in ("matched", "empty")]
    i = next(k for k, x in enumerate(scen) if x["kind"] == "matched" and x["tx_key"] == link["tx_key"]
             and x["label"] == link["label"] and x["rep"] == 0)
    j = next(k for k, x in enumerate(scen) if x["kind"] == "matched" and x["tx_key"] == link["tx_key"]
             and x["label"] == 1 - link["label"] and x["rep"] == 0)
    e = next(k for k, x in enumerate(scen) if x["kind"] == "empty" and x["tx_key"] == link["tx_key"] and x["rep"] == 0)
    micro = sim.micro_motion(60 * 100, np.random.default_rng([room["seed"], i, 7]), 0.01)
    return room, i, j, e, micro, scen[j]["person"]


def stats(occ, emp, partner, occ_seed, rng, emp_seed=None):
    from complex_csi_study import esp32_impair
    a = np.abs(occ)
    e = np.abs(emp)
    zero = not a.any()
    diff = float(np.abs(occ - emp[None]).max() / (e.mean() + 1e-12))
    exact = bool(np.array_equal(occ, np.broadcast_to(emp, occ.shape)))
    amp_var = float(np.median(a.std(0) / (a.mean(0) + 1e-12))) if not zero else 0.0
    cplx_static = bool(np.abs(occ - occ[:1]).max() <= 1e-12 * (np.abs(occ).mean() + 1e-30))
    phase = float(np.median(np.abs(np.angle(occ * np.conj(emp[None]))))) if not zero else 0.0
    p_h = float(np.mean(np.abs(occ - emp[None]) ** 2))
    p_e = float(np.mean(e ** 2))
    shape = lambda h: (np.abs(h).mean(0) / (np.abs(h).mean() + 1e-12))
    lr_clean = float(np.abs(occ - partner).max() / (np.abs(partner).mean() + 1e-12))
    same_pos = float(np.abs(occ - occ_seed).max() / (np.abs(occ_seed).mean() + 1e-12)) if occ_seed is not None else None
    effect_other_seed = (float(np.abs(occ_seed - emp_seed[None]).max() / (np.abs(emp_seed).mean() + 1e-12))
                         if occ_seed is not None and emp_seed is not None else None)
    draws = lambda h: np.stack([shape(esp32_impair(h, rng)) for _ in range(8)])
    L, R = draws(occ), draws(partner)
    sd = np.sqrt(0.5 * (L.var(0) + R.var(0))) + 1e-9
    return dict(zero=zero, exactly_identical=exact, nearly_identical=bool(diff < TOL), static_amplitude=bool(amp_var < TOL),
                static_complex=cplx_static, person_effect=diff, amplitude_variation=amp_var, phase_change_rad=phase,
                person_power_over_2pct_noise_db=(round(10 * np.log10(p_h / (p_e * 0.02 ** 2) + 1e-30), 2) if p_e > 0 else None),  # empty CFR all zero -> undefined
                left_right_clean=lr_clean, same_position_other_seed=same_pos, person_effect_other_seed_matched_empty=effect_other_seed,
                left_right_dprime_esp32=float(np.median(np.abs(L.mean(0) - R.mean(0)) / sd)))


def run(args):
    import os
    from simulation.robot_testing import sionna_robot_experiment as rt
    links = json.loads((OUT / "links.json").read_text())[:args.links]
    plan = json.loads((ROOT / "slam_out/spatial/plan.json").read_text())
    budget_s, t_start = float(os.environ.get("SWEEP_BUDGET_MIN", "100")) * 60, perf_counter()
    over = lambda: perf_counter() - t_start > budget_s
    if not args.only or args.only == "repro":
        repro(rt, links, plan, over)
    res_path = OUT / "results_v2.jsonl"
    done = set()
    if res_path.is_file():
        done = {(r["link"], r["sweep"], json.dumps(r["cfg"], sort_keys=True)) for r in map(json.loads, res_path.read_text().splitlines())}
    for sname, changes in SWEEPS.items():
        if args.only and sname != args.only:
            continue
        for ch in changes:
            cfg = dict(BASE, **ch)
            for li, link in enumerate(links):
                if over():                                       # 13 Dec fix: budget checked per link
                    print("BUDGET STOP before", sname, ch, "link", li, flush=True)
                    summary(args)
                    return
                key = (li, sname, json.dumps(cfg, sort_keys=True))
                if key in done:
                    continue
                room, i, j, e, micro, partner = original(link, plan)    # original breathing, identical everywhere
                t0 = perf_counter()
                with TemporaryDirectory(prefix="obs2_", dir="D:/kiroshi_cache") as md:
                    sc = Scene(rt, link, cfg, md)
                    occ, n_paths, n_touch = sc.observe(link["person"], micro, cfg["seed"])
                    t_occ = perf_counter() - t0
                    occ_seed = sc.observe(link["person"], micro, cfg["seed"] + 100)[0]
                    occ_repeat = sc.observe(link["person"], micro, cfg["seed"])[0]
                    par = sc.observe(partner, micro, cfg["seed"])[0]          # partner position, SAME breathing
                    sc.place(None, None)
                    emp = sc.trace(1, cfg["seed"])[0][0]
                    emp_seed = sc.trace(1, cfg["seed"] + 100)[0][0]           # matched empty for the other ray seed
                r = stats(occ, emp, par, occ_seed, np.random.default_rng(li), emp_seed)
                r.update(link=li, room=link["room"], group=link["group"], sweep=sname, cfg=cfg, carrier_hz=CARRIER,
                         window="centre stop, packets 1200-1400 of the original breathing trajectory", valid_paths=n_paths,
                         paths_touching_person=n_touch, repeat_bit_identical=bool(np.array_equal(occ, occ_repeat)),
                         seconds_per_2s=round(t_occ, 2))
                with open(res_path, "a") as f:
                    f.write(json.dumps(r) + "\n")
                print(sname, ch, li, link["group"][:6], f"touch {n_touch}/{n_paths} effect {r['person_effect']:.1e} "
                      f"(other seed {r['person_effect_other_seed_matched_empty']:.1e}) LR {r['left_right_clean']:.1e} "
                      f"d' {r['left_right_dprime_esp32']:.2f} ({r['seconds_per_2s']} s)", flush=True)
    summary(args)


def repro(rt, links, plan, over):
    """Stage 0: (a) re-render each link's ORIGINAL 10 s centre observation with the original settings (wood box, 200k
    rays, depth 5, seed 1, 2.462 GHz, original breathing) and compare it with the cached CFR; (b) discontinuity probe:
    per 0.5 s segment the person effect vs the cached empty CFR, valid paths and paths touching the person; the same
    positions with the body frozen; +-1 / 5 mm displacements and ray seed 2 at the first segment whose effect toggles."""
    out_path = OUT / "repro_v2.jsonl"
    done = {json.loads(x)["link"] for x in out_path.read_text().splitlines()} if out_path.is_file() else set()
    for li, link in enumerate(links):
        if li in done:
            continue
        if over():
            print("BUDGET STOP in repro at link", li, flush=True)
            return
        room, i, j, e, micro, partner = original(link, plan)
        cache = np.load(f"D:/kiroshi_cache/complex_csi/sim_v1/{link['room']}_2.462.npz", allow_pickle=True)["cfr"]
        orig, emp0 = cache[i, 1, 0], cache[e, 1, 0][0]
        cfg = dict(BASE)
        with TemporaryDirectory(prefix="obs2r_", dir="D:/kiroshi_cache") as md:
            sc = Scene(rt, link, cfg, md)
            occ, paths, touch = sc.observe(link["person"], micro, 1, k0=1200, n=1000, detail=True)
            seg_eff = [float(np.abs(occ[k:k + 50] - emp0[None]).max() / (np.abs(emp0).mean() + 1e-12)) for k in range(0, 1000, 50)]
            on = [x >= TOL for x in seg_eff]
            frozen = []
            for k in range(0, 1000, 50):                  # body frozen at each segment position (no velocity)
                sc.place(np.asarray(link["person"]) + micro[1200 + k], np.zeros(2))
                c, _, t = sc.trace(1, 1)
                frozen.append((float(np.abs(c[0] - emp0).max() / (np.abs(emp0).mean() + 1e-12)), t))
            toggle = next((k for k in range(1, len(on)) if on[k] != on[k - 1]), None)
            probe = {}
            if toggle is not None:
                base = np.asarray(link["person"]) + micro[1200 + 50 * toggle]
                for name, d in (("-5 mm", -0.005), ("-1 mm", -0.001), ("0", 0.0), ("+1 mm", 0.001), ("+5 mm", 0.005)):
                    sc.place(base + np.array([d, 0.0]), np.zeros(2))
                    c, _, t = sc.trace(1, 1)
                    probe[name] = (float(np.abs(c[0] - emp0).max() / (np.abs(emp0).mean() + 1e-12)), t)
                sc.place(base, np.zeros(2))
                c, _, t = sc.trace(1, 2)
                probe["ray seed 2"] = (float(np.abs(c[0] - emp0).max() / (np.abs(emp0).mean() + 1e-12)), t)
        rec = dict(link=li, room=link["room"], group=link["group"],
                   reproduction_max_rel_diff_vs_cache=float(np.abs(occ - orig).max() / (np.abs(orig).mean() + 1e-12)),
                   window_effects_2s=[max(seg_eff[k:k + 4]) for k in range(0, 20, 4)], segment_effects=seg_eff,
                   segment_valid_paths=paths, segment_paths_touching_person=touch,
                   frozen_effect_and_touching=frozen, toggle_segment=toggle, displacement_probe=probe)
        with open(out_path, "a") as f:
            f.write(json.dumps(rec) + "\n")
        print("repro", li, link["group"][:6], f"vs cache {rec['reproduction_max_rel_diff_vs_cache']:.1e}",
              "2 s windows", [f"{x:.1e}" for x in rec["window_effects_2s"]], "touching", touch[:8], "probe", probe, flush=True)


def summary(args):
    rows = [json.loads(x) for x in (OUT / "results_v2.jsonl").read_text().splitlines()]
    out = {}
    for r in rows:
        changed = ", ".join(f"{a}={b}" for a, b in r["cfg"].items() if BASE.get(a) != b)
        k = f"{r['sweep']}: {changed or 'baseline'}"
        out.setdefault(k, []).append(r)
    table = {}
    for k, R in out.items():
        w = [r for r in R if r["group"].startswith("weak")]
        s = [r for r in R if r["group"].startswith("strong")]
        table[k] = dict(
            links=len(R), seconds_per_2s=round(float(np.median([r["seconds_per_2s"] for r in R])), 2),
            paths_touching_person_median=float(np.median([r["paths_touching_person"] for r in R])),
            presence_unobservable_weak=f"{sum(r['nearly_identical'] or r['zero'] or r['static_amplitude'] for r in w)}/{len(w)}",
            presence_unobservable_strong=f"{sum(r['nearly_identical'] or r['zero'] or r['static_amplitude'] for r in s)}/{len(s)}",
            exactly_identical=sum(r["exactly_identical"] for r in R), static_complex=sum(r["static_complex"] for r in R),
            median_person_power_over_noise_db=(float(np.median([r["person_power_over_2pct_noise_db"] for r in R if r["person_power_over_2pct_noise_db"] is not None]))
                                               if any(r["person_power_over_2pct_noise_db"] is not None for r in R) else None),
            empty_channel_all_zero=sum(r["person_power_over_2pct_noise_db"] is None for r in R),
            lr_exceeds_seed_variability=f"{sum((r['same_position_other_seed'] or 0) < r['left_right_clean'] for r in R)}/{len(R)}",
            lr_dprime_esp32_gt_1=f"{sum(r['left_right_dprime_esp32'] > 1 for r in R)}/{len(R)}",
            repeat_bit_identical=all(r["repeat_bit_identical"] for r in R))
    (OUT / "summary_v2.json").write_text(json.dumps(table, indent=1) + "\n")
    print(json.dumps(table, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=("run", "summary"))
    ap.add_argument("--links", type=int, default=12)
    ap.add_argument("--only", default="")
    args = ap.parse_args()
    {"run": run, "summary": summary}[args.mode](args)


if __name__ == "__main__":
    main()
