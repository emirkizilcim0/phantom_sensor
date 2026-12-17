"""Simulator observability sweep (13 Dec 2026). Rule: slam_out/observability_sweep/rule.txt. Development rooms only.
Renders ONE occupied observation (2 s at the centre stop c, breathing / micro-motion) and the matching empty observation
per link and per setting; changes one rendering setting at a time. Data-generation study only - no model involved.

    python simulation/robot_testing/observability_sweep.py pick      (CPU: choose 6 weak + 6 strong links)
    python simulation/robot_testing/observability_sweep.py run [--only S0] [--links 1]   (GPU)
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
SETTINGS = {
    "S0 baseline": dict(rays=200000, depth=5, diffuse=False, tissue=False),
    "S1 rays 1M": dict(rays=1000000, depth=5, diffuse=False, tissue=False),
    "S2 depth 8": dict(rays=200000, depth=8, diffuse=False, tissue=False),
    "S3 diffuse human": dict(rays=200000, depth=5, diffuse=True, tissue=False),
    "S4 tissue human": dict(rays=200000, depth=5, diffuse=False, tissue=True),
    "S5 tissue + diffuse": dict(rays=200000, depth=5, diffuse=True, tissue=True),
}


def pick(args):
    """6 links identical-or-static at c and 6 strong at c (baseline complex renders), spread over rooms."""
    weak, strong = [], []
    for f in sorted(Path("D:/kiroshi_cache/complex_csi/sim_v1").glob("dev_*_2.462.npz")):
        d = np.load(f, allow_pickle=True)
        meta = json.loads(str(d["meta"]))
        cfr, sc = d["cfr"][:, 1, 0], meta["scenarios"]
        emp = {s["tx_key"]: i for i, s in enumerate(sc) if s["kind"] == "empty" and s["rep"] == 0}
        for i, s in enumerate(sc):
            if s["kind"] != "matched" or s["rep"] != 0:
                continue
            h, h0 = cfr[i], cfr[emp[s["tx_key"]]]
            eff = float(np.abs(h - h0).max() / (np.abs(h0).mean() + 1e-12))
            rel = float(np.median(np.abs(h).std(0) / (np.abs(h).mean(0) + 1e-12)))
            link = dict(room=meta["room"]["name"], tx_key=s["tx_key"], label=s["label"], person=s["person"], effect=eff, variation=rel)
            if eff < TOL or rel < TOL:
                weak.append(link)
            elif rel >= 0.02:
                strong.append(link)
    pick_spread = lambda L: [sorted([x for x in L if x["room"] == r], key=lambda x: x["effect"])[0] for r in sorted({x["room"] for x in L})][:6]
    links = [dict(x, group="weak at baseline") for x in pick_spread(weak)] + [dict(x, group="strong at baseline") for x in pick_spread(strong)]
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "links.json").write_text(json.dumps(links, indent=1) + "\n")
    print(len(links), "links:", [(x["room"], x["group"], f"{x['effect']:.1e}") for x in links])


def render_link(link, setting, rt, mesh_root):
    plan = json.loads((ROOT / "slam_out/spatial/plan.json").read_text())
    room = next(r for r in plan["dev"] if r["name"] == link["room"])
    win = sim.load_window(room["area"], room["window"])
    walls, furn = sim.scene_boxes(win)
    out = {}
    with TemporaryDirectory(prefix="obs_", dir=mesh_root) as md:
        scene, movers = sim.build_scene(rt, Path(md), win, walls, furn, with_human=1, wall_material=room["wall_material"])
        body, zb = movers[sim.human_names(1)[0]]
        if setting["tissue"]:
            from sionna.rt import RadioMaterial
            body.radio_material = RadioMaterial(name="tissue_mat", relative_permittivity=52.7, conductivity=1.74, thickness=0.24,
                                                scattering_coefficient=0.5 if setting["diffuse"] else 0.0)
        elif setting["diffuse"]:
            body.radio_material = rt.ITURadioMaterial(name="human_scatter", itu_type="wood", thickness=0.08, scattering_coefficient=0.5)
        txy = room["tx"][link["tx_key"]]
        scene.add(rt.Transmitter(name="tx", position=[float(txy[0]), float(txy[1]), sim.TX_HEIGHT]))
        c = room["stops"][1]
        scene.add(rt.Receiver(name="rx", position=[float(c[0]), float(c[1]), sim.RX_HEIGHT]))
        robot, zr = movers["robot"]
        robot.position = [float(c[0]), float(c[1]), zr]
        solver = rt.PathSolver(deterministic=True)
        freqs = rt.subcarrier_frequencies(sim.SUBCARRIERS, sim.SPACING_HZ)
        micro = sim.micro_motion(400, np.random.default_rng(5), 0.01)
        base = np.asarray(link["person"], float)

        def trace(steps):
            p = solver(scene=scene, max_depth=setting["depth"], samples_per_src=setting["rays"], los=True, specular_reflection=True,
                       diffuse_reflection=setting["diffuse"], refraction=True, seed=1)
            return p.cfr(frequencies=freqs, sampling_frequency=100, num_time_steps=steps, out_type="numpy")[0, 0, 0, 0]
        t0 = perf_counter()
        occ = []
        for j in range(0, 200, 50):
            h = base + micro[j]
            v = (micro[j + 10] - micro[j]) / 0.1
            body.position, body.velocity = [float(h[0]), float(h[1]), zb], [float(v[0]), float(v[1]), 0.0]
            occ.append(trace(50))
        occ = np.concatenate(occ)
        t_occ = perf_counter() - t0
        far = win.origin + win.size / 2 + np.array([sim.AWAY, 0.0])
        body.position, body.velocity = [float(far[0]), float(far[1]), zb], [0.0, 0.0, 0.0]
        emp = trace(1)[0]
    a = np.abs(occ)
    eff = float(np.abs(occ - emp[None]).max() / (np.abs(emp).mean() + 1e-12))
    rel = float(np.median(a.std(0) / (a.mean(0) + 1e-12))) if a.any() else 0.0
    cat = "zero" if not a.any() else ("identical" if eff < TOL else ("static" if rel < TOL else ("weak" if rel < 0.02 else "strong")))
    return dict(effect=eff, variation=rel, category=cat, seconds_per_2s=round(t_occ, 2), empty_mean_abs=float(np.abs(emp).mean()))


def run(args):
    from simulation.robot_testing import sionna_robot_experiment as rt
    links = json.loads((OUT / "links.json").read_text())[:args.links]
    settings = {k: v for k, v in SETTINGS.items() if not args.only or k.startswith(args.only)}
    res_path = OUT / ("results_smoke.jsonl" if args.links < 12 else "results.jsonl")
    done = set()
    if res_path.is_file():
        done = {(r["link"], r["setting"]) for r in map(json.loads, res_path.read_text().splitlines())}
    for li, link in enumerate(links):
        for name, st in settings.items():
            if (li, name) in done:
                continue
            r = render_link(link, st, rt, Path("D:/kiroshi_cache"))
            r.update(link=li, room=link["room"], group=link["group"], setting=name)
            with open(res_path, "a") as f:
                f.write(json.dumps(r) + "\n")
            print(li, link["group"], name, r["category"], f"effect {r['effect']:.2e} variation {r['variation']:.2e} ({r['seconds_per_2s']} s)", flush=True)
    summarise(res_path)


def summarise(path):
    rows = [json.loads(x) for x in Path(path).read_text().splitlines()]
    out = {}
    base_t = np.median([r["seconds_per_2s"] for r in rows if r["setting"] == "S0 baseline"]) if any(r["setting"] == "S0 baseline" for r in rows) else None
    base_eff = {r["link"]: r["effect"] for r in rows if r["setting"] == "S0 baseline"}
    for name in SETTINGS:
        R = [r for r in rows if r["setting"] == name]
        if not R:
            continue
        w = [r for r in R if r["group"] == "weak at baseline"]
        s = [r for r in R if r["group"] == "strong at baseline"]
        gain = [r["effect"] / max(base_eff.get(r["link"], np.nan), 1e-12) for r in w if r["link"] in base_eff]
        o = dict(weak_still_identical_or_static=f"{sum(r['category'] in ('identical', 'static', 'zero') for r in w)}/{len(w)}",
                 weak_categories=[r["category"] for r in w], strong_categories=[r["category"] for r in s],
                 weak_median_effect=float(np.median([r["effect"] for r in w])) if w else None,
                 weak_median_gain_vs_baseline=float(np.median(gain)) if gain else None,
                 time_vs_baseline=round(float(np.median([r["seconds_per_2s"] for r in R]) / base_t), 2) if base_t else None)
        o["candidate_fix"] = bool(w and s and sum(r["category"] in ("identical", "static", "zero") for r in w) <= 2
                                  and (o["weak_median_gain_vs_baseline"] or 0) >= 10 and not any(r["category"] == "identical" for r in s)
                                  and (o["time_vs_baseline"] or 99) <= 3)
        out[name] = o
    (OUT / "summary.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=("pick", "run", "summary"))
    ap.add_argument("--only", default="")
    ap.add_argument("--links", type=int, default=12)
    args = ap.parse_args()
    {"pick": pick, "run": run, "summary": lambda a: summarise(OUT / "results.jsonl")}[args.mode](args)


if __name__ == "__main__":
    main()
