"""E2 pilots Phase 1 (GPU): body-model convergence (G at 2M / 4M) and E-vs-G sensitivity renders.
Design: slam_out/v6/e2_pilots/PILOT_DESIGN_FROZEN.md. Ledger: slam_out/v6/e2_pilots/GPU_LEDGER.jsonl (95 min total).

    python simulation/robot_testing/e2p_body.py conv              # G 2M seeds 1/101 (6 links), 4M seed 1 (4 links)
    python simulation/robot_testing/e2p_body.py sens <G_rays>     # E and G on 6 Phase-2 rooms, mirrored pair, 3 windows
"""
import atexit, json, sys, time
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "simulation/robot_testing")]
OUT = ROOT / "slam_out/v6/e2_pilots"
LEDGER = OUT / "GPU_LEDGER.jsonl"
CAP_S = 5580.0
CACHE = Path("D:/kiroshi_cache/v6_e2p")
G_LABEL = "G centreline d10 muscle cross-plates + edge diffraction"
E_LABEL = "E centreline d10"
T0 = time.time()


def gpu_used():
    if not LEDGER.is_file():
        return 0.0
    return sum(json.loads(l)["seconds"] for l in LEDGER.read_text().splitlines() if l.strip())


def start_ledger(tag, est_s):
    used = gpu_used()
    if used + est_s > CAP_S:
        raise SystemExit(f"refused: ledger {used:.0f} s + estimate {est_s:.0f} s > cap {CAP_S:.0f} s")

    def done():
        with open(LEDGER, "a") as f:
            f.write(json.dumps(dict(kind="process", tag=tag, start=time.strftime("%F %T", time.localtime(T0)),
                                    seconds=round(time.time() - T0, 1))) + "\n")
    atexit.register(done)
    return used


def left():
    return CAP_S - gpu_used() - (time.time() - T0)


def conv():
    import observability_sweep_v2 as v2
    import v6_geometry_audit as g
    from simulation.robot_testing import sionna_robot_experiment as rt
    links = json.loads((ROOT / "slam_out/observability_sweep/links.json").read_text())
    plan = json.loads((ROOT / "slam_out/spatial/plan.json").read_text())
    out = CACHE / "conv"
    out.mkdir(parents=True, exist_ok=True)
    log = open(OUT / "body_conv.jsonl", "a")
    jobs = [(2000000, 1, li) for li in (0, 2, 4, 6, 8, 10)] + [(2000000, 101, li) for li in (0, 2, 4, 6, 8, 10)] + \
           [(4000000, 1, li) for li in (0, 4, 6, 10)]
    for rays, seed, li in jobs:
        f = out / f"conv_G_r{rays}_s{seed}_link{li:02d}.npz"
        if f.is_file():
            continue
        if left() < (60 if rays == 2000000 else 110):
            print("BUDGET STOP before", rays, seed, li, flush=True); break
        link = links[li]
        rm, i, j, e, micro, partner = v2.original(link, plan)
        cfg = dict(g._cfg_of(G_LABEL), rays=rays)
        t0 = time.time()
        with TemporaryDirectory(prefix="e2pconv_", dir="D:/kiroshi_cache") as md:
            sc = g.Scene6(rt, link, cfg, md)
            tb = time.time() - t0
            res = {}
            for w, k0 in ((0, 1200), (2, 1600)):
                res[f"occ{w}"], paths, touch = sc.observe(link["person"], micro, seed, k0=k0, n=200, detail=True)
                res[f"par{w}"] = sc.observe(partner, micro, seed, k0=k0, n=200)[0]
            sc.place(None, None)
            res["emp"] = sc.trace(1, seed)[0][0]
        np.savez_compressed(f, **res)
        rec = dict(link=li, rays=rays, seed=seed, seconds=round(time.time() - t0, 1), build_s=round(tb, 1),
                   traces=17, touching_paths_median=float(np.median(touch)))
        log.write(json.dumps(rec) + "\n"); log.flush()
        print(rec, flush=True)


def sens(g_rays):
    import v6_geometry_audit as g
    from simulation.robot_testing import sionna_robot_experiment as rt
    from e1_missions import motion_track
    M = json.loads((OUT / "POSITION_MANIFEST.json").read_text())
    rooms = [r for r in M["rooms"] if r["source"] == "s3dis"][:3] + [r for r in M["rooms"] if r["source"] == "procedural"][:3]
    plan = {r["name"]: r for f in ("slam_out/spatial/plan.json", "slam_out/v6/e1/plan_proc.json")
            for r in json.loads((ROOT / f).read_text())["dev"]}
    out = CACHE / "sens"
    out.mkdir(parents=True, exist_ok=True)
    log = open(OUT / "body_sens.jsonl", "a")
    cfgs = [("E", dict(g._cfg_of(E_LABEL), rays=1000000, seg=50))]
    if g_rays != "none":                                   # frozen rule: G only if converged at <= 2M
        cfgs.append(("G", dict(g._cfg_of(G_LABEL), rays=int(g_rays), seg=50)))
    for cname, cfg in cfgs:
        for ro in rooms:
            f = out / f"sens_{cname}_r{cfg['rays']}_{ro['room']}.npz"
            if f.is_file():
                continue
            est = 25 if cname == "E" else 0.67 * cfg["rays"] / 1e6 * 166 + 25
            if left() < est:
                print("BUDGET STOP before", cname, ro["room"], flush=True); break
            room = plan[ro["room"]]
            pair = [p for p in ro["positions"] if p["origin"] == "E1_stage1"]
            t0 = time.time()
            res = {}
            with TemporaryDirectory(prefix="e2psens_", dir="D:/kiroshi_cache") as md:
                sc = g.Scene6(rt, dict(room=ro["room"], tx_key="robot_side", room_dict=room), cfg, md)
                n = max(w["packets"][1] for w in ro["windows"]) + 20
                for pi, p in enumerate(pair):
                    track = motion_track("B", n, p["seed"])                  # breathing for both members (matched)
                    for wi, w in enumerate(ro["windows"]):
                        sc.move_receiver(room["stops"][w["stop"]])
                        a, b = w["packets"]
                        res[f"p{pi}_w{wi}_s1"] = sc.observe(p["world"], track, 1, k0=a, n=b - a, seg=50)[0]
                        if wi == 1:
                            res[f"p{pi}_w{wi}_s101"] = sc.observe(p["world"], track, 101, k0=a, n=b - a, seg=50)[0]
                for wi, w in enumerate(ro["windows"]):
                    sc.move_receiver(room["stops"][w["stop"]])
                    sc.place(None, None)
                    res[f"emp_w{wi}_s1"] = sc.trace(1, 1)[0][0]
                    if wi == 1:
                        res[f"emp_w{wi}_s101"] = sc.trace(1, 101)[0][0]
            np.savez_compressed(f, side=np.array([p["route"][0] > 0 for p in pair]), route=np.array([p["route"] for p in pair]),
                                stops_route=np.array(ro["stops_route"]), **res)
            rec = dict(config=cname, rays=cfg["rays"], room=ro["room"], seconds=round(time.time() - t0, 1), traces=166)
            log.write(json.dumps(rec) + "\n"); log.flush()
            print(rec, flush=True)


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "conv":
        start_ledger("phase1 conv G 2M/4M", 600)
        conv()
    elif mode == "sens":
        start_ledger(f"phase1 sens E + G {sys.argv[2]}", 900)
        sens(sys.argv[2])
