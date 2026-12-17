"""E1 renderer (v6). Default = the APPROVED STAGE 1 only (user approval 14 Dec 2026), with enforced settings:
corrected centre-line geometry (v6-centreline-2), configuration E (wood box person, no diffuse, no diffraction),
depth 10, 1,000,000 rays, 10-packet (0.1 s) segments, ray seed 1, Stage-1 missions only (matched B/L moving-receiver
missions + empty missions of manifest.json and manifest_proc.json). The manifests' SHA-256 are frozen in
slam_out/v6/e1/stage1_lock.json (`--freeze`); rendering aborts if they changed. Stage 2 missions cannot be rendered
by this path. Output: D:/kiroshi_cache/v6_e1/stage1_E_v6-centreline-2_r1000000_s1_seg10/ (datasets live on D:).

Per mission: complex CFR [3, 1000, 52] of the three listening windows, the robot at each window's stop, the person on
its continuous mission trajectory (packet index = mission time). One scene build per (room, transmitter).

    python simulation/robot_testing/e1_render.py --freeze           # write the lock (before rendering)
    python simulation/robot_testing/e1_render.py --budget-h 5.9     # render Stage 1 (resumable)
    python simulation/robot_testing/e1_render.py --verify           # check every output file
    python simulation/robot_testing/e1_render.py --diagnostic --tag _x --manifest M --rays R --seg S --limit N
                                                                    # timing / debugging only, never into Stage 1
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "simulation/robot_testing")]
OUT = Path("D:/kiroshi_cache/v6_e1")
E1 = ROOT / "slam_out/v6/e1"
STAGE1 = dict(config="E centreline d10", geometry="centreline", depth=10, rays=1_000_000, seg=10, ray_seed=1,
              body="box", material="wood", scatter=0.0, diffraction=False)
STAGE1_DIR = OUT / "stage1_E_v6-centreline-2_r1000000_s1_seg10"
MANIFESTS = (("s3dis", E1 / "manifest.json"), ("procedural", E1 / "manifest_proc.json"))
EXPECTED = {"s3dis": 224, "procedural": 460}            # 176 + 48 empty; 364 + 96 empty


def is_stage1(s):
    return s["kind"] == "empty" or (s["kind"] == "matched" and s["mode"] == "moving" and s["motion"] in ("B", "L"))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def stage1_missions():
    out = []
    for src, f in MANIFESTS:
        for i, s in enumerate(json.loads(f.read_text())["scenario_list"]):
            if is_stage1(s):
                out.append((src, i, s))
    return out


def key(src, i, s):
    return f"{src}_{i:04d}_{s['room']}_{s['tx_key']}_{s['kind']}_{s['motion']}_{s['mode']}"


def check_cfg(g):
    cfg = dict(g._cfg_of(STAGE1["config"]), rays=STAGE1["rays"], seg=STAGE1["seg"])
    assert cfg["geometry"] == STAGE1["geometry"] and cfg["depth"] == STAGE1["depth"], cfg
    assert cfg.get("scatter", 0.0) == 0.0 and not cfg.get("diffraction", False), cfg
    assert cfg.get("body", "box") == "box" and cfg.get("material", "wood") == "wood", cfg
    assert g.RADIO_GEOMETRY_VERSION == "v6-centreline-2", g.RADIO_GEOMETRY_VERSION
    return cfg


def freeze():
    import v6_geometry_audit as g
    mis = stage1_missions()
    counts = {src: sum(1 for m in mis if m[0] == src) for src, _ in MANIFESTS}
    assert counts == EXPECTED, counts
    lock = dict(created="14 Dec 2026", settings=STAGE1, version=g.RADIO_GEOMETRY_VERSION, cfg=check_cfg(g),
                manifests={src: dict(path=str(f.relative_to(ROOT)), sha256=sha(f)) for src, f in MANIFESTS},
                folds_sha256=sha(E1 / "folds.json"), plan_proc_sha256=sha(E1 / "plan_proc.json"),
                plan_sha256=sha(ROOT / "slam_out/spatial/plan.json"), missions=counts,
                occupied_windows=sum(len(m[2]["windows"]) for m in mis if m[2]["kind"] != "empty"),
                keys=[key(*m) for m in mis], output_dir=str(STAGE1_DIR))
    (E1 / "stage1_lock.json").write_text(json.dumps(lock, indent=1) + "\n")
    print("frozen", counts, "occupied windows", lock["occupied_windows"])


def verify_lock():
    lock = json.loads((E1 / "stage1_lock.json").read_text())
    for src, f in MANIFESTS:
        assert sha(f) == lock["manifests"][src]["sha256"], f"{f} changed since the Stage 1 lock"
    assert sha(E1 / "folds.json") == lock["folds_sha256"], "folds.json changed since the Stage 1 lock"
    assert lock["settings"] == STAGE1, "Stage 1 settings changed in code"
    return lock


def render(budget_h):
    import v6_geometry_audit as g
    from e1_missions import motion_track
    from simulation.robot_testing import sionna_robot_experiment as rt
    lock = verify_lock()
    cfg = check_cfg(g)
    mis = stage1_missions()
    assert [key(*m) for m in mis] == lock["keys"]
    plan = {r["name"]: r for f in ("slam_out/spatial/plan.json", "slam_out/v6/e1/plan_proc.json")
            for r in json.loads((ROOT / f).read_text())["dev"]}
    STAGE1_DIR.mkdir(parents=True, exist_ok=True)
    by_scene = {}
    for m in mis:
        by_scene.setdefault((m[2]["room"], m[2]["tx_key"]), []).append(m)
    t_all = perf_counter()
    log = open(STAGE1_DIR / "render_log.jsonl", "a")
    for (room_name, tk), items in by_scene.items():
        todo = [m for m in items if not (STAGE1_DIR / f"{key(*m)}.npz").is_file()]
        if not todo:
            continue
        if perf_counter() - t_all > budget_h * 3600:
            print("BUDGET STOP before", room_name, tk, flush=True)
            break
        room = plan[room_name]
        t_b = perf_counter()
        with TemporaryDirectory(prefix="e1s1_", dir="D:/kiroshi_cache") as md:
            sc = g.Scene6(rt, dict(room=room_name, tx_key=tk, room_dict=room), cfg, md)
            build_s = perf_counter() - t_b
            for src, i, s in todo:
                t0 = perf_counter()
                n = max(w["packets"][1] for w in s["windows"]) + 20
                track = None if s["kind"] == "empty" else motion_track(s["motion"], n, s["seed"])
                cfr = []
                for w in s["windows"]:
                    a, b = w["packets"]
                    sc.move_receiver(room["stops"][w["stop"]])
                    if track is None:
                        sc.place(None, None)
                        h = sc.trace(1, STAGE1["ray_seed"])[0]
                        cfr.append(np.repeat(h[:1], b - a, axis=0))
                    else:
                        cfr.append(sc.observe(s["person_base"], track, STAGE1["ray_seed"], k0=a, n=b - a, seg=STAGE1["seg"])[0])
                cfr = np.stack(cfr).astype(np.complex64)
                meta = dict(stage=1, source=src, manifest_index=i, scenario=s, settings=STAGE1, cfg=cfg, version=g.RADIO_GEOMETRY_VERSION,
                            manifest_sha256=lock["manifests"][src]["sha256"], track_len=n)
                np.savez_compressed(STAGE1_DIR / f"{key(src, i, s)}.npz", cfr=cfr, meta=json.dumps(meta))
                dt = perf_counter() - t0
                log.write(json.dumps(dict(key=key(src, i, s), seconds=round(dt, 2), build_s=round(build_s, 2),
                                          elapsed_h=round((perf_counter() - t_all) / 3600, 3))) + "\n")
                log.flush()
                print(f"{key(src, i, s)} {dt:.1f} s (elapsed {(perf_counter() - t_all) / 3600:.2f} h)", flush=True)
    print(f"RENDER_END elapsed {(perf_counter() - t_all) / 3600:.2f} h", flush=True)


def verify_outputs():
    lock = verify_lock()
    bad, n = [], 0
    for k in lock["keys"]:
        f = STAGE1_DIR / f"{k}.npz"
        if not f.is_file():
            bad.append((k, "missing"))
            continue
        d = np.load(f)
        meta = json.loads(str(d["meta"]))
        ok = (meta["stage"] == 1 and meta["settings"] == STAGE1 and meta["version"] == "v6-centreline-2"
              and meta["manifest_sha256"] == lock["manifests"][meta["source"]]["sha256"]
              and d["cfr"].shape == (3, 1000, 52) and np.isfinite(d["cfr"]).all())
        n += 1
        if not ok:
            bad.append((k, "metadata/shape"))
    extra = sorted(set(p.stem for p in STAGE1_DIR.glob("*.npz")) - set(lock["keys"]))
    rep = dict(expected=len(lock["keys"]), present=n, problems=bad[:20], n_problems=len(bad), unexpected_files=extra)
    (E1 / "stage1_verify.json").write_text(json.dumps(rep, indent=1) + "\n")
    print(json.dumps(rep, indent=1))
    return not bad and not extra


def diagnostic(args):
    """Old flexible path (timing / debugging). Never writes into the Stage 1 directory."""
    import v6_geometry_audit as g
    from e1_missions import motion_track
    from simulation.robot_testing import sionna_robot_experiment as rt
    assert args.tag, "--diagnostic needs --tag"
    man = json.loads(Path(args.manifest).read_text())
    scen = man["scenario_list"][:args.limit] if args.limit else man["scenario_list"]
    plan = {r["name"]: r for f in ("slam_out/spatial/plan.json", "slam_out/v6/e1/plan_proc.json")
            for r in json.loads((ROOT / f).read_text())["dev"]}
    cfg = dict(g._cfg_of(args.config), rays=args.rays, seg=args.seg)
    out_dir = OUT / f"diag_{args.config.split()[0]}_{g.RADIO_GEOMETRY_VERSION}_r{args.rays}_seg{args.seg}{args.tag}"
    assert out_dir.resolve() != STAGE1_DIR.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    for idx, s in enumerate(scen):
        room = plan[s["room"]]
        with TemporaryDirectory(prefix="e1d_", dir="D:/kiroshi_cache") as md:
            sc = g.Scene6(rt, dict(room=s["room"], tx_key=s["tx_key"], room_dict=room), cfg, md)
            n = max(w["packets"][1] for w in s["windows"]) + 20
            track = None if s["kind"] == "empty" else motion_track(s["motion"], n, s["seed"])
            cfr = []
            for w in s["windows"]:
                a, b = w["packets"]
                sc.move_receiver(room["stops"][w["stop"]])
                if track is None:
                    sc.place(None, None)
                    cfr.append(np.repeat(sc.trace(1, 1)[0][:1], b - a, axis=0))
                else:
                    cfr.append(sc.observe(s["person_base"], track, 1, k0=a, n=b - a, seg=args.seg)[0])
            np.savez_compressed(out_dir / f"{idx:04d}.npz", cfr=np.stack(cfr).astype(np.complex64), meta=json.dumps(dict(scenario=s, cfg=cfg)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--freeze", action="store_true")
    ap.add_argument("--verify", action="store_true")
    ap.add_argument("--budget-h", type=float, default=5.9)
    ap.add_argument("--diagnostic", action="store_true")
    ap.add_argument("--config", default=None)
    ap.add_argument("--rays", type=int, default=None)
    ap.add_argument("--seg", type=int, default=None)
    ap.add_argument("--manifest", default=None)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--tag", default="")
    args = ap.parse_args()
    if args.diagnostic:
        args.config = args.config or STAGE1["config"]
        args.rays = args.rays or STAGE1["rays"]
        args.seg = args.seg or STAGE1["seg"]
        args.manifest = args.manifest or str(E1 / "manifest.json")
        return diagnostic(args)
    for name, val in (("config", args.config), ("rays", args.rays), ("seg", args.seg), ("manifest", args.manifest)):
        if val is not None and val != STAGE1.get(name, None):
            raise SystemExit(f"--{name} {val!r} is not allowed outside --diagnostic: Stage 1 settings are fixed ({STAGE1})")
    if args.freeze:
        return freeze()
    if args.verify:
        sys.exit(0 if verify_outputs() else 1)
    render(args.budget_h)


if __name__ == "__main__":
    main()
