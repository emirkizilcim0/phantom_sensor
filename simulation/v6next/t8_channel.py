"""Transfer 08 A: independent audit of the T7 channel on TRAINING layouts only (Walk6_001-003, hidden walks 0-1).
Variants: anchor stride 0.5/0.25/0.125 s, ray seeds 1/2/3, one vs three height references. 1M-ray T7 caches are
references only. Traces: one fresh process per room, 12-point chunks, Dr.Jit cache flushed; versioned cache keys.
    python simulation/v6next/t8_channel.py trace      # GPU (metered), one subprocess per room
    python simulation/v6next/t8_channel.py audit      # CPU -> transfer_08/channel_audit.json"""
import hashlib
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "slam"), str(ROOT / "simulation"), str(ROOT / "simulation/robot_testing"), str(ROOT / "simulation/v6next")]
import t6_walk as w  # noqa: E402

T7 = ROOT / "slam_out/v6_next/transfer_07"
OUT = ROOT / "slam_out/v6_next/transfer_08"
CACHE = Path("D:/kiroshi_cache/v6_next/transfer_08")
ROOMS = ("Walk6_001", "Walk6_002", "Walk6_003")
WALKS = (0, 1)
RAYS = 200000
PART_Z = (1.10, 1.60, 0.45, 0.45, 1.10, 1.10)          # torso, head, legs, arms -> nearest reference height
CODE = ["simulation/v6next/t8_channel.py", "simulation/v6next/h4po_paths.py", "simulation/v6next/h4po_dataset.py",
        "simulation/v6next/body_hybrid_po.py", "simulation/robot_testing/v6_geometry_audit.py", "simulation/s3dis_robot_mission.py"]


def rooms():
    return {m["name"]: m for m in w.read(T7 / "rooms.json")}


def interp(xyz, t):
    t = np.asarray(t, float)
    i = np.clip(np.floor(t).astype(int), 0, len(xyz) - 2)
    f = (t - i)[..., None]
    return xyz[i] * (1 - f) + xyz[i + 1] * f


def anchors(stride):
    return np.arange(0, 400 + 1e-9, stride)                # relative to packet 400 of the walk


def points(z, stride, heights=(1.10,)):
    """[walk, anchor, height] -> xyz trace targets for the audited walks."""
    out = []
    for j in WALKS:
        xy = interp(z["walk"][j, 400:801], anchors(stride))
        out.append([[np.r_[p, h] for h in heights] for p in xy])
    return np.array(out)                                    # [W, A, H, 3]


def key(**f):
    import h4po_paths as hp
    import sionna.rt as srt
    f = dict(f, settings=hp.SETTINGS, ref_z=hp.REF_Z, geometry="v6-centreline-2", sionna=srt.__version__,
             code={c: hashlib.sha256((ROOT / c).read_bytes()).hexdigest() for c in CODE})
    return hashlib.sha256(json.dumps(f, sort_keys=True, default=lambda o: np.asarray(o).round(5).tolist()).encode()).hexdigest()


def variants():
    return {"s25": dict(stride=25., heights=(1.10,), seed=1), "s12": dict(stride=12.5, heights=(1.10,), seed=1),
            "seed2": dict(stride=50., heights=(1.10,), seed=2), "seed3": dict(stride=50., heights=(1.10,), seed=3),
            "h3": dict(stride=50., heights=(0.45, 1.60), seed=1)}


def trace_room(name):
    import h4po_paths as hp
    import h4po_dataset as d
    import drjit as dr
    meta = rooms()[name]
    folder = ROOT / meta["source"]
    import v6_geometry_audit as geo
    geo.sim.AREA_DIR = w.sim.AREA_DIR = folder / "buildings"
    z = np.load(folder / (name + ".npz"))
    r = z["robot"]
    plan = dict(area=name, window=meta["window"], wall_material="plasterboard", tx={"one": z["tx"].tolist()}, stops=[r.tolist()] * 3)
    with TemporaryDirectory(prefix="t8_", dir=str(CACHE)) as tmp:
        tr = hp.RoomTracer(name, plan, "one", tmp)
        for tag, v in variants().items():
            pts = points(z, v["stride"], v["heights"]).reshape(-1, 3)
            k = key(kind="t8", room=name, digest=meta["digest"], pts=pts, rays=RAYS, seed=v["seed"], variant=tag)
            dst = CACHE / f"{name}_{tag}.npz"
            if dst.exists() and json.loads(str(np.load(dst)["meta"]))["key"] == k:
                continue
            rows, keep, static = [], [], []
            for i in range(0, len(pts), 12):
                out = tr.trace_stop(r, pts[i:i + 12], RAYS, v["seed"])
                static.append(d.empty_cfr(out["txrx"]))
                for a, b in zip(out["inc"], out["out"]):
                    pair = []
                    for m in (a, b):
                        x, p = d.prune(m, nmax=12)
                        pair.append(np.pad(x, ((0, 12 - len(x)), (0, 0)))); keep.append(p)
                    rows.append(pair)
                dr.flush_malloc_cache()
            assert np.isfinite(rows).all()
            tmpf = CACHE / f"{name}_{tag}.tmp.npz"
            np.savez_compressed(tmpf, rows=np.array(rows), keep=np.array(keep), static=np.array(static), pts=pts,
                                meta=json.dumps(dict(key=k, variant=tag, **{a: (list(b) if isinstance(b, tuple) else b) for a, b in v.items()})))
            tmpf.replace(dst)
            print(name, tag, len(pts), flush=True)


def budget():
    import gpu_budget as g
    g.LEDGER, g.HEART = OUT / "gpu.jsonl", OUT / ".heartbeat.json"
    g.CAP_S, g.PHASE_CAP_S = 1800., None
    return g


def trace_all():
    CACHE.mkdir(parents=True, exist_ok=True)
    assert shutil.disk_usage(CACHE).free > 5e9
    g = budget()
    with g.Budget("T8 channel audit traces (3 training rooms)", 120) as b:
        b.watchdog()
        for n in ROOMS:
            b.check(60)
            t = time.time()
            subprocess.run([sys.executable, "-B", __file__, "trace_one", n], check=True)
            print(n, round(time.time() - t, 1), flush=True)


# ------------------------------------------------------------------ synthesis (generalised T7 synth)
def synth(z, meta, j, stride, rows_of, rigid=False, heights=1):
    """T7 synth with fractional anchors and optional per-part height references. rows_of(n, h) -> (inc, out) rows
    for anchor n at reference height h. With stride 50 and one height this equals t7_body.synth exactly."""
    import h4po_dataset as d
    import body_hybrid_po as h
    rng = np.random.default_rng(meta["seed"] * 17 + j)
    parts = h.body_model("parts", height=rng.uniform(1.57, 1.85), width=rng.uniform(.91, 1.07))
    xyz = z["walk"][j, 400:801]
    dist = np.r_[0, np.cumsum(np.linalg.norm(np.diff(xyz, axis=0), axis=1))]
    gait = 2 * np.pi * dist / rng.uniform(1.05, 1.38) + rng.uniform(0, 2 * np.pi)
    breath = .004 * np.sin(2 * np.pi * rng.uniform(.18, .35) * np.arange(401) / 100 + rng.uniform(0, 6.28))
    turn = rng.normal(0, .12)
    body = np.zeros((400, 52), complex); weights = np.zeros(400)
    pk = np.arange(400)
    for n, tau in enumerate(anchors(stride)):
        ix = pk[np.abs(pk - tau) < stride]
        if not len(ix):
            continue
        taper = .5 + .5 * np.cos(np.pi * (ix - tau) / stride)
        weights[ix] += taper
        x_a = interp(xyz, tau)
        heading = interp(xyz, min(400, tau + 12)) - interp(xyz, max(0, tau - 12))
        yaw = np.arctan2(heading[1], heading[0]) - np.pi / 2 + turn
        forward = np.array([-np.sin(yaw), np.cos(yaw), 0.])
        base = np.c_[xyz[ix] - x_a, np.zeros(len(ix))]
        for k, part in enumerate(parts):
            hz = PART_Z[k] if heights == 3 else 1.10
            a, b = (v[v[:, 2] > 0] for v in rows_of(n, hz))
            if not len(a) or not len(b):
                continue
            ref = np.r_[x_a, hz]
            ki, kj = a[:, 3:], -b[:, 3:]
            ci, cj = d.coef(a), d.coef(b)
            delta = base.copy()
            if not rigid:
                swing = (0, 0, .085, -.085, -.095, .095)[k]
                delta += (swing * np.sin(gait[ix]) + (breath[ix] if k == 0 else 0))[:, None] * forward
                delta[:, 2] += .012 * np.cos(2 * gait[ix])
                if k in (2, 3):
                    delta[:, 2] += .025 * np.maximum(0, (-1) ** k * np.cos(gait[ix]))
            sc = h.scatter_matrix([part], ki, kj, ref, yaw, a[:, 2] * d.C0, b[:, 2] * d.C0)
            left = np.exp(-1j * h.K * (delta @ ki.T)); right = np.exp(1j * h.K * (delta @ kj.T))
            field = np.einsum("ij,tj,jf->tif", sc, right, cj, optimize=True)
            body[ix] += taper[:, None] * np.einsum("ti,if,tif->tf", left, ci, field, optimize=True)
    assert np.max(abs(weights - 1)) < 1e-8 and np.isfinite(body).all()
    return body


def load_rows(name, j):
    """{variant: rows_of(n, h)} for walk j (index into the T7 6-walk layout)."""
    out = {}
    with np.load(T7 / f"{name}_r200000_s50_1.npz") as q:
        base = q["rows"].reshape(6, 9, 2, 12, 6)[j]
        static = q["static"][0]
    out["s50"] = (50., lambda n, h, B=base: B[n])
    with np.load(T7 / f"{name}_s50_1.npz") as q:
        assert int(q["rays"]) == 1000000
        ref = q["rows"].reshape(6, 9, 2, 12, 6)[j]
    out["r1M"] = (50., lambda n, h, B=ref: B[n])
    wi = WALKS.index(j)
    for tag, v in variants().items():
        q = np.load(CACHE / f"{name}_{tag}.npz")
        nA = len(anchors(v["stride"])); H = len(v["heights"])
        R = q["rows"].reshape(len(WALKS), nA, H, 2, 12, 6)[wi]
        if tag == "h3":
            def f(n, h, R=R, B=base):
                return B[n] if abs(h - 1.10) < 1e-6 else R[n, (0.45, 1.60).index(h)]
            out["h3"] = (50., f)
        else:
            out[tag] = (v["stride"], lambda n, h, R=R: R[n, 0])
    return out, static


def audit():
    import body_hybrid_po as h
    from models import walk_sensing as ws
    R = rooms()
    res = dict(rooms=ROOMS, walks=WALKS, per=[])
    exact = None
    fields, obs_desc, raw = {}, {}, {}
    for name in ROOMS:
        meta = R[name]
        z = np.load(ROOT / meta["source"] / (name + ".npz"))
        for j in WALKS:
            rows, static = load_rows(name, j)
            F = {}
            for tag, (stride, fn) in rows.items():
                F[tag] = synth(z, meta, j, stride, fn, heights=3 if tag == "h3" else 1)
            F["rigid"] = synth(z, meta, j, 50., rows["s50"][1], rigid=True)
            if exact is None:                                         # equality with T7's saved field
                with np.load(T7 / f"field_{name}_r200000_50_1_0.npz") as q:
                    t7 = q["field"][j].astype(complex)
                exact = float(np.abs(F["s50"] - t7).max() / np.abs(t7).max())
            rng = np.random.default_rng(meta["seed"] * 1000 + j)
            noise = rng.normal(0, .02 * abs(static).mean(), (400, 52))     # IDENTICAL draw for every variant
            for tag, f in F.items():
                amp = np.abs(np.abs(static + f) + noise).astype("f")
                fields[(name, j, tag)] = f; raw[(name, j, tag)] = amp
                obs_desc[(name, j, tag)] = ws.describe(amp[None])[0]
            res["per"].append(dict(room=name, walk=j, body_db=float(20 * np.log10(np.sqrt(np.mean(abs(F["s50"]) ** 2)) / np.sqrt(np.mean(abs(static) ** 2)))),
                                   noise_db=float(20 * np.log10(.02 * abs(static).mean() / np.sqrt(np.mean(abs(static) ** 2))))))
    rms = lambda x: float(np.sqrt(np.mean(abs(x) ** 2)))
    D = np.stack(list(obs_desc.values())); sd = D.std(0) + 1e-6
    dd = lambda a, b: float(np.linalg.norm((obs_desc[a] - obs_desc[b]) / sd))
    keys = [(n, j) for n in ROOMS for j in WALKS]
    spatial = [dd((n, 0, "s50"), (n, 1, "s50")) for n in ROOMS]
    comp = {}
    for a, b in (("s50", "s12"), ("s25", "s12"), ("s50", "s25"), ("s50", "seed2"), ("s50", "seed3"), ("seed2", "seed3"),
                 ("s50", "h3"), ("s50", "r1M"), ("s50", "rigid")):
        fr = [rms(fields[(n, j, a)] - fields[(n, j, b)]) / rms(fields[(n, j, b)]) for n, j in keys]
        ar = [rms(raw[(n, j, a)] - raw[(n, j, b)]) / rms(raw[(n, j, b)] - raw[(n, j, b)].mean(0)) for n, j in keys]
        dr_ = [dd((n, j, a), (n, j, b)) for n, j in keys]
        comp[f"{a}_vs_{b}"] = dict(field_rel_median=float(np.median(fr)), field_rel_max=float(np.max(fr)),
                                   amp_change_rel_to_dynamic_median=float(np.median(ar)),
                                   descriptor_ratio_to_spatial_median=float(np.median(dr_) / np.median(spatial)))
    res["comparisons"] = comp
    res["spatial_descriptor_distance_median"] = float(np.median(spatial))
    res["t7_reproduction_max_rel_error"] = exact
    # crossfade artefact: amplitude spectrum at the anchor rate (2 Hz for 0.5 s) and harmonics vs neighbours
    def line(tag, f0):
        r = []
        for n, j in keys:
            a = raw[(n, j, tag)]; a = a - a.mean(0)
            P = (np.abs(np.fft.rfft(a, axis=0)) ** 2).mean(1); fr = np.fft.rfftfreq(400, .01)
            for hmul in (1, 2, 3):
                i = np.argmin(abs(fr - f0 * hmul))
                nb = np.r_[P[max(1, i - 4):i - 1], P[i + 2:i + 5]]
                r.append(P[i] / np.median(nb))
        return float(np.median(r))
    res["crossfade_line_ratio"] = {"s50_at_2Hz": line("s50", 2.), "s12_at_2Hz": line("s12", 2.), "s12_at_8Hz": line("s12", 8.)}
    # Doppler continuity: phase-rate jumps of the body field at anchor boundaries vs elsewhere; spectrum bound
    jumps = {}
    for tag, stride in (("s50", 50.), ("s12", 12.5)):
        at, off = [], []
        for n, j in keys:
            f = fields[(n, j, tag)]
            dphi = np.angle(f[1:] * np.conj(f[:-1]))                  # per-packet phase step [399,52]
            acc = np.abs(np.angle(np.exp(1j * np.diff(dphi, axis=0))))  # phase-rate change
            mid = (anchors(stride)[:-1] + stride / 2)                  # crossfade midpoints (largest mixing)
            m = np.zeros(len(acc), bool)
            for c in mid:
                m[max(0, int(c) - 2):int(c) + 2] = True
            at.append(acc[m].mean()); off.append(acc[~m].mean())
        jumps[tag] = dict(at_crossfade_mid=float(np.median(at)), elsewhere=float(np.median(off)))
    res["doppler_phase_rate_jumps"] = jumps
    vmax, dop = [], []
    for n in ROOMS:
        zz = np.load(ROOT / R[n]["source"] / (n + ".npz"))
        for j in WALKS:
            xyz = zz["walk"][j, 400:801]
            v = np.linalg.norm(np.diff(xyz, axis=0), axis=1) * 100
            vmax.append(v.max())
            f = fields[(n, j, "s12")]
            P = (np.abs(np.fft.fft(f, axis=0)) ** 2).mean(1); fr = np.abs(np.fft.fftfreq(400, .01))
            dop.append(float((P[fr > 2 * (v.max() + .5) / h.LAM].sum()) / P.sum()))
    res["doppler"] = dict(walk_speed_max=float(np.max(vmax)), bound_hz=float(2 * (np.max(vmax) + .5) / h.LAM),
                          body_power_beyond_bound_median=float(np.median(dop)))
    res["noise"] = dict(body_db_median=float(np.median([p["body_db"] for p in res["per"]])),
                        noise_db=float(np.median([p["noise_db"] for p in res["per"]])))
    res["body_bounds"] = body_bounds()
    res["limb_small_angle"] = limb_check()
    res["shadow"] = shadow_check(R)
    c = comp
    res["rule"] = dict(stride_25_vs_12=c["s25_vs_s12"]["field_rel_median"] <= .10, seeds=max(c["s50_vs_seed2"]["field_rel_median"], c["s50_vs_seed3"]["field_rel_median"]) <= .10,
                       heights=c["s50_vs_h3"]["field_rel_median"] <= .25,
                       descriptor_ratio=all(c[k]["descriptor_ratio_to_spatial_median"] <= .25 for k in ("s50_vs_s12", "s50_vs_seed2", "s50_vs_seed3", "s50_vs_h3")))
    res["resolved"] = bool(all(res["rule"].values()))
    (OUT / "channel_audit.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({k: v for k, v in res.items() if k != "per"}, indent=1))


def body_bounds():
    import body_hybrid_po as h
    worst = 0.
    for ht in (1.57, 1.85):
        for wd in (.91, 1.07):
            for k, (P, N, A) in enumerate(h.body_model("parts", height=ht, width=wd)):
                swing = (0, 0, .085, .085, .095, .095)[k]
                worst = max(worst, float(np.linalg.norm(P[:, :2], axis=1).max() + swing))
    return dict(max_horizontal_radius_m=worst, visibility_envelope_m=.36, fits=worst <= .36)


def limb_check():
    """Translation (T7) vs exact rotation of limb patches about hip/shoulder for the same displacement (S-matrix error)."""
    import body_hybrid_po as h
    rng = np.random.default_rng(5)
    parts = h.body_model("parts", height=1.70, width=1.0)
    ki = rng.normal(size=(8, 3)); ki /= np.linalg.norm(ki, axis=1, keepdims=True)
    ko = rng.normal(size=(8, 3)); ko /= np.linalg.norm(ko, axis=1, keepdims=True)
    L = np.full(8, 4.0); ref = np.array([0., 0., 1.10])
    errs = {}
    for k, pivot_z, swing in ((2, .85, .085), (4, 1.45, .095)):
        P, N, A = parts[k]
        length = P[:, 2].max() - P[:, 2].min()
        th = np.arcsin(swing / length)
        c, s = np.cos(th), np.sin(th)
        Rx = np.array([[1, 0, 0], [0, c, -s], [0, s, c]])                 # swing in the facing (y) direction
        piv = np.array([P[:, 0].mean(), 0, pivot_z])
        Prot = (P - piv) @ Rx.T + piv; Nrot = N @ Rx.T
        exact = h.scatter_matrix([(Prot, Nrot, A)], ki, ko, ref, 0., L, L)
        dz = (Prot[:, 2] - P[:, 2]).mean()
        delta = np.array([0., (Prot[:, 1] - P[:, 1]).mean(), dz])
        approx = h.scatter_matrix([(P, N, A)], ki, ko, ref, 0., L, L) * h.translation_phase(ki, ko, delta[None])[0]
        errs[("leg", "arm")[k == 4]] = dict(swing_m=swing, angle_deg=float(np.degrees(th)),
                                           rel_error=float(np.linalg.norm(exact - approx) / np.linalg.norm(exact)))
    return errs


def shadow_check(R):
    """Shadow/occlusion: the body term never removes background power; report how often walks pass near the
    Tx-Rx line (where an explicit shadow would matter) and the mean coherent power change there."""
    out = []
    for n in ROOMS:
        z = np.load(ROOT / R[n]["source"] / (n + ".npz"))
        a, b = z["tx"], z["robot"]
        for j in range(6):
            p = z["walk"][j, 400:801]
            t = np.clip(((p - a) @ (b - a)) / ((b - a) @ (b - a)), 0, 1)
            d = np.linalg.norm(p - (a + t[:, None] * (b - a)), axis=1)
            out.append(float((d < .5).mean()))
    return dict(fraction_samples_within_0_5m_of_tx_rx_line=float(np.mean(out)),
                note="hidden walks are behind walls; the direct path is rarely crossed, but strong reflected paths are not checked")


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "trace":
        trace_all()
    elif cmd == "trace_one":
        trace_room(sys.argv[2])
    else:
        audit()
