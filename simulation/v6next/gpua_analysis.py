"""GPU-A analysis (CPU only; reads the extracted path sets). Rules: slam_out/v6_next/GPU_A_RULES_FROZEN.md.
DIAGNOSTIC ONLY: the PDE and discrimination tests are not localization methods, teachers or network layers.

    python simulation/v6next/gpua_analysis.py gates      -> gpua/gates.json        (G1, G4, G5, G2/G3 free space, G7)
    python simulation/v6next/gpua_analysis.py sens       -> gpua/sensitivity.json  (3-reference vs torso; shared incoming paths)
    python simulation/v6next/gpua_analysis.py info       -> gpua/information.json  (designs x motions: levels, PDE, discrimination)
    python simulation/v6next/gpua_analysis.py impair     -> gpua/impairments.json  (design A, breathing: impairment isolation)
"""
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "simulation/robot_testing"), str(ROOT / "simulation/v6next")]
import h4po_dataset as D  # noqa: E402
import body_hybrid_po as H  # noqa: E402
import observability_synth as O  # noqa: E402

CACHE = Path("D:/kiroshi_cache/v6_next/gpua")
OUT = ROOT / "slam_out/v6_next/gpua"
MAN = json.loads((ROOT / "slam_out/v6_next/04_dataset_design/gpua_manifest.json").read_text())
ROOMS = {r["room"]: r for r in MAN["rooms"]}
D.prune.__defaults__ = (0.99, 32)                                 # analysis pruning: 99% of path power, <= 32 paths
GROUP = {"dev_21": "Area_1", "dev_12": "Area_1", "dev_22": "Area_5", "dev_02": "Area_5", "dev_06": "Area_4", "dev_00": "Area_2"}
MOTIONS = ("B", "BS", "L", "S")


def load(name):
    f = CACHE / f"{name}.npz"
    if not f.is_file():
        return None
    z = np.load(f, allow_pickle=False)
    return {k: z[k] for k in z.files}


def stable(x):
    import hashlib
    return int(hashlib.sha256(str(x).encode()).hexdigest()[:8], 16)


def yaw_of(room, p):
    return float(np.random.default_rng([stable(room), p, 11]).uniform(0, 2 * np.pi))


def groups_torso():
    return [(0, [g for _, parts in D.body_groups("parts") for g in parts])]


def motion(kind, n, seed):
    from v6_geometry_audit import micro_parts
    rng = np.random.default_rng(seed)
    m = micro_parts(n, rng)
    if kind == "S":
        d = np.zeros((n, 2))
    elif kind == "B":
        d = m["breathing"]
    elif kind == "L":
        d = m["breathing"] + m["shifts"] + m["lean"]
    else:                                                          # BS: breathing + 1 cm low-pass postural sway
        w = rng.standard_normal((n + 400, 2))
        k = np.exp(-np.arange(400) / 120.0); k /= k.sum()
        sway = np.stack([np.convolve(w[:, i], k, "valid")[:n] for i in range(2)], 1)
        d = m["breathing"] + sway * 0.01 / (sway.std() + 1e-9)
    return np.concatenate([d, np.zeros((n, 1))], 1)


class RoomData:
    """Path sets of one room + Tx (torso reference). stop -> (empty CFR, inc rows per position, out rows per position)."""

    def __init__(self, room, tk):
        self.room, self.tk, self.R = room, tk, ROOMS[room]
        self.stops = {}
        for s in self.R["stops"]:
            T, S_ = load(f"T_{room}_{tk}_{s}"), load(f"S_{room}_src_{s}")
            if T is None or S_ is None:
                continue
            n = min(sum(k.startswith("inc/") for k in T), sum(k.startswith("out/") for k in S_))
            self.stops[s] = dict(empty=D.empty_cfr(T["txrx"]), inc=[T[f"inc/{q}"] for q in range(n)], out=[S_[f"out/{q}"] for q in range(n)],
                                 n=n, inc_all=T)
        self.pos = np.asarray(self.R["positions_world"], float)

    def ref(self, p):
        return np.array([[self.pos[p][0], self.pos[p][1], 1.10]])

    def window(self, s, p, delta, inc_override=None):
        st = self.stops[s]
        inc = inc_override if inc_override is not None else st["inc"][p]
        return D.window_cfr(st["empty"], {0: inc}, {0: st["out"][p]}, self.ref(p), groups_torso(), yaw_of(self.room, p), delta)

    def body_static(self, s, p, eps=None):
        st = self.stops[s]
        dl = np.zeros((1, 3)) if eps is None else np.array([[0, 0, 0], [eps, 0, 0], [0, eps, 0]], float)
        return D.body_window({0: st["inc"][p]}, {0: st["out"][p]}, self.ref(p), groups_torso(), yaw_of(self.room, p), dl)

    def design_ok(self, dn, p):
        d = self.R["designs"].get(dn, {})
        if not d.get("available") or not all(s in self.stops and p < self.stops[s]["n"] for s in d["stops"]):
            return False
        if dn == "X":
            return bool(d.get("unseen_position_mask", [False] * 99)[p])
        return True


# ======================================================================================== gates
def gates():
    res = {}
    # G1 plate
    g1 = {}
    for rn in ("proc_01", "dev_21"):
        z = load(f"G1plate_{rn}")
        if z is None:
            g1[rn] = "missing"; continue
        meta = json.loads(str(z["meta"]))
        dH_s = D.empty_cfr(z["plate_txrx"]) - D.empty_cfr(z["empty_txrx"])
        c, nrm = np.array(meta["plate_centre"]), np.array(meta["plate_normal"] + [0.0])
        t = np.array([-nrm[1], nrm[0], 0.0])
        n_u = int(np.ceil(1.5 / (H.LAM / 8)))
        u = (np.arange(n_u) + .5) * 1.5 / n_u - 0.75
        U, Zz = np.meshgrid(u, u)
        P = c[None] + U.reshape(-1, 1) * t[None] + Zz.reshape(-1, 1) * np.array([[0, 0, 1.0]])
        Pb = P - np.array([c[0], c[1], 0.0])
        A_ = np.full(len(P), (1.5 / n_u) ** 2)
        # two faces (the Sionna plate is a two-sided slab); each path lights only the face turned toward it
        parts = [(Pb, np.tile(nrm, (len(P), 1)), A_), (Pb, np.tile(-nrm, (len(P), 1)), A_)]
        dH_p = D.body_window({0: z["inc0"]}, {0: z["out0"]}, c[None], [(0, parts)], 0.0, np.zeros((1, 3)))[0]
        r = np.abs(20 * np.log10(np.abs(dH_p) / np.abs(dH_s)))
        g1[rn] = dict(median_abs_dB=float(np.median(r)), p90_abs_dB=float(np.quantile(r, .9)), pass_=bool(np.median(r) <= 3.0),
                      plate_level_dB=float(20 * np.log10(np.abs(dH_s).mean() / np.abs(D.empty_cfr(z["empty_txrx"])).mean())))
    res["G1"] = g1
    # G4 line + orientation
    z = load("G4line_proc_15")
    if z is not None:
        meta = json.loads(str(z["meta"]))
        line = np.array(meta["line_world"])
        n = len(line)
        grp = D.body_groups("parts")
        mags = []
        for i in range(n):
            refs = np.array([[line[i][0], line[i][1], zz] for zz in D.REF_Z])
            b = D.body_window({r: z[f"inc/{3 * i + r}"] for r in range(3)}, {r: z[f"out/{3 * i + r}"] for r in range(3)}, refs, grp, 0.0,
                              np.zeros((1, 3)))[0]
            mags.append(np.abs(b).mean())
        mags = np.array(mags)
        steps = np.abs(np.diff(20 * np.log10(mags)))
        refs = np.array([[line[0][0], line[0][1], zz] for zz in D.REF_Z])
        om = []
        for yaw in np.deg2rad(np.arange(0, 360, 5)):
            b = D.body_window({r: z[f"inc/{r}"] for r in range(3)}, {r: z[f"out/{r}"] for r in range(3)}, refs, grp, yaw, np.zeros((1, 3)))[0]
            om.append(np.abs(b).mean())
        ostep = np.abs(np.diff(20 * np.log10(np.r_[om, om[:1]])))
        res["G4"] = dict(zero_responses=int((mags == 0).sum() + (np.array(om) == 0).sum()), position_step_p95_dB=float(np.quantile(steps, .95)),
                         yaw_step_p95_dB=float(np.quantile(ostep, .95)), position_range_dB=float(np.ptp(20 * np.log10(mags))),
                         pass_=bool((mags > 0).all() and np.quantile(steps, .95) <= 6 and np.quantile(ostep, .95) <= 6))
    # G5 convergence (3-reference bodies, stop c, robot_side)
    g5 = {}
    grp = D.body_groups("parts")
    for rn in ("proc_01", "proc_15", "dev_21", "dev_00"):
        cfgs = {}
        for tag in ("r1000k_s2", "r2000k_s1", "r4000k_s3"):
            zz = load(f"G5_{rn}_{tag}")
            if zz is not None:
                cfgs[tag] = zz
        if len(cfgs) < 2:
            g5[rn] = "missing"; continue
        pos = np.asarray(ROOMS[rn]["positions_world"], float)

        def B(zz, i):
            refs = np.array([[pos[i][0], pos[i][1], h] for h in D.REF_Z])
            return D.body_window({r: zz[f"inc/{3 * i + r}"] for r in range(3)}, {r: zz[f"out/{3 * i + r}"] for r in range(3)}, refs, grp,
                                 yaw_of(rn, i), np.zeros((1, 3)))[0]
        npos = 8
        Bs = {t: [B(zz, i) for i in range(min(npos, sum(k.startswith("inc/") for k in zz) // 3))] for t, zz in cfgs.items()}
        base = Bs["r1000k_s2"]
        pairs = [(a, b) for a in range(len(base)) for b in range(a + 1, len(base)) if np.linalg.norm(pos[a] - pos[b]) >= 0.3]
        between = np.median([np.linalg.norm(base[a] - base[b]) for a, b in pairs])
        r = {}
        for t in Bs:
            if t == "r1000k_s2":
                continue
            m = min(len(base), len(Bs[t]))
            numer = np.median([np.linalg.norm(base[i] - Bs[t][i]) for i in range(m)])
            r[t] = dict(position_over_numerical=float(between / numer), n_positions=m)
        g5[rn] = r
    res["G5"] = g5
    res["G5_note"] = "seed-1 (1 M) main data are torso-only, so the 3-reference comparison is seed 2 (1 M) vs seed 1 (2 M) and seed 3 (4 M)"
    # G2 / G3 free space with corrected heights (Tx 1.3 m, Rx 0.8 m)
    parts_all = H.body_model("parts")
    r0 = np.array([0.0, 0.0, 1.10])
    sh = {}
    for dist_rx in (0.5, 1.5):
        for yname, yaw in (("broadside", 0.0), ("side_on", np.pi / 2)):
            tx, rx = np.array([0, -(3 - dist_rx), 1.3]), np.array([0, dist_rx, 0.8])
            los = H.free_space_path(tx, rx)[0]
            sh[f"rx_at_{dist_rx}m_{yname}"] = float(20 * np.log10(abs(los + H.body_term(parts_all, tx, rx, r0, yaw)) / abs(los)))
    res["G2_free_space_dB"] = sh
    res["G2_pass"] = bool(8 <= -sh["rx_at_0.5m_broadside"] <= 25 and -sh["rx_at_1.5m_broadside"] >= 3
                          and -sh["rx_at_0.5m_side_on"] <= -sh["rx_at_0.5m_broadside"])
    v = json.loads((ROOT / "slam_out/v6_next/03_body_validation/B2_hybrid_po_validation.json").read_text())
    res["G3_bistatic_rcs_median_0_150_dBsm"] = v["V4_bistatic_rcs_dBsm_parts"]["median_0_150"]
    res["G3_pass"] = bool(-15 <= v["V4_bistatic_rcs_dBsm_parts"]["median_0_150"] <= 5)
    # G7 cost
    prog = json.loads((OUT / "extract_progress.json").read_text())
    tj = [t for t in prog["timings"] if t["job"].startswith(("S_", "T_")) and t["job"].split("_")[-1] in ("s1", "c", "s3")]
    if tj:
        per_point_solve = sum(t["s"] for t in tj) / sum(t["points"] for t in tj)
        res["G7_gpu_s_per_32pos_3stops"] = float(per_point_solve * 32 * 3 * 2)       # S + one T per stop
        res["G7_pass"] = bool(res["G7_gpu_s_per_32pos_3stops"] <= 60)
    (OUT / "gates.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


# ======================================================================================== sensitivity
def sens():
    res = {}
    grp3 = D.body_groups("parts")
    rel = []
    for rn in ("proc_01", "proc_15", "dev_21", "dev_00"):
        zz = load(f"G5_{rn}_r1000k_s2")
        if zz is None:
            continue
        pos = np.asarray(ROOMS[rn]["positions_world"], float)
        for i in range(8):
            refs = np.array([[pos[i][0], pos[i][1], h] for h in D.REF_Z])
            dl = np.array([[0, 0, 0], [0.005, 0.005, 0]], float)
            b3 = D.body_window({r: zz[f"inc/{3 * i + r}"] for r in range(3)}, {r: zz[f"out/{3 * i + r}"] for r in range(3)}, refs, grp3,
                               yaw_of(rn, i), dl)
            b1 = D.body_window({0: zz[f"inc/{3 * i + 1}"]}, {0: zz[f"out/{3 * i + 1}"]}, refs[1:2], groups_torso(), yaw_of(rn, i), dl)
            rel.append(dict(static=float(np.linalg.norm(b3[0] - b1[0]) / np.linalg.norm(b3[0])),
                            dynamic=float(np.linalg.norm((b3[1] - b3[0]) - (b1[1] - b1[0])) / np.linalg.norm(b3[1] - b3[0])),
                            level_diff_dB=float(20 * np.log10(np.linalg.norm(b1[0]) / np.linalg.norm(b3[0])))))
    res["three_ref_vs_torso"] = dict(n=len(rel), **{k: dict(median=float(np.median([r[k] for r in rel])), p90=float(np.quantile([r[k] for r in rel], .9)))
                                                     for k in ("static", "dynamic", "level_diff_dB")})
    sh = []
    for rn in ROOMS:
        rd = RoomData(rn, "robot_side")
        if "c" not in rd.stops:
            continue
        for s in ("s1", "s3"):
            if s not in rd.stops:
                continue
            for p in range(min(8, rd.stops[s]["n"])):
                own = rd.body_static(s, p)[0]
                st = rd.stops[s]
                shared = D.body_window({0: rd.stops["c"]["inc"][p]}, {0: st["out"][p]}, rd.ref(p), groups_torso(), yaw_of(rn, p), np.zeros((1, 3)))[0]
                sh.append(float(np.linalg.norm(shared - own) / np.linalg.norm(own)))
    res["shared_incoming_vs_per_stop"] = dict(n=len(sh), median_rel=float(np.median(sh)) if sh else None, p90_rel=float(np.quantile(sh, .9)) if sh else None)
    (OUT / "sensitivity.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


# ======================================================================================== information
DESIGNS = ("A", "B", "C", "D", "E1", "E2", "X")


def bandpass(x, fs, lo=0.1, hi=2.0):
    X = np.fft.rfft(x - x.mean(0), axis=0)
    f = np.fft.rfftfreq(len(x), 1 / fs)
    X[(f < lo) | (f > hi)] = 0
    return np.fft.irfft(X, n=len(x), axis=0)


def pde_bases(rd, s):
    """Per candidate position: orthonormal basis [F, k] of the predicted dynamic log-amplitude (privileged)."""
    out = []
    for p in range(rd.stops[s]["n"]):
        b = rd.body_static(s, p, eps=1e-4)
        h0 = rd.stops[s]["empty"] + b[0]
        cols = []
        for ax in (1, 2):
            g = np.conj(h0) * (b[ax] - b[0]) / 1e-4 / np.abs(h0) ** 2
            cols += [g.real, g.imag]
        Bm = np.stack(cols, 1)
        Bm = Bm - Bm.mean(0, keepdims=True)
        u, sv, _ = np.linalg.svd(Bm, full_matrices=False)
        out.append(u[:, sv > 1e-6 * sv[0]])
    return out


def unit_job(args):
    """One (room, Tx): clean windows per design/motion/realization -> levels, PDE, discrimination features."""
    room, tk, R_disc, conds = args
    rd = RoomData(room, tk)
    if not rd.stops:
        return None
    rng0 = np.random.default_rng(stable((room, tk)))
    bases = {s: pde_bases(rd, s) for s in rd.stops}
    res = dict(room=room, tk=tk, group=GROUP.get(room, room), levels=[], pde=[], disc=[], spatial_vs_noise=[])
    npos = len(rd.pos)
    for dn in DESIGNS:
        if not rd.R["designs"].get(dn, {}).get("available"):
            continue
        dz = rd.R["designs"][dn]
        n = int(round(dz["mission_s"] * 100)) + 10
        for mk in MOTIONS:
            feats = {}
            for p in range(npos):
                if not rd.design_ok(dn, p):
                    continue
                reps = R_disc if (dn in ("A", "B", "C", "D") and mk in ("B", "L")) else 1
                for r in range(reps):
                    delta = motion(mk, n, [stable(room), p, MOTIONS.index(mk), r])
                    hw = [rd.window(w["stop"], p, delta[w["k0"]:w["k1"]]) for w in dz["windows"]]
                    if r == 0:                                        # clean level (stop-averaged)
                        lv = [10 * np.log10(np.mean(np.abs(h - h.mean(0)) ** 2) / np.mean(np.abs(h.mean(0)) ** 2) + 1e-30) for h in hw]
                        bb = None
                        if mk == "B":
                            x = np.abs(hw[0]); x = x - x.mean(0)
                            P = np.abs(np.fft.rfft(x, axis=0)) ** 2
                            f = np.fft.rfftfreq(len(x), 0.01)
                            bb = float(P[(f > 0.1) & (f < 0.6)].sum() / (P[f > 0.05].sum() + 1e-30))
                        res["levels"].append(dict(design=dn, motion=mk, p=p, dyn_static_dB=float(np.mean(lv)), breathing_band_fraction=bb))
                    for cname in conds if (dn == "A" and mk == "B") else ("full",):
                        st = [O.stream(h[None], O.CONDITIONS[cname], np.random.default_rng([p, r, len(cname), 9]))[0] for h in hw]
                        if r == 0 and cname in ("full", "perfect_amplitude", "noise_snr15", "noise_snr25", "noise_snr35", "quant_only", "agc_only"):
                            sc = np.zeros(npos)
                            ok = np.zeros(npos, bool)
                            for w, d in zip(dz["windows"], st):
                                fs = 100.0 if O.CONDITIONS[cname].get("fs100") else 25.0
                                if np.iscomplexobj(d):
                                    break
                                dd = bandpass(d, fs)
                                U = np.linalg.svd(dd - dd.mean(0), full_matrices=False)[2][:2].T
                                for c in range(npos):
                                    if c < len(bases[w["stop"]]) and rd.design_ok(dn, c):
                                        Q = bases[w["stop"]][c]
                                        sc[c] += ((Q.T @ U) ** 2).sum() / 2
                                        ok[c] = True
                            if ok.any() and not np.iscomplexobj(st[0]):
                                cand = np.flatnonzero(ok)
                                est = cand[np.argmax(sc[cand])]
                                P_ = rd.pos[cand]
                                med = cand[np.argmin(np.linalg.norm(P_[:, None] - P_[None], axis=2).sum(1))]
                                res["pde"].append(dict(design=dn, motion=mk, cond=cname, p=p, err=float(np.linalg.norm(rd.pos[est] - rd.pos[p])),
                                                       baseline=float(np.linalg.norm(rd.pos[med] - rd.pos[p])), n_cand=int(len(cand))))
                        if reps > 1:
                            feats.setdefault(cname, {}).setdefault(p, []).append(O.features(st))
            # discrimination: pairs of positions, split-half over realizations
            for cname, F in feats.items():
                ps = sorted(F)
                pairs = [(a, b) for i, a in enumerate(ps) for b in ps[i + 1:]]
                rng0.shuffle(pairs)
                cnt = {"near": 0, "far": 0}
                for a, b in pairs:
                    sep = float(np.linalg.norm(rd.pos[a] - rd.pos[b]))
                    band = "far" if sep >= 1.0 else ("near" if sep >= 0.4 else None)
                    if band is None or cnt[band] >= 12:
                        continue
                    cnt[band] += 1
                    Xa, Xb = np.array(F[a]), np.array(F[b])
                    h = len(Xa) // 2
                    acc = []
                    for tr in (slice(0, h), slice(h, None)):
                        te = slice(h, None) if tr.start == 0 else slice(0, h)
                        ca, cb = Xa[tr].mean(0), Xb[tr].mean(0)
                        acc += [np.linalg.norm(x - ca) < np.linalg.norm(x - cb) for x in Xa[te]]
                        acc += [np.linalg.norm(x - cb) < np.linalg.norm(x - ca) for x in Xb[te]]
                    res["disc"].append(dict(design=dn, motion=mk, cond=cname, band=band, sep=sep, acc=float(np.mean(acc))))
                    if cname == "full":
                        within = np.mean([np.linalg.norm(Xa[i] - Xa[j]) for i in range(len(Xa)) for j in range(i + 1, len(Xa))])
                        res["spatial_vs_noise"].append(dict(design=dn, motion=mk, ratio=float(np.linalg.norm(Xa.mean(0) - Xb.mean(0)) / (within + 1e-30))))
    return res


def info(R_disc=6, conds=("full",), name="information.json", designs=None):
    jobs = [(rn, tk, R_disc, conds) for rn in ROOMS for tk in ("robot_side", "human_side")]
    with Pool(8) as pool:
        out = [o for o in pool.map(unit_job, jobs, chunksize=1) if o]
    (OUT / name).write_text(json.dumps(out))
    print("units", len(out))


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "gates":
        gates()
    elif cmd == "sens":
        sens()
    elif cmd == "info":
        info()
    elif cmd == "impair":
        info(R_disc=6, conds=tuple(O.CONDITIONS), name="impairments.json")
