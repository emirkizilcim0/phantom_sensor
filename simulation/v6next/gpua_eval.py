"""GPU-A observability evaluation (CPU only; existing path caches). DIAGNOSTIC ONLY: the privileged estimator (PDE),
the discrimination test and the baselines are not localization methods, teachers or network layers.

For one room (robot-side Tx), candidate positions P (the frozen 16 / 32), every available design and motion class:
  synthesis   clean CFR = empty CFR (per stop) + g * H4-PO body term (torso reference; incoming paths per stop where
              extracted, else stop c's [validated: 0.27% median]); g = 1 (model) or +4 / +7 dB (labelled sensitivity
              for the G1 4-8 dB under-reflection, never selected for performance); g = 0 is the NO-PERSON control.
  seeds       motion seed = (room, p, motion, r); impairment seed = (room, p, motion, r, condition, 977) -> motion and
              receiver realizations are independent and never shared between realizations r.
  conditions  clean_amplitude, clean_complex (discrimination only), esp32 (SNR 15-30 dB, the frozen assumption),
              esp32_snr15 / 25 / 35 (full chain, fixed SNR).
  PDE         per candidate and stop: span{Re, Im} of conj(h0) dB/dx and dB/dy / |h0|^2 (h0 = empty + body, known to
              the PDE: privileged), common mode removed; measured rank-2 dynamic subspace (0.1-2 Hz); score summed over
              stops; argmax over the candidate set. Ambiguity = number of candidates within 5% of the best score.
  TPL         matched generative-model estimator (privileged): template of every candidate = mean feature of its OTHER
              independent realizations (same simulator, same impairment model); estimate = nearest template.
  baselines   medoid (position-independent), random candidate (expected error), chance for discrimination (0.5).
  discrimination  split-half nearest class mean on per-stop normalized covariances, R = 6 realizations per
              position, pairs binned by separation; shuffled-label control (labels permuted within the pair).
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
import gpua_analysis as G  # noqa: E402

COND = {"clean_amplitude": dict(comps=()), "clean_complex": dict(comps=("complex",)),
        "esp32": dict(comps=("noise", "phase", "agc", "quant", "loss")),
        "esp32_snr15": dict(comps=("noise", "phase", "agc", "quant", "loss"), snr=15),
        "esp32_snr25": dict(comps=("noise", "phase", "agc", "quant", "loss"), snr=25),
        "esp32_snr35": dict(comps=("noise", "phase", "agc", "quant", "loss"), snr=35)}
BINS = ((0.4, 1.0), (1.0, 2.0), (2.0, 99.0))
PARTS = [g for _, parts in D.body_groups("parts") for g in parts]


class PilotRoom(G.RoomData):
    """Pilot caches (frozen design): S per stop (PS_ or the dev_21 32-position S_), Tx -> body paths at stop c only
    (PT_ or dev_21 T_ at c; shared by every stop), empty CFR per stop (PT_/T_ at c, PE_ or dev_21 T_ elsewhere)."""

    def __init__(self, room, n_pos=16):
        self.room, self.tk, self.R = room, "robot_side", G.ROOMS[room]
        self.pos = np.asarray(self.R["positions_world"], float)[:n_pos]
        self.stops = {}
        tc = G.load(f"PT_{room}_c") or G.load(f"T_{room}_robot_side_c")
        if tc is None:
            return
        inc = [tc[f"inc/{q}"] for q in range(n_pos)]
        for s_ in self.R["stops"]:
            S_ = G.load(f"PS_{room}_{s_}") or G.load(f"S_{room}_src_{s_}")
            E_ = tc if s_ == "c" else (G.load(f"PE_{room}_{s_}") or G.load(f"T_{room}_robot_side_{s_}"))
            if S_ is None or E_ is None:
                continue
            self.stops[s_] = dict(empty=D.empty_cfr(E_["txrx"]), inc=inc, out=[S_[f"out/{q}"] for q in range(n_pos)], n=n_pos)


class Precomp:
    """Per (stop, position): pruned path rows, PO matrix S (torso reference, true yaw) and frequency terms."""

    def __init__(self, rd, s, p, inc_rows):
        ri, _ = D.prune(inc_rows)
        ro, _ = D.prune(rd.stops[s]["out"][p])
        self.ki, self.kj = ri[:, 3:6], -ro[:, 3:6]
        ref = rd.ref(p)[0]
        self.S = H.scatter_matrix(PARTS, self.ki, self.kj, ref, G.yaw_of(rd.room, p), ri[:, 2] * D.C0, ro[:, 2] * D.C0)
        self.Ci, self.Cj = D.coef(ri), D.coef(ro)
        self.SC = self.S[:, :, None] * self.Cj[None]                          # [Ni, Nj, F]
        self.empty = rd.stops[s]["empty"]

    def body(self, delta10):
        A = np.exp(-1j * H.K * (delta10 @ self.ki.T))                         # [T, Ni]
        B = np.exp(1j * H.K * (delta10 @ self.kj.T))                          # [T, Nj]
        M = np.einsum("ijf,tj->tif", self.SC, B)
        return np.einsum("ti,if,tif->tf", A, self.Ci, M)

    def derivs(self):
        b0 = np.einsum("ijf,if->f", self.SC, self.Ci)
        out = []
        for ax in (0, 1):
            w = (-1j * H.K) * (self.ki[:, ax][:, None] - self.kj[:, ax][None])
            out.append(np.einsum("ij,ijf,if->f", w, self.SC, self.Ci))
        return b0, out


def window(pc, delta100, gain):
    n = len(delta100)
    d10 = delta100[::10]
    if len(d10) * 10 < n:
        d10 = np.vstack([d10, delta100[-1:]])
    return (pc.empty[None] + gain * D.upsample(pc.body(d10), n)).astype(np.complex64)


def pde_basis(pc, gain):
    b0, (dx, dy) = pc.derivs()
    h0 = pc.empty + gain * b0
    cols = []
    for d in (dx, dy):
        g = np.conj(h0) * gain * d / np.abs(h0) ** 2
        cols += [g.real, g.imag]
    Bm = np.stack(cols, 1)
    Bm = Bm - Bm.mean(0, keepdims=True)
    u, sv, _ = np.linalg.svd(Bm, full_matrices=False)
    return u[:, sv > 1e-6 * sv[0]] if sv[0] > 0 else u[:, :0]


def bandpass(x, fs, lo=0.1, hi=2.0):
    X = np.fft.rfft(x - x.mean(0), axis=0)
    f = np.fft.rfftfreq(len(x), 1 / fs)
    X[(f < lo) | (f > hi)] = 0
    return np.fft.irfft(X, n=len(x), axis=0)


def eval_room(args):
    room, cand, designs, motions, conds, R, gains, inc_mode = args
    rd = PilotRoom(room) if inc_mode == "pilot" else G.RoomData(room, "robot_side")
    if inc_mode == "shared_c":
        for s in rd.stops:
            rd.stops[s]["inc"] = rd.stops["c"]["inc"]
    pcs = {}

    def pc(s, p):
        if (s, p) not in pcs:
            pcs[(s, p)] = Precomp(rd, s, p, rd.stops[s]["inc"][p])
        return pcs[(s, p)]
    P = rd.pos[cand]
    dist = np.linalg.norm(P[:, None] - P[None], axis=2)
    medoid = int(np.argmin(dist.sum(1)))
    res = dict(room=room, candidates=list(map(int, cand)), medoid=int(cand[medoid]), pde=[], tpl=[], disc=[], levels=[], ambiguity=[])
    for gain_db in gains:
        gain = 0.0 if gain_db is None else 10 ** (gain_db / 20)
        gtag = "no_person" if gain_db is None else f"{gain_db:+g}dB"
        bases = {}
        for dn in designs:
            dz = rd.R["designs"][dn]
            n = int(round(dz["mission_s"] * 100)) + 10
            cg = conds if gain_db in (0.0, None) else [c for c in conds if c in ("clean_amplitude", "esp32")]
            for mk in motions:
                feats = {c: {} for c in cg}
                for ci, p in enumerate(cand):
                    for r in range(R):
                        delta = G.motion(mk, n, [G.stable(room), p, G.MOTIONS.index(mk), r])
                        hw = [window(pc(w["stop"], p), delta[w["k0"]:w["k1"]], gain) for w in dz["windows"]]
                        if r == 0 and gain_db is not None:
                            lv = [10 * np.log10(np.mean(np.abs(h - h.mean(0)) ** 2) / np.mean(np.abs(h.mean(0)) ** 2) + 1e-30) for h in hw]
                            res["levels"].append(dict(gain=gtag, design=dn, motion=mk, p=int(p), dyn_static_dB=float(np.mean(lv))))
                        for cname in cg:
                            rng = np.random.default_rng([G.stable(room), int(p), G.MOTIONS.index(mk), r, len(cname) * 31 + sum(map(ord, cname)), 977])
                            st = [O.stream(h[None], COND[cname], rng)[0] for h in hw]
                            feats[cname].setdefault(ci, []).append(O.features(st))
                            if cname == "clean_complex":
                                continue
                            sc = np.zeros(len(cand))
                            for w, d in zip(dz["windows"], st):
                                key = (w["stop"], gtag)
                                if key not in bases:
                                    bases[key] = [pde_basis(pc(w["stop"], q), gain if gain > 0 else 1.0) for q in cand]
                                dd = bandpass(d, 25.0)
                                U = np.linalg.svd(dd - dd.mean(0), full_matrices=False)[2][:2].T
                                for k, Q in enumerate(bases[key]):
                                    sc[k] += ((Q.T @ U) ** 2).sum() / 2
                            best = int(np.argmax(sc))
                            res["pde"].append(dict(gain=gtag, design=dn, motion=mk, cond=cname, p=int(p), r=r,
                                                   err=float(dist[ci, best]), medoid=float(dist[ci, medoid]),
                                                   random=float(dist[ci].mean()), n_cand=len(cand)))
                            if r == 0:
                                res["ambiguity"].append(dict(gain=gtag, design=dn, motion=mk, cond=cname, p=int(p),
                                                             n_within_5pct=int((sc >= 0.95 * sc.max()).sum()),
                                                             margin=float((sc.max() - np.sort(sc)[-2]) / (sc.max() + 1e-30))))
                for cname in cg:
                    F = feats[cname]
                    Fa = np.array([F[c] for c in range(len(cand))])                   # [C, R, d]
                    for ci in range(len(cand)):
                        for r in range(R):
                            others = [k for k in range(R) if k != r]
                            T = Fa[:, others].mean(1)                                  # templates without realization r
                            dd = np.linalg.norm(T - Fa[ci, r][None], axis=1)
                            best = int(np.argmin(dd)) if np.ptp(dd) > 0 else medoid
                            res["tpl"].append(dict(gain=gtag, design=dn, motion=mk, cond=cname, p=int(cand[ci]), r=r, err=float(dist[ci, best]),
                                                   medoid=float(dist[ci, medoid]), random=float(dist[ci].mean()), n_cand=len(cand)))
                    for a in range(len(cand)):
                        for b in range(a + 1, len(cand)):
                            sep = float(dist[a, b])
                            Xa, Xb = np.array(F[a]), np.array(F[b])
                            for shuffled in (False, True):
                                X = np.vstack([Xa, Xb]); y = np.r_[np.zeros(len(Xa)), np.ones(len(Xb))]
                                h = R // 2
                                idx0, idx1 = np.flatnonzero(y == 0), np.flatnonzero(y == 1)
                                ok = []
                                for tr0, tr1 in ((idx0[:h], idx1[:h]), (idx0[h:], idx1[h:])):
                                    c0, c1 = X[tr0].mean(0), X[tr1].mean(0)
                                    te = np.setdiff1d(np.arange(len(X)), np.r_[tr0, tr1])
                                    yt = y[te] if not shuffled else np.random.default_rng([a, b, 5, len(ok)]).permutation(y[te])
                                    for i, yi in zip(te, yt):                # shuffled: test labels permuted independently
                                        d0, d1 = np.linalg.norm(X[i] - c0), np.linalg.norm(X[i] - c1)
                                        ok.append(0.5 if d0 == d1 else float((d1 < d0) == yi))
                                res["disc"].append(dict(gain=gtag, design=dn, motion=mk, cond=cname, sep=sep, shuffled=shuffled, acc=float(np.mean(ok))))
    return res


def summarize(rows, keys, val, extra=None):
    out = {}
    for r in rows:
        k = "|".join(str(r[x]) for x in keys)
        out.setdefault(k, []).append(r)
    return {k: val(v) for k, v in sorted(out.items())}


def pde_summary(v):
    e = np.array([x["err"] for x in v]); m = np.array([x["medoid"] for x in v]); rnd = np.array([x["random"] for x in v])
    return dict(n=len(e), median=float(np.median(e)), p90=float(np.quantile(e, .9)), within_0_5=float((e < .5).mean()),
                within_1=float((e < 1).mean()), within_2=float((e < 2).mean()), medoid_median=float(np.median(m)),
                random_median=float(np.median(rnd)), gain_vs_medoid_median=float(np.median(m) - np.median(e)))


def disc_summary(v):
    out = {}
    for lo, hi in BINS:
        a = [x["acc"] for x in v if lo <= x["sep"] < hi]
        out[f"{lo}-{hi}m"] = dict(n_pairs=len(a), mean=float(np.mean(a)) if a else None)
    return out


def run(rooms_cand, designs_of, motions, conds, R, gains, out_name, inc_mode=None, procs=6):
    jobs = [(rm, cand, designs_of[rm], [mk], conds, R, gains, inc_mode) for rm, cand in rooms_cand.items() for mk in motions]
    with Pool(min(procs, len(jobs))) as pool:
        res = pool.map(eval_room, jobs)
    out = dict(rooms=list(rooms_cand), R=R, motions=motions, conds=conds, gains=[str(g) for g in gains], inc_mode=inc_mode, raw=res)
    allp = [x for r in res for x in r["pde"]]
    alld = [x for r in res for x in r["disc"]]
    out["pde"] = summarize(allp, ("gain", "design", "motion", "cond"), pde_summary)
    out["tpl"] = summarize([x for r in res for x in r["tpl"]], ("gain", "design", "motion", "cond"), pde_summary)
    out["disc"] = summarize([x for x in alld if not x["shuffled"]], ("gain", "design", "motion", "cond"), disc_summary)
    out["disc_shuffled"] = summarize([x for x in alld if x["shuffled"]], ("gain", "cond"), disc_summary)
    out["levels"] = summarize([x for r in res for x in r["levels"]], ("gain", "design", "motion"),
                              lambda v: dict(median_dB=float(np.median([x["dyn_static_dB"] for x in v])),
                                             p10=float(np.quantile([x["dyn_static_dB"] for x in v], .1)),
                                             p90=float(np.quantile([x["dyn_static_dB"] for x in v], .9))))
    out["ambiguity"] = summarize([x for r in res for x in r["ambiguity"]], ("gain", "design", "motion", "cond"),
                                 lambda v: dict(median_n_within_5pct=float(np.median([x["n_within_5pct"] for x in v])),
                                                median_margin=float(np.median([x["margin"] for x in v]))))
    (ROOT / "slam_out/v6_next/gpua" / out_name).write_text(json.dumps(out))
    return out


if __name__ == "__main__":
    import time
    t0 = time.time()
    if len(sys.argv) > 1 and sys.argv[1] == "pilot":
        pil = json.loads((ROOT / "slam_out/v6_next/04_dataset_design/pilot_frozen.json").read_text())
        rooms = {r: np.arange(16) for r in pil["positions"]}
        o = run(rooms, pil["designs"], list(G.MOTIONS), list(COND), 6, [0.0, 4.0, 7.0, None], "pilot_eval.json", inc_mode="pilot", procs=8)
        print("seconds", round(time.time() - t0))
    else:
        # Phase 0: dev_21 existing caches (s1, c, s3 -> designs A, D, E1), 32 positions, all controls
        rd_designs = [d for d in ("A", "D", "E1") if G.ROOMS["dev_21"]["designs"][d]["available"]]
        o = run({"dev_21": np.arange(32)}, {"dev_21": rd_designs}, list(G.MOTIONS), list(COND), 6, [0.0, None],
                "phase0_dev21_eval.json", procs=4)
        print("seconds", round(time.time() - t0))
