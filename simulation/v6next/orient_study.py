"""Orientation-shortcut study (CPU, existing GPU-A pilot caches). DIAGNOSTIC ONLY.

GPU-A fixed the body yaw per (room, position), so all realizations of a position shared one orientation. This study
re-runs PDE-T (template identification, 16 candidates) and split-half discrimination with:
  fixed      original: yaw = f(room, position)
  random     yaw drawn independently per realization (uniform 0-2 pi)
  identical  yaw = 0 for every position and realization
  unseen     templates from realizations with yaw in [0, pi), the test realization with yaw in [pi, 2 pi)
Design A, breathing (B) and mild movement (L), ESP32 15-30 dB, R = 6 realizations, the four pilot rooms.

    python simulation/v6next/orient_study.py  -> slam_out/v6_next/gpua/orientation_study.json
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
import gpua_eval as E  # noqa: E402


class PY:
    """Pruned paths for one (stop, position); S computed for any yaw."""

    def __init__(self, rd, s, p):
        ri, _ = D.prune(rd.stops[s]["inc"][p]); ro, _ = D.prune(rd.stops[s]["out"][p])
        self.ki, self.kj, self.ri, self.ro = ri[:, 3:6], -ro[:, 3:6], ri, ro
        self.ref = rd.ref(p)[0]
        self.Ci, self.Cj = D.coef(ri), D.coef(ro)
        self.empty = rd.stops[s]["empty"]

    def window(self, yaw, delta100):
        S = H.scatter_matrix(E.PARTS, self.ki, self.kj, self.ref, yaw, self.ri[:, 2] * D.C0, self.ro[:, 2] * D.C0)
        SC = S[:, :, None] * self.Cj[None]
        n = len(delta100)
        d10 = delta100[::10]
        A = np.exp(-1j * H.K * (d10 @ self.ki.T)); B = np.exp(1j * H.K * (d10 @ self.kj.T))
        body = np.einsum("ti,if,tif->tf", A, self.Ci, np.einsum("ijf,tj->tif", SC, B))
        return (self.empty[None] + D.upsample(body, n)).astype(np.complex64)


def job(args):
    room, mk, mode = args
    rd = E.PilotRoom(room)
    dz = rd.R["designs"]["A"]
    n = int(round(dz["mission_s"] * 100)) + 10
    cand = np.arange(16)
    P = rd.pos[cand]
    dist = np.linalg.norm(P[:, None] - P[None], axis=2)
    medoid = int(np.argmin(dist.sum(1)))
    pys = {(w["stop"], p): PY(rd, w["stop"], p) for w in dz["windows"] for p in cand}
    R = 6
    feats = np.zeros((16, R), object)
    yaws = np.zeros((16, R))
    for p in cand:
        for r in range(R):
            rng = np.random.default_rng([G.stable(room), int(p), r, 4242])
            yaw = {"fixed": G.yaw_of(room, p), "random": rng.uniform(0, 2 * np.pi), "identical": 0.0,
                   "unseen": (rng.uniform(np.pi, 2 * np.pi) if r == R - 1 else rng.uniform(0, np.pi))}[mode]
            yaws[p, r] = yaw
            delta = G.motion(mk, n, [G.stable(room), int(p), G.MOTIONS.index(mk), r])
            hw = [pys[(w["stop"], p)].window(yaw, delta[w["k0"]:w["k1"]]) for w in dz["windows"]]
            st = [O.stream(h[None], E.COND["esp32"], np.random.default_rng([G.stable(room), int(p), r, 977]))[0] for h in hw]
            feats[p, r] = O.features(st)
    F = np.array([[feats[p, r] for r in range(R)] for p in cand])      # [16, R, d]
    errs = []
    tests = [R - 1] if mode == "unseen" else range(R)
    for p in cand:
        for r in tests:
            T = F[:, [k for k in range(R) if k != r]].mean(1)
            best = int(np.argmin(np.linalg.norm(T - F[p, r][None], axis=1)))
            errs.append(dict(err=float(dist[p, best]), medoid=float(dist[p, medoid])))
    acc = []
    for a in range(16):
        for b in range(a + 1, 16):
            if dist[a, b] < 1.0:
                continue
            ok = []
            for tr in (slice(0, 3), slice(3, 6)):
                te = slice(3, 6) if tr.start == 0 else slice(0, 3)
                c0, c1 = F[a, tr].mean(0), F[b, tr].mean(0)
                ok += [np.linalg.norm(x - c0) < np.linalg.norm(x - c1) for x in F[a, te]]
                ok += [np.linalg.norm(x - c1) < np.linalg.norm(x - c0) for x in F[b, te]]
            acc.append(np.mean(ok))
    return dict(room=room, motion=mk, mode=mode, errs=errs, disc_ge1m=float(np.mean(acc)))


def main():
    rooms = ["dev_21", "dev_22", "proc_15", "proc_20"]
    jobs = [(r, mk, m) for r in rooms for mk in ("B", "L") for m in ("fixed", "random", "identical", "unseen")]
    with Pool(8) as pool:
        out = pool.map(job, jobs)
    res = {}
    for mk in ("B", "L"):
        for m in ("fixed", "random", "identical", "unseen"):
            rows = [o for o in out if o["motion"] == mk and o["mode"] == m]
            e = np.array([x["err"] for o in rows for x in o["errs"]]); md = np.array([x["medoid"] for o in rows for x in o["errs"]])
            res[f"{mk}|{m}"] = dict(tpl_median=float(np.median(e)), within_1=float((e < 1).mean()), medoid_median=float(np.median(md)),
                                    disc_ge1m=float(np.mean([o["disc_ge1m"] for o in rows])), per_room_disc={o["room"]: o["disc_ge1m"] for o in rows})
    (ROOT / "slam_out/v6_next/gpua/orientation_study.json").write_text(json.dumps(res, indent=1))
    for k, v in res.items():
        print(f"{k:12s} TPL median {v['tpl_median']:.2f} <1m {v['within_1']:.2f} (medoid {v['medoid_median']:.2f}) disc>=1m {v['disc_ge1m']:.3f}")


if __name__ == "__main__":
    main()
