"""Transfer 08 phase 3 shared tools: the phase-2 pair learner (t8p2_learn, unchanged) generalised with extra
controls (no_tx), lagged/averaged targets, and per-pair records for leak analysis. Same folds, seeds, steps."""
import sys
import zlib
from pathlib import Path

import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "slam"), str(ROOT / "simulation"), str(ROOT / "simulation/v6next")]
import t8p2_learn as P2  # noqa: E402

OUT = ROOT / "slam_out/v6_next/transfer_08_phase3"
T_ = lambda a: torch.tensor(np.asarray(a), dtype=torch.float32)


def target(r, spec):
    """spec: ('now',) | ('lag', seconds) | ('mean', seconds) relative to the end of the mission (t = 19 s)."""
    tr = r["traj"]
    if spec[0] == "now":
        return tr[-1]
    if spec[0] == "lag":
        return tr[-1 - int(round(spec[1] * 100))]
    return tr[-int(round(spec[1] * 100)):].mean(0)


def run(rows, d, kind, spec=("now",), feat_fn=None, seeds=P2.SEEDS):
    """Pair test identical to t8p2_learn.run plus kind 'no_tx', target spec, optional custom features.
    Returns summary and per-pair records (building, mission a, mission b, accuracy, equidistant, rep)."""
    rooms = np.array([r["room"] for r in rows]); ub = np.unique(rooms)
    fold = {u: i % 4 for i, u in enumerate(np.random.default_rng(3).permutation(ub))}
    F = np.array([fold[r] for r in rooms])
    Y = np.stack([target(r, spec) for r in rows])
    cache = {}

    def X(i, rep):
        if (i, rep) not in cache:
            rng = np.random.default_rng(zlib.crc32(f"{rows[i]['room']}|{rows[i]['mi']}|{rep}".encode()))
            if feat_fn is not None:
                cache[(i, rep)] = feat_fn(rows[i], d, rng, kind)
            elif kind == "nuisance":
                cache[(i, rep)] = P2.nuisance(rows[i], d)
            else:
                cache[(i, rep)] = P2.observe(rows[i], d, rng, plant=kind == "planted", empty=kind == "no_person")
        return cache[(i, rep)]
    recs = []
    for k in range(4):
        tr, te = np.flatnonzero(F != k), np.flatnonzero(F == k)
        nets = []
        for s in seeds:
            torch.manual_seed(s); rng = np.random.default_rng(s)
            Xtr = np.stack([X(i, rep) for i in tr for rep in range(P2.NTR)])
            if kind == "geometry_only":
                Xtr = Xtr * 0
            mu, sd = Xtr.reshape(-1, Xtr.shape[-1]).mean(0), Xtr.reshape(-1, Xtr.shape[-1]).std(0) + 1e-6
            net = P2.Net(Xtr.shape[-1], geo=kind != "csi_only"); opt = torch.optim.AdamW(net.parameters(), lr=3e-3, weight_decay=1e-2)
            groups = {u: [j for j, i in enumerate(tr) if rooms[i] == u] for u in np.unique(rooms[tr])}
            for step in range(500):
                loss = 0
                for u in rng.choice(list(groups), 6):
                    g = groups[u]; rep = rng.integers(P2.NTR, size=len(g))
                    x = np.stack([Xtr[j * P2.NTR + rep[q]] for q, j in enumerate(g)])
                    if kind == "shuffled_csi":
                        x = x[rng.permutation(len(g))]
                    rc = np.stack([rows[tr[j]]["recv"][d] for j in g])
                    if kind == "shuffled_poses":
                        rc = rc[:, rng.permutation(3)]
                    y = Y[tr[g]]; tx = np.stack([rows[tr[j]]["tx"] for j in g]) * (0 if kind == "no_tx" else 1)
                    rc, y, tx = P2.rotate(rng, rc, y, tx)
                    sc = net((T_(x) - T_(mu)) / T_(sd), T_(rc), T_(tx), T_(y)[None].expand(len(g), -1, -1))
                    loss = loss + nn.functional.cross_entropy(sc - sc.mean(1, keepdim=True), torch.arange(len(g)))
                opt.zero_grad(); (loss / 6).backward(); opt.step()
            nets.append((net, mu, sd))
        for u in np.unique(rooms[te]):
            g = [i for i in te if rooms[i] == u]
            for rep in range(P2.NEV):
                rng = np.random.default_rng(1000 + rep)
                x = np.stack([X(i, 100 + rep) for i in g]) * (0 if kind == "geometry_only" else 1)
                perm = rng.permutation(len(g)) if kind == "shuffled_csi" else np.arange(len(g))
                x = x[perm]
                rc = np.stack([rows[i]["recv"][d] for i in g])
                if kind == "shuffled_poses":
                    rc = rc[:, rng.permutation(3)]
                y = Y[g]; tx = np.stack([rows[i]["tx"] for i in g]) * (0 if kind == "no_tx" else 1)
                with torch.no_grad():
                    S = sum(n((T_(x) - T_(mu)) / T_(sd), T_(rc), T_(tx), T_(y)[None].expand(len(g), -1, -1)) for n, mu, sd in nets).numpy()
                for a in range(len(g)):
                    for b in range(a + 1, len(g)):
                        if np.linalg.norm(y[a] - y[b]) < 1:
                            continue
                        dd = S[a, a] + S[b, b] - S[a, b] - S[b, a]
                        recs.append((u, g[a], g[b], 1. if dd > 1e-9 else .5 if abs(dd) <= 1e-9 else 0.,
                                     abs(np.linalg.norm(y[a]) - np.linalg.norm(y[b])) < .4, rep))
    return summarise(recs), recs


def summarise(recs, keep=None):
    per = {}
    for u, a, b, acc, eq, rep in recs:
        if keep is None or keep(a, b):
            per.setdefault(u, []).append(acc)
    pb = {u: float(np.mean(v)) for u, v in per.items()}
    v = np.array(list(pb.values()))
    return dict(mean=float(v.mean()) if len(v) else None, ci=P2.ci(v) if len(v) > 1 else None, per_building=pb,
                buildings=len(pb), pairs=int(sum(len(x) for x in per.values()) / P2.NEV))


def diff(a, b):
    k = sorted(set(a["per_building"]) & set(b["per_building"]))
    v = np.array([a["per_building"][u] - b["per_building"][u] for u in k])
    return dict(mean=float(v.mean()), ci=P2.ci(v), buildings=len(k))
