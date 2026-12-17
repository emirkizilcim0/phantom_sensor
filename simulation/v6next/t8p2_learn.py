"""Transfer 08 phase 2: frozen multi-stop learnability test (RULES.md + R1). CPU.
Designs A/B/C/D at an equal 1,200-packet budget; learned per-stop encoder + learned pooling; within-room pair test,
4-fold building CV, 3 seeds; controls; planted 2-D control injected BEFORE noise.
    python simulation/v6next/t8p2_learn.py COND   (walk | small)   -> transfer_08_phase2/learn_COND.json"""
import json
import sys
import zlib
from pathlib import Path

import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "slam"), str(ROOT / "simulation"), str(ROOT / "simulation/v6next")]
from models import walk_sensing as ws  # noqa: E402

CACHE = Path("D:/kiroshi_cache/v6_next/transfer_08_phase2")
OUT = ROOT / "slam_out/v6_next/transfer_08_phase2"
WIN = dict(A=[("s0", 700), ("s0", 1100), ("s0", 1500)], B=[("s0", 0), ("s0", 750), ("s0", 1500)],
           C=[("s0", 0), ("s1", 750), ("s2", 1500)], D=[("s0", 0), ("s1", 750), ("s3", 1500)])
SEEDS = (21, 22, 23)
NTR, NEV = 8, 4                                       # noise realizations for training / evaluation


def stop_xy(M, st):
    return {"s0": M["stops"]["B"][0], "s1": M["stops"]["C"][1], "s2": M["stops"]["C"][2], "s3": M["stops"]["D"][2]}[st]


def listen(z, mi, st, t0):
    """Clean 400-packet listen: s0 stream holds the whole mission; s1/s2/s3 hold their own 400-packet listens."""
    x = z[f"{mi}_{st}"]
    return x[t0:t0 + 400] if st == "s0" else x[:400]


def build(cond):
    names = json.loads((OUT / "missions.json").read_text())["selected"]
    rows = []
    for n in names:
        if cond == "walk12":                                  # R2: original walking (8-11) + extension (12..)
            M = {r["name"]: r for r in np.load(CACHE / "missions_v2.npy", allow_pickle=True)}
            ext = list(range(12, len(M[n]["traj"])))
            parts = [((8, 9, 10, 11), CACHE / "renders" / f"{n}_8-9-10-11.npz")] + ([(tuple(ext), CACHE / "renders" / f"{n}_{'-'.join(map(str, ext))}.npz")] if ext else [])
        else:
            M = {r["name"]: r for r in np.load(CACHE / "missions.npy", allow_pickle=True)}
            idx = dict(walk=(8, 9, 10, 11), small=(4, 5, 6, 7))[cond]
            parts = [(idx, CACHE / "renders" / f"{n}_{'-'.join(map(str, idx))}.npz")]
        for idx, f in parts:
          if not f.exists():
            continue
          z = np.load(f); m = M[n]; s0 = m["s0"]
          for mi in idx:
            traj = m["traj"][mi]
            rows.append(dict(room=n, mi=mi, y=traj[-1] - s0, tx=m["tx"] - s0, traj=traj - s0,
                             clean={d: np.stack([listen(z, mi, st, t0) for st, t0 in WIN[d]]) for d in WIN},
                             empty={d: np.stack([z[f"empty_{mi}_{st}"] for st, _ in WIN[d]]) for d in WIN},
                             recv={d: np.stack([stop_xy(m, st) - s0 for st, _ in WIN[d]]) for d in WIN},
                             t0={d: [t0 for _, t0 in WIN[d]] for d in WIN}))
    return rows


def observe(r, d, rng, plant=False, empty=False):
    """|clean + sigma Z|, sigma = 2% of each stop's noise-free empty mean (worker convention); plant before noise."""
    out = []
    for k in range(3):
        sig = .02 * r["empty"][d][k].mean()
        clean = np.repeat(r["empty"][d][k][None], 400, 0) if empty else r["clean"][d][k].copy()
        if plant:
            t = np.arange(400)
            pos = r["traj"][np.clip(r["t0"][d][k] + t, 0, len(r["traj"]) - 1)]
            f = .5 + .4 * np.linalg.norm(pos - r["recv"][d][k], axis=1)
            clean = clean * (1 + .02 * np.sin(2 * np.pi * np.cumsum(f) / 100.))[:, None]
        out.append(np.abs(clean + sig * rng.standard_normal((400, 52))))
    return ws.describe(np.stack(out).astype("f"))                                # [3, nd]


def nuisance(r, d):
    v = []
    for k in range(3):
        p = r["traj"][r["t0"][d][k]:r["t0"][d][k] + 400]
        sp = np.linalg.norm(np.diff(p, axis=0), axis=1) * 100
        h = p[-1] - p[0]
        v.append([sp.mean(), sp.std(), np.linalg.norm(h), np.cos(np.arctan2(h[1], h[0])), np.sin(np.arctan2(h[1], h[0])), p.std(0).sum()])
    return np.array(v, "f")


class Net(nn.Module):
    def __init__(self, nd, geo=True):
        super().__init__()
        self.geo = geo
        self.phi = nn.Sequential(nn.Linear(2 * nd + 11, 48), nn.SiLU(), nn.Linear(48, 32), nn.SiLU())
        self.psi = nn.Sequential(nn.Linear(64, 32), nn.SiLU(), nn.Linear(32, 1))

    def forward(self, x, recv, tx, cand):
        """x [B,3,nd], recv [B,3,2], tx [B,2], cand [B,C,2] -> [B,C]."""
        B, C = cand.shape[:2]
        dx = x - x[:, :1]
        rel = cand[:, :, None] - (recv[:, None] if self.geo else 0 * recv[:, None])
        g = torch.cat([rel / 3, rel.norm(dim=-1, keepdim=True) / 3, (cand - tx[:, None])[:, :, None].expand(-1, -1, 3, -1) / 3,
                       (cand - tx[:, None]).norm(dim=-1, keepdim=True)[:, :, None].expand(-1, -1, 3, -1) / 3,
                       (recv / 3 if self.geo else 0 * recv)[:, None].expand(-1, C, -1, -1),
                       cand[:, :, None].expand(-1, -1, 3, -1) / 3, torch.ones_like(rel[..., :1])], -1)
        h = self.phi(torch.cat([torch.cat([x, dx], -1)[:, None].expand(-1, C, -1, -1), g], -1))
        return self.psi(torch.cat([h.mean(2), h.amax(2)], -1))[..., 0]


def rotate(rng, *a):
    th = rng.uniform(0, 2 * np.pi); R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    if rng.random() < .5:
        R = R @ np.diag([1, -1])
    return [u @ R.T for u in a]


def run(rows, d, kind, seed_base=0):
    """kind: natural | geometry_only | csi_only | shuffled_csi | shuffled_poses | no_person | nuisance | planted"""
    rooms = np.array([r["room"] for r in rows]); ub = np.unique(rooms)
    fold = {u: i % 4 for i, u in enumerate(np.random.default_rng(3).permutation(ub))}
    F = np.array([fold[r] for r in rooms])
    feats = {}

    def X(i, rep):
        key = (i, rep)
        if key not in feats:
            rng = np.random.default_rng(zlib.crc32(f"{rows[i]['room']}|{rows[i]['mi']}|{rep}".encode()))
            if kind == "nuisance":
                feats[key] = nuisance(rows[i], d)
            else:
                feats[key] = observe(rows[i], d, rng, plant=kind == "planted", empty=kind == "no_person")
        return feats[key]
    per = {}
    for k in range(4):
        tr, te = np.flatnonzero(F != k), np.flatnonzero(F == k)
        nets = []
        for s in SEEDS:
            torch.manual_seed(s + seed_base); rng = np.random.default_rng(s)
            Xtr = np.stack([X(i, rep) for i in tr for rep in range(NTR)])
            if kind == "geometry_only":
                Xtr = Xtr * 0
            mu, sd = Xtr.reshape(-1, Xtr.shape[-1]).mean(0), Xtr.reshape(-1, Xtr.shape[-1]).std(0) + 1e-6
            net = Net(Xtr.shape[-1], geo=kind != "csi_only"); opt = torch.optim.AdamW(net.parameters(), lr=3e-3, weight_decay=1e-2)
            groups = {u: [j for j, i in enumerate(tr) if rooms[i] == u] for u in np.unique(rooms[tr])}
            for step in range(500):
                loss = 0
                for u in rng.choice(list(groups), 6):
                    g = groups[u]; rep = rng.integers(NTR, size=len(g))
                    x = np.stack([Xtr[j * NTR + rep[q]] for q, j in enumerate(g)])
                    if kind == "shuffled_csi":
                        x = x[rng.permutation(len(g))]
                    rc = np.stack([rows[tr[j]]["recv"][d] for j in g])
                    if kind == "shuffled_poses":
                        rc = rc[:, rng.permutation(3)]
                    y = np.stack([rows[tr[j]]["y"] for j in g]); tx = np.stack([rows[tr[j]]["tx"] for j in g])
                    rc, y, tx = rotate(rng, rc, y, tx)
                    T_ = lambda a: torch.tensor(a, dtype=torch.float32)
                    sc = net((T_(x) - T_(mu)) / T_(sd), T_(rc), T_(tx), T_(y)[None].expand(len(g), -1, -1))
                    loss = loss + nn.functional.cross_entropy(sc - sc.mean(1, keepdim=True), torch.arange(len(g)))
                opt.zero_grad(); (loss / 6).backward(); opt.step()
            nets.append((net, mu, sd))
        for u in np.unique(rooms[te]):
            g = [i for i in te if rooms[i] == u]
            accs = []
            for rep in range(NEV):
                rng = np.random.default_rng(1000 + rep)
                x = np.stack([X(i, 100 + rep) for i in g]) * (0 if kind == "geometry_only" else 1)
                if kind == "shuffled_csi":
                    x = x[rng.permutation(len(g))]
                rc = np.stack([rows[i]["recv"][d] for i in g])
                if kind == "shuffled_poses":
                    rc = rc[:, rng.permutation(3)]
                y = np.stack([rows[i]["y"] for i in g]); tx = np.stack([rows[i]["tx"] for i in g])
                T_ = lambda a: torch.tensor(a, dtype=torch.float32)
                with torch.no_grad():
                    S = sum(n((T_(x) - T_(mu)) / T_(sd), T_(rc), T_(tx), T_(y)[None].expand(len(g), -1, -1)) for n, mu, sd in nets).numpy()
                for a in range(len(g)):
                    for b in range(a + 1, len(g)):
                        if np.linalg.norm(y[a] - y[b]) < 1:
                            continue
                        dd = S[a, a] + S[b, b] - S[a, b] - S[b, a]
                        eq = abs(np.linalg.norm(y[a]) - np.linalg.norm(y[b])) < .4
                        accs.append((1. if dd > 1e-9 else .5 if abs(dd) <= 1e-9 else 0., eq))
            per[u] = accs
    allp = {u: float(np.mean([a for a, _ in v])) for u, v in per.items() if v}
    eqp = {u: float(np.mean([a for a, e in v if e])) for u, v in per.items() if any(e for _, e in v)}
    return dict(mean=float(np.mean(list(allp.values()))), per_building=allp, ci=ci(list(allp.values())),
                equidistant_mean=float(np.mean(list(eqp.values()))) if eqp else None, equidistant_buildings=len(eqp),
                pairs=int(sum(len(v) for v in per.values()) / NEV))


def ci(v):
    v = np.asarray(v)
    q = np.random.default_rng(745).integers(len(v), size=(5000, len(v)))
    return [float(np.percentile(v[q].mean(1), 2.5)), float(np.percentile(v[q].mean(1), 97.5))]


def diff(a, b):
    k = sorted(set(a["per_building"]) & set(b["per_building"]))
    v = np.array([a["per_building"][u] - b["per_building"][u] for u in k])
    return dict(mean=float(v.mean()), ci=ci(v))


def main():
    torch.set_num_threads(4)
    cond = sys.argv[1]
    rows = build(cond)
    res = dict(condition=cond, missions=len(rows), buildings=len(set(r["room"] for r in rows)))
    for d in "ABCD":
        res[d] = {"natural": run(rows, d, "natural"), "planted": run(rows, d, "planted")}
        print(d, "natural", round(res[d]["natural"]["mean"], 3), res[d]["natural"]["ci"], "planted", round(res[d]["planted"]["mean"], 3),
              "planted equidistant", res[d]["planted"]["equidistant_mean"], flush=True)
    for kind in ("geometry_only", "csi_only", "shuffled_csi", "shuffled_poses", "no_person", "nuisance"):
        res["D"][kind] = run(rows, "D", kind)
        print("D", kind, round(res["D"][kind]["mean"], 3), res["D"][kind]["ci"], flush=True)
    best = max("AB", key=lambda k: res[k]["natural"]["mean"])
    res["D_minus_best_AB"] = dict(baseline=best, **diff(res["D"]["natural"], res[best]["natural"]))
    res["D_minus_nuisance"] = diff(res["D"]["natural"], res["D"]["nuisance"])
    res["C_minus_B"] = diff(res["C"]["natural"], res["B"]["natural"]); res["D_minus_C"] = diff(res["D"]["natural"], res["C"]["natural"])
    D_ = res["D"]
    res["rule"] = dict(natural_ge_65=D_["natural"]["mean"] >= .65, gain_ge_5_ci_excl_0=res["D_minus_best_AB"]["mean"] >= .05 and res["D_minus_best_AB"]["ci"][0] > 0,
                       beats_nuisance=res["D_minus_nuisance"]["ci"][0] > 0,
                       planted_equidistant_ge_80=(D_["planted"]["equidistant_mean"] or 0) >= .80,
                       no_person_chance=.45 <= D_["no_person"]["mean"] <= .55, shuffled_chance=.45 <= D_["shuffled_csi"]["mean"] <= .55)
    res["established"] = bool(all(res["rule"].values()))
    (OUT / f"learn_{cond}.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({k: res[k] for k in ("D_minus_best_AB", "D_minus_nuisance", "C_minus_B", "D_minus_C", "rule", "established")}, indent=0))


if __name__ == "__main__":
    main()
