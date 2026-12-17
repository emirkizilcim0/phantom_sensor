"""Transfer 08 phase 3, Phase 1: what does the single-position walking cue represent? (design A, existing data, CPU)
(1) pair matching against lagged / averaged targets; (2) supervised neural probes to diagnostic quantities with
geometry-only, shuffled-CSI and nuisance baselines (building-grouped 4-fold CV, 3 seeds). Diagnostics only.
    python simulation/v6next/t8p3_phase1.py -> transfer_08_phase3/phase1.json"""
import json
import sys
import zlib
from pathlib import Path

import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "simulation/v6next")]
import t8p3_lib as L  # noqa: E402
import t8p2_learn as P2  # noqa: E402

SPECS = {"now": ("now",), "lag0.5": ("lag", .5), "lag1": ("lag", 1.), "lag2": ("lag", 2.), "lag4": ("lag", 4.),
         "mean_last4s": ("mean", 4.), "mean_12s": ("mean", 12.)}


def link_coords(p, tx):
    """Along / perpendicular coordinates of p relative to the receiver(0)->Tx line (diagnostic label only)."""
    u = tx / np.linalg.norm(tx); v = np.array([-u[1], u[0]])
    return p @ u, p @ v


def labels(r):
    p = r["traj"][-1]; tx = r["tx"]
    al, pe = link_coords(p, tx)
    d = np.linalg.norm(p); dprev = np.linalg.norm(r["traj"][-201])
    h = r["traj"][-1] - r["traj"][-51]
    ang = np.arctan2(p[1], p[0])
    return dict(dist_rx=d, dist_tx=np.linalg.norm(p - tx), along=al, perp_abs=abs(pe), sector8=int(((ang + np.pi) / (2 * np.pi) * 8) % 8),
                near=int(d < 3.5), approach=int(d < dprev), heading_radial=float(np.dot(h, p) / (np.linalg.norm(h) * d + 1e-9)))


class Probe(nn.Module):
    def __init__(self, nx, out):
        super().__init__()
        self.f = nn.Sequential(nn.Linear(nx, 32), nn.SiLU(), nn.Linear(32, 32), nn.SiLU(), nn.Linear(32, out))

    def forward(self, x):
        return self.f(x)


def probe(rows, kind):
    rooms = np.array([r["room"] for r in rows]); ub = np.unique(rooms)
    fold = {u: i % 4 for i, u in enumerate(np.random.default_rng(3).permutation(ub))}
    F = np.array([fold[r] for r in rooms])
    lab = [labels(r) for r in rows]

    def feats(i, rep):
        r = rows[i]
        rng = np.random.default_rng(zlib.crc32(f"{r['room']}|{r['mi']}|{rep}".encode()))
        if kind == "nuisance":
            x = P2.nuisance(r, "A").ravel()
        elif kind == "geometry_only":
            x = np.zeros(69)
        else:
            x = P2.observe(r, "A", rng).ravel()
        return np.r_[x, r["tx"] / 3, np.linalg.norm(r["tx"]) / 3]
    out = {}
    for name in lab[0]:
        cls = name in ("sector8", "near", "approach")
        nout = 8 if name == "sector8" else 2 if cls else 1
        yall = np.array([l[name] for l in lab], float)
        per = {}
        for k in range(4):
            tr, te = np.flatnonzero(F != k), np.flatnonzero(F == k)
            Xtr = np.stack([feats(i, rep) for i in tr for rep in range(4)]); ytr = np.repeat(yall[tr], 4)
            Xte = np.stack([feats(i, 100) for i in te]); yte = yall[te]
            if kind == "shuffled_csi":                         # permute CSI within building, keep labels/geometry
                for arr, idx in ((Xtr, np.repeat(tr, 4)), (Xte, te)):
                    for u in np.unique(rooms[idx]):
                        m = np.flatnonzero(rooms[idx] == u); arr[m, :-3] = arr[np.random.default_rng(7).permutation(m), :-3]
            mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
            preds = []
            for s in P2.SEEDS:
                torch.manual_seed(s)
                net = Probe(Xtr.shape[1], nout); opt = torch.optim.AdamW(net.parameters(), lr=3e-3, weight_decay=1e-2)
                ym, ys = (ytr.mean(), ytr.std() + 1e-6) if not cls else (0, 1)
                for _ in range(400):
                    j = np.random.default_rng(s + _).integers(len(Xtr), size=64)
                    o = net(L.T_((Xtr[j] - mu) / sd))
                    loss = nn.functional.cross_entropy(o, torch.tensor(ytr[j], dtype=torch.long)) if cls else ((o[:, 0] - L.T_((ytr[j] - ym) / ys)) ** 2).mean()
                    opt.zero_grad(); loss.backward(); opt.step()
                with torch.no_grad():
                    o = net(L.T_((Xte - mu) / sd))
                    preds.append(o.softmax(1).numpy() if cls else o[:, 0].numpy() * ys + ym)
            p = np.mean(preds, 0)
            for u in np.unique(rooms[te]):
                m = rooms[te] == u
                per.setdefault(u, ([], []))
                per[u][0].extend(p[m] if not cls else p[m].argmax(1)); per[u][1].extend(yte[m])
        if cls:
            score = {u: float(np.mean(np.array(a) == np.array(b))) for u, (a, b) in per.items()}
        else:
            score = {u: float(np.mean(np.abs(np.array(a) - np.array(b)))) for u, (a, b) in per.items()}   # MAE per building
        v = np.array(list(score.values()))
        out[name] = dict(metric="accuracy" if cls else "MAE", mean=float(v.mean()), per_building=score)
    return out


def main():
    torch.set_num_threads(6)
    rows = P2.build("walk12")
    res = dict(lag_pairs={}, probes={})
    for name, spec in SPECS.items():
        s, _ = L.run(rows, "A", "natural", spec=spec)
        res["lag_pairs"][name] = s
        print("lag", name, round(s["mean"], 3), [round(c, 3) for c in s["ci"]], s["pairs"], flush=True)
    for kind in ("natural", "geometry_only", "shuffled_csi", "nuisance"):
        res["probes"][kind] = probe(rows, kind)
        print("probe", kind, {k: round(v["mean"], 3) for k, v in res["probes"][kind].items()}, flush=True)
    cmp = {}
    for name in res["probes"]["natural"]:
        a = res["probes"]["natural"][name]; better_high = a["metric"] == "accuracy"
        for base in ("geometry_only", "shuffled_csi", "nuisance"):
            b = res["probes"][base][name]
            v = np.array([(a["per_building"][u] - b["per_building"][u]) * (1 if better_high else -1) for u in a["per_building"]])
            cmp[f"{name}_vs_{base}"] = dict(improvement=float(v.mean()), ci=P2.ci(v))
    res["probe_gain"] = cmp
    (L.OUT / "phase1.json").write_text(json.dumps(res, indent=1, default=float))
    for k, v in cmp.items():
        print(k, round(v["improvement"], 3), [round(c, 3) for c in v["ci"]])


if __name__ == "__main__":
    main()
