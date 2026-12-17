"""Transfer 08 B: matched OLD-worker vs T7 streams on the 32 T6 development layouts (train + val); same walks, robot
pose and Tx. Spatial information = supervised within-room pairwise matching with building-grouped 4-fold CV.
Controls (frozen in PLAN.md): no-person (empty-stop descriptors), geometry-only (descriptors zeroed), planted
location cue added BEFORE noise and normalisation (must reach >= 80%).
    python simulation/v6next/t8_spatial.py -> transfer_08/spatial.json"""
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "slam"), str(ROOT / "simulation"), str(ROOT / "simulation/v6next")]
from models import walk_sensing as ws  # noqa: E402

T6 = ROOT / "slam_out/v6_next/transfer_06"
T7 = ROOT / "slam_out/v6_next/transfer_07"
OUT = ROOT / "slam_out/v6_next/transfer_08"
SEEDS = (11, 12, 13)


def dev_rooms():
    return [m for m in json.loads((T6 / "rooms.json").read_text()) if m["part"] in ("train", "val")]


def plant(amp, y):
    """Positive control: a 2% amplitude modulation whose frequency encodes the target's distance from the robot."""
    t = np.arange(amp.shape[-2]) / 100.
    f = .5 + .4 * np.linalg.norm(y)
    return amp * (1 + .02 * np.sin(2 * np.pi * f * t))[:, None]


def build():
    data = dict(room=[], x_old=[], x_t7=[], x_old_plant=[], x_t7_plant=[], e_old=[], e_t7=[], y=[], tx=[], body_db=[])
    for m in dev_rooms():
        n = m["name"]
        z = np.load(T6 / (n + ".npz"))
        old = np.load(T6 / "radio" / (n + ".npy"))                   # [10, 800, 52] actual Pygame worker streams
        with np.load(T7 / f"field_{n}_r200000_50_1_0.npz") as q:
            field, static = q["field"].astype(complex), q["background"]
        rng = np.random.default_rng(808000 + m["seed"])
        y = z["walk"][:6, 799] - z["robot"]
        sig = .02 * abs(static).mean()
        t7 = np.stack([np.abs(np.abs(static + field[j]) + rng.normal(0, sig, (400, 52))) for j in range(6)]).astype("f")
        t7e = np.stack([np.abs(np.abs(static)[None].repeat(400, 0) + rng.normal(0, sig, (400, 52))) for _ in range(3)]).astype("f")
        o = old[:6, 400:800]
        data["room"].append(np.full(6, n)); data["y"].append(y); data["tx"].append(np.repeat((z["tx"] - z["robot"])[None], 6, 0))
        data["x_old"].append(ws.describe(o)); data["x_t7"].append(ws.describe(t7))
        data["x_old_plant"].append(ws.describe(np.stack([plant(o[j], y[j]) for j in range(6)])))
        data["x_t7_plant"].append(ws.describe(np.stack([plant(t7[j], y[j]) for j in range(6)])))
        data["e_old"].append(ws.describe(old[7:10, 400:800])); data["e_t7"].append(ws.describe(t7e))
        data["body_db"].append(20 * np.log10(np.sqrt((abs(field) ** 2).mean((1, 2))) / np.sqrt((abs(static) ** 2).mean())))
    return {k: np.concatenate(v) if k not in ("e_old", "e_t7") else np.stack(v) for k, v in data.items()}


class Match(nn.Module):
    def __init__(self, nx):
        super().__init__()
        self.f = nn.Sequential(nn.Linear(nx + 6, 32), nn.SiLU(), nn.Linear(32, 32), nn.SiLU(), nn.Linear(32, 1))

    def forward(self, x, p, tx):
        """x [B,nx], p [B,C,2] candidates, tx [B,2] -> [B,C]."""
        C = p.shape[1]
        g = torch.cat([p / 3, (p - tx[:, None]) / 3, p.norm(dim=-1, keepdim=True) / 3, (p - tx[:, None]).norm(dim=-1, keepdim=True) / 3], -1)
        return self.f(torch.cat([x[:, None].expand(-1, C, -1), g], -1))[..., 0]


def fit(x, y, tx, groups, seed):
    torch.manual_seed(seed)
    X, Y, TX = (torch.tensor(a, dtype=torch.float32) for a in (x, y, tx))
    mu, sd = X.mean(0), X.std(0) + 1e-6
    net = Match(x.shape[1]); opt = torch.optim.AdamW(net.parameters(), lr=3e-3, weight_decay=1e-2)
    G = [np.flatnonzero(groups == g) for g in np.unique(groups)]
    for step in range(600):
        idx = [G[i] for i in np.random.default_rng(seed * 1000 + step).choice(len(G), 8)]
        loss = 0
        for g in idx:
            s = net((X[g] - mu) / sd, Y[g][None].expand(len(g), -1, -1), TX[g])
            s = s - s.mean(1, keepdim=True)
            loss = loss + nn.functional.cross_entropy(s, torch.arange(len(g)))
        opt.zero_grad(); (loss / len(idx)).backward(); opt.step()
    return net, mu, sd


def pair_acc(nets, x, y, tx, groups):
    """Per-building mean pair accuracy over pairs with targets >= 1 m apart (ties count 0.5)."""
    X, Y, TX = (torch.tensor(a, dtype=torch.float32) for a in (x, y, tx))
    out = {}
    with torch.no_grad():
        for g in np.unique(groups):
            i = np.flatnonzero(groups == g)
            S = sum(net((X[i] - mu) / sd, Y[i][None].expand(len(i), -1, -1), TX[i]) for net, mu, sd in nets).numpy()
            acc = []
            for a in range(len(i)):
                for b in range(a + 1, len(i)):
                    if np.linalg.norm(y[i[a]] - y[i[b]]) < 1:
                        continue
                    d = S[a, a] + S[b, b] - S[a, b] - S[b, a]
                    acc.append(1. if d > 1e-9 else .5 if abs(d) <= 1e-9 else 0.)
            out[g] = float(np.mean(acc)) if acc else np.nan
    return out


def ci(v):
    v = np.asarray([a for a in v if np.isfinite(a)])
    q = np.random.default_rng(745).integers(len(v), size=(5000, len(v)))
    return [float(np.percentile(v[q].mean(1), 2.5)), float(np.percentile(v[q].mean(1), 97.5))]


def evaluate(D, key, empties=None, zero=False):
    rooms = D["room"]; ub = np.unique(rooms)
    fold = {r: i % 4 for i, r in enumerate(np.random.default_rng(3).permutation(ub))}
    f = np.array([fold[r] for r in rooms])
    res = {}
    for k in range(4):
        tr, te = f != k, f == k
        x = D[key] * (0 if zero else 1)
        nets = [fit(x[tr], D["y"][tr], D["tx"][tr], rooms[tr], s) for s in SEEDS]
        xt = x[te]
        if empties is not None:                                   # no-person: replace each hidden window by an empty one
            order = list(dict.fromkeys(rooms.tolist()))         # empties are stacked in development-room order
            E = D[empties]; idx = np.array([order.index(r) for r in rooms[te]])
            xt = E[idx, np.arange(te.sum()) % 3]
        res.update(pair_acc(nets, xt, D["y"][te], D["tx"][te], rooms[te]))
    v = np.array(list(res.values()))
    return dict(mean=float(np.nanmean(v)), ci=ci(v), per_building=res)


def main():
    torch.set_num_threads(4)
    D = build()
    json.dump(dict(fold_seed=3, rooms=sorted(set(D["room"].tolist()))), open(OUT / "spatial_folds.json", "w"))
    res = dict(n_windows=int(len(D["room"])), n_buildings=int(len(np.unique(D["room"]))),
               t7_body_db_median=float(np.median(D["body_db"])))
    for be in ("old", "t7"):
        r = dict(natural=evaluate(D, f"x_{be}"), no_person=evaluate(D, f"x_{be}", empties=f"e_{be}"),
                 geometry_only=evaluate(D, f"x_{be}", zero=True), planted=evaluate(D, f"x_{be}_plant"))
        r["present"] = bool(r["natural"]["mean"] >= .60 and r["natural"]["ci"][0] > .50 and .45 <= r["no_person"]["mean"] <= .55
                            and .45 <= r["geometry_only"]["mean"] <= .55 and r["planted"]["mean"] >= .80)
        r["positive_control_passed"] = bool(r["planted"]["mean"] >= .80)
        res[be] = r
        print(be, {k: (round(v["mean"], 3), [round(c, 3) for c in v["ci"]]) for k, v in r.items() if isinstance(v, dict)}, "present", r["present"], flush=True)
    a = np.array([res["t7"]["natural"]["per_building"][g] - res["old"]["natural"]["per_building"][g] for g in res["t7"]["natural"]["per_building"]])
    res["t7_minus_old"] = dict(mean=float(np.nanmean(a)), ci=ci(a))
    (OUT / "spatial.json").write_text(json.dumps(res, indent=1))
    print("t7-old", res["t7_minus_old"])


if __name__ == "__main__":
    main()
