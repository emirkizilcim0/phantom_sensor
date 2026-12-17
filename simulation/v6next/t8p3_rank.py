"""Transfer 08 phase 3: regional localization on existing walking data (design A at s0). Candidates come only from the
robot's own noisy scan at s0 (T4 Screen regions; top-k peaks / dense cells of the learned T6 search density).
Learned listwise scorer (+ learned 'none' logit); building-grouped 4-fold CV, 3 seeds; controls.
Primary (RULES): first-region within 2 m, side-balanced, Wi-Fi+map vs map-only and shuffled, >= +5 points, CI > 0.
    python simulation/v6next/t8p3_rank.py -> transfer_08_phase3/rank.json"""
import json
import sys
import zlib
from pathlib import Path

import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "simulation/v6next"), str(ROOT / "slam"), str(ROOT), str(ROOT / "simulation"), str(ROOT / "simulation/robot_testing")]
import t8p3_lib as L  # noqa: E402
import t8p2_learn as P2  # noqa: E402
import t6_walk as w  # noqa: E402
from models import walk_sensing as ws  # noqa: E402
from models.walk_search import XY  # noqa: E402

SETS = ("t4_3", "peaks_2", "peaks_5", "peaks_10", "dense")


def candidates(rows):
    """Per building (static scan at s0 with simulated range noise): candidate sets [k,2] and their map prior logits."""
    from t4_floor import Screen
    sc = Screen(); net = ws.load_search()
    out = {}
    for name in sorted(set(r["room"] for r in rows)):
        z = np.load(w.OUT / (name + ".npz"))
        rng = np.random.default_rng(zlib.crc32(f"scan|{name}".encode()))
        d = w.lc.to_rplidar(z["ranges"])[1]; d = np.where(d > 0, d + rng.normal(0, 10, 360), 0)
        img = ws.scan_map(d, 0)
        p, s = sc.candidates(*sc.encode(torch.tensor(img[None])), .45)
        heat = ws.spatial(net, img[None])[0][0]                                # learned hidden-target density [576]
        lg = np.log(heat + 1e-9)
        order = np.argsort(-heat); peaks = []
        for i in order:
            if all(np.linalg.norm(XY[i] - XY[j]) >= 1.2 for j in peaks):
                peaks.append(i)
            if len(peaks) == 10:
                break
        sets = {"t4_3": (p.numpy()[0], s.numpy()[0]), "peaks_2": (XY[peaks[:2]], lg[peaks[:2]]), "peaks_5": (XY[peaks[:5]], lg[peaks[:5]]),
                "peaks_10": (XY[peaks[:10]], lg[peaks[:10]]), "dense": (XY, lg)}
        out[name] = sets
    return out


class Rank(nn.Module):
    def __init__(self, nx):
        super().__init__()
        self.c = nn.Sequential(nn.Linear(nx, 32), nn.SiLU())
        self.s = nn.Sequential(nn.Linear(32 + 9, 48), nn.SiLU(), nn.Linear(48, 1))
        self.none = nn.Sequential(nn.Linear(32 + 1, 16), nn.SiLU(), nn.Linear(16, 1))

    def forward(self, x, tx, cand, prior):
        e = self.c(x); K = cand.shape[1]
        g = torch.cat([cand / 3, cand.norm(dim=-1, keepdim=True) / 3, (cand - tx[:, None]) / 3, (cand - tx[:, None]).norm(dim=-1, keepdim=True) / 3,
                       prior[..., None], (prior - prior.mean(1, keepdim=True))[..., None], torch.ones_like(prior[..., None])], -1)
        sc = self.s(torch.cat([e[:, None].expand(-1, K, -1), g], -1))[..., 0]
        return torch.cat([sc, self.none(torch.cat([e, torch.ones_like(e[:, :1])], -1))], 1)


def run(rows, C, cs, kind):
    rooms = np.array([r["room"] for r in rows]); ub = np.unique(rooms)
    fold = {u: i % 4 for i, u in enumerate(np.random.default_rng(3).permutation(ub))}
    F = np.array([fold[r] for r in rooms])
    y = np.stack([r["traj"][-1] for r in rows]); tx = np.stack([r["tx"] for r in rows]).astype("f")
    cand = np.stack([C[r["room"]][cs][0] for r in rows]).astype("f"); prior = np.stack([C[r["room"]][cs][1] for r in rows]).astype("f")
    e = np.linalg.norm(cand - y[:, None], axis=-1)
    tgt = np.where(e.min(1) < 2, e.argmin(1), cand.shape[1])                    # nearest covering candidate, else 'none'

    def X(i, rep):
        rng = np.random.default_rng(zlib.crc32(f"{rows[i]['room']}|{rows[i]['mi']}|{rep}".encode()))
        if kind in ("map_only", "random_labels_map"):
            return np.zeros(69, "f")
        return P2.observe(rows[i], "A", rng, empty=kind == "no_person").ravel()
    first = np.zeros(len(rows), int); scores = np.zeros((len(rows), cand.shape[1] + 1))
    for k in range(4):
        tr, te = np.flatnonzero(F != k), np.flatnonzero(F == k)
        Xtr = np.stack([X(i, rep) for rep in range(4) for i in tr]); trr = np.tile(tr, 4)
        ytr = tgt[trr].copy()
        if kind == "random_labels":
            ytr = np.random.default_rng(9).permutation(ytr)
        if kind == "shuffled_csi":
            for u in np.unique(rooms[trr]):
                m = np.flatnonzero(rooms[trr] == u); Xtr[m] = Xtr[np.random.default_rng(5).permutation(m)]
        Xte = np.stack([X(i, 100) for i in te])
        if kind == "shuffled_csi":
            for u in np.unique(rooms[te]):
                m = np.flatnonzero(rooms[te] == u); Xte[m] = Xte[np.random.default_rng(6).permutation(m)]
        mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
        S = 0
        for s in P2.SEEDS:
            torch.manual_seed(s); rng = np.random.default_rng(s)
            net = Rank(69); opt = torch.optim.AdamW(net.parameters(), lr=3e-3, weight_decay=2e-2)
            for step in range(500):
                j = rng.integers(len(Xtr), size=64)
                o = net(L.T_((Xtr[j] - mu) / sd), L.T_(tx[trr[j]]), L.T_(cand[trr[j]]), L.T_(prior[trr[j]]))
                loss = nn.functional.cross_entropy(o, torch.tensor(ytr[j], dtype=torch.long))
                opt.zero_grad(); loss.backward(); opt.step()
            with torch.no_grad():
                S = S + net(L.T_((Xte - mu) / sd), L.T_(tx[te]), L.T_(cand[te]), L.T_(prior[te])).log_softmax(1).numpy()
        scores[te] = S / len(P2.SEEDS)
    order = np.argsort(-scores[:, :-1], 1)
    hit = e[np.arange(len(rows))[:, None], order] < 2
    rr = np.where(hit.any(1), 1. / (hit.argmax(1) + 1), 0.)
    return dict(first=hit[:, 0].astype(float), top2=hit[:, :2].any(1).astype(float), top3=hit[:, :3].any(1).astype(float), mrr=rr,
                coverage=(e.min(1) < 2).astype(float), first_err=e[np.arange(len(rows)), order[:, 0]], order=order, none_p=np.exp(scores[:, -1]))


def side_balanced(v, y, idx=None):
    idx = np.arange(len(v)) if idx is None else idx
    left = y[idx, 1] > 0; wts = np.where(left, .5 / max(left.sum(), 1), .5 / max((~left).sum(), 1))
    return float((v[idx] * wts).sum() / wts.sum())


def boot(a, b, y, rooms, B=5000):
    ub = np.unique(rooms); ix = {u: np.flatnonzero(rooms == u) for u in ub}; rng = np.random.default_rng(745); out = []
    for _ in range(B):
        s = np.concatenate([ix[u] for u in rng.choice(ub, len(ub))])
        out.append(side_balanced(a, y, s) - side_balanced(b, y, s))
    return [float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))]


def main():
    torch.set_num_threads(6)
    rows = P2.build("walk12")
    rooms = np.array([r["room"] for r in rows]); y = np.stack([r["traj"][-1] for r in rows])
    C = candidates(rows)
    res = {}
    for cs in SETS:
        R = {kind: run(rows, C, cs, kind) for kind in ("wifi_map", "map_only", "shuffled_csi", "no_person", "random_labels")}
        prior_order = np.argsort(-np.stack([C[r["room"]][cs][1] for r in rows]), 1)
        e = np.linalg.norm(np.stack([C[r["room"]][cs][0] for r in rows]) - y[:, None], axis=-1)
        prior_first = (e[np.arange(len(rows)), prior_order[:, 0]] < 2).astype(float)
        out = dict(coverage=side_balanced(R["wifi_map"]["coverage"], y), prior_order_first=side_balanced(prior_first, y))
        for kind, r in R.items():
            out[kind] = dict(first=side_balanced(r["first"], y), top2=side_balanced(r["top2"], y), top3=side_balanced(r["top3"], y),
                             mrr=float(r["mrr"].mean()), median_first_err=float(np.median(r["first_err"])),
                             first_given_covered=float(r["first"][r["coverage"] > 0].mean()))
        best = max(("map_only", "shuffled_csi", "no_person"), key=lambda k: out[k]["first"])
        best = best if out[best]["first"] >= out["prior_order_first"] else "prior_order"
        base = R[best]["first"] if best != "prior_order" else prior_first
        out["strongest_control"] = best
        out["wifi_minus_strongest"] = dict(diff=out["wifi_map"]["first"] - (out[best]["first"] if best != "prior_order" else out["prior_order_first"]),
                                           ci=boot(R["wifi_map"]["first"], base, y, rooms))
        out["wifi_minus_map_only"] = dict(diff=out["wifi_map"]["first"] - out["map_only"]["first"], ci=boot(R["wifi_map"]["first"], R["map_only"]["first"], y, rooms))
        out["swap_rank_change_rate"] = float((R["wifi_map"]["order"][:, 0] != R["shuffled_csi"]["order"][:, 0]).mean())
        out["passed_primary"] = bool(cs == "t4_3" and out["wifi_minus_strongest"]["diff"] >= .05 and out["wifi_minus_strongest"]["ci"][0] > 0)
        res[cs] = out
        print(cs, "cov", round(out["coverage"], 3), {k: round(out[k]["first"], 3) for k in R}, "prior", round(out["prior_order_first"], 3),
              "gain", round(out["wifi_minus_strongest"]["diff"], 3), [round(c, 3) for c in out["wifi_minus_strongest"]["ci"]], flush=True)
    (L.OUT / "rank.json").write_text(json.dumps(res, indent=1, default=float))


if __name__ == "__main__":
    main()
