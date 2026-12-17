"""Transfer 08 phase 3: directional localization study (RULES P3-A1). Existing 163 walking missions, design A (s0).
Learned MLP probes, building-grouped 4-fold CV, 3 seeds; controls; balanced + natural metrics; building bootstrap.
    python simulation/v6next/t8p3_direction.py -> transfer_08_phase3/direction.json"""
import json
import sys
import zlib
from pathlib import Path

import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "simulation/v6next"), str(ROOT / "slam"), str(ROOT)]
import t8p3_lib as L  # noqa: E402
import t8p2_learn as P2  # noqa: E402
import t6_walk as w  # noqa: E402

BIN = ("A_left_of_link", "B_left_of_heading", "C_ahead", "G_near_robot", "H_near_tx")
MODELS = ("geometry", "map", "map_tx", "csi", "csi_tx", "csi_map", "full", "shuffled_csi", "shuffled_tx", "no_person", "planted")


def targets(r):
    p = r["traj"][-1]; tx = r["tx"]
    u = tx / np.linalg.norm(tx); v = np.array([-u[1], u[0]])
    along, perp = p @ u, p @ v
    d = np.linalg.norm(p); dtx = np.linalg.norm(p - tx); ang = np.arctan2(p[1], p[0])
    lab = dict(A_left_of_link=(perp > 0, abs(perp) >= .3), B_left_of_heading=(p[1] > 0, abs(p[1]) >= .3), C_ahead=(p[0] > 0, abs(p[0]) >= .3),
               G_near_robot=(d < 3.5, abs(d - 3.5) >= .3), H_near_tx=(dtx < 3.5, abs(dtx - 3.5) >= .3))
    quad = int(p[0] < 0) * 2 + int(p[1] < 0)
    sec = int(((ang + np.pi) / (2 * np.pi) * 8) % 8)
    return lab, dict(quadrant=quad, sector8=sec), dict(along=along, perp_signed=perp, perp_abs=abs(perp), angle=ang)


def map_feats(name, rng):
    z = np.load(w.OUT / (name + ".npz"))
    r = z["ranges"]
    r = np.where(r < w.lc.MAX_RANGE, np.clip(r + rng.normal(0, .01, 360), .12, w.lc.MAX_RANGE), r)
    return np.log(r.reshape(36, 10).min(1) + .1)


def plant(r, rng, left):
    """Planted direction (positive control): pre-noise 2% modulation at 1.0 Hz (left) or 2.2 Hz (right)."""
    out = []
    for k in range(3):
        sig = .02 * r["empty"]["A"][k].mean(); c = r["clean"]["A"][k]
        t = np.arange(400) / 100. + k * 4
        c = c * (1 + .02 * np.sin(2 * np.pi * (1.0 if left else 2.2) * t))[:, None]
        out.append(np.abs(c + sig * rng.standard_normal((400, 52))))
    return P2.ws.describe(np.stack(out).astype("f")).ravel()


def features(rows, model, rep, lab_a):
    X = []
    for i, r in enumerate(rows):
        rng = np.random.default_rng(zlib.crc32(f"{r['room']}|{r['mi']}|{rep}".encode()))
        if model == "planted":
            c = plant(r, rng, lab_a[i])
        elif model == "no_person":
            c = P2.observe(r, "A", rng, empty=True).ravel()
        else:
            c = P2.observe(r, "A", rng).ravel()
        m = map_feats(r["room"], np.random.default_rng(zlib.crc32(f"map|{r['room']}|{r['mi']}|{rep}".encode())))
        t = np.r_[r["tx"] / 3, np.linalg.norm(r["tx"]) / 3]
        use = dict(geometry=(t,), map=(m,), map_tx=(m, t), csi=(c,), csi_tx=(c, t), csi_map=(c, m), full=(c, m, t),
                   shuffled_csi=(c, m, t), shuffled_tx=(c, m, t), no_person=(c, m, t), planted=(c, m, t))[model]
        X.append(np.concatenate(use))
    return np.array(X, "f")


class MLP(nn.Module):
    def __init__(self, n, o):
        super().__init__()
        self.f = nn.Sequential(nn.Linear(n, 48), nn.SiLU(), nn.Linear(48, 32), nn.SiLU(), nn.Linear(32, o))

    def forward(self, x):
        return self.f(x)


def fit_predict(Xtr, ytr, Xte, kind, nout):
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
    preds = []
    for s in P2.SEEDS:
        torch.manual_seed(s); rng = np.random.default_rng(s)
        net = MLP(Xtr.shape[1], nout); opt = torch.optim.AdamW(net.parameters(), lr=3e-3, weight_decay=2e-2)
        ym, ys = (ytr.mean(0), ytr.std(0) + 1e-6) if kind == "reg" else (0, 1)
        if kind == "cls":
            wts = torch.tensor(len(ytr) / (nout * np.bincount(ytr.astype(int), minlength=nout).clip(1)), dtype=torch.float32)
        for step in range(400):
            j = rng.integers(len(Xtr), size=64)
            o = net(L.T_((Xtr[j] - mu) / sd))
            if kind == "cls":
                loss = nn.functional.cross_entropy(o, torch.tensor(ytr[j], dtype=torch.long), weight=wts)
            else:
                loss = ((o - L.T_((ytr[j] - ym) / ys)) ** 2).mean()
            opt.zero_grad(); loss.backward(); opt.step()
        with torch.no_grad():
            o = net(L.T_((Xte - mu) / sd))
            preds.append(o.softmax(1).numpy() if kind == "cls" else o.numpy() * ys + ym)
    return np.mean(preds, 0)


def cv(rows, model, ytask, kind, nout, valid, lab_a):
    rooms = np.array([r["room"] for r in rows]); ub = np.unique(rooms)
    fold = {u: i % 4 for i, u in enumerate(np.random.default_rng(3).permutation(ub))}
    F = np.array([fold[r] for r in rooms])
    Xs = [features(rows, model, rep, lab_a) for rep in range(4)] + [features(rows, model, 100, lab_a)]
    pred = np.zeros((len(rows), nout))
    for k in range(4):
        tr = np.flatnonzero((F != k) & valid); te = np.flatnonzero(F == k)
        Xtr = np.concatenate([X[tr] for X in Xs[:4]]); ytr = np.tile(ytask[tr], (4,) + (1,) * (ytask.ndim - 1)) if ytask.ndim > 1 else np.tile(ytask[tr], 4)
        Xte = Xs[4][te].copy()
        if model == "shuffled_csi":
            nc = 69
            for X_, idx in ((Xtr, np.tile(tr, 4)), (Xte, te)):
                for u in np.unique(rooms[idx]):
                    m = np.flatnonzero(rooms[idx] == u); X_[m, :nc] = X_[np.random.default_rng(5).permutation(m), :nc]
        if model == "shuffled_tx":
            for X_ in (Xtr, Xte):
                X_[:, -3:] = X_[np.random.default_rng(6).permutation(len(X_)), -3:]
        pred[te] = fit_predict(Xtr, ytr, Xte, kind, nout)
    return pred


def bal_acc(y, p, n):
    rec = [np.mean(p[y == c] == c) for c in range(n) if (y == c).any()]
    return float(np.mean(rec))


def boot_bal(y, pa, pb, rooms, n, B=5000):
    ub = np.unique(rooms); ix = {u: np.flatnonzero(rooms == u) for u in ub}; rng = np.random.default_rng(745); out = []
    for _ in range(B):
        s = np.concatenate([ix[u] for u in rng.choice(ub, len(ub))])
        out.append(bal_acc(y[s], pa[s], n) - (bal_acc(y[s], pb[s], n) if pb is not None else 0))
    return [float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))]


def main():
    torch.set_num_threads(6)
    rows = P2.build("walk12")
    T = [targets(r) for r in rows]
    rooms = np.array([r["room"] for r in rows])
    lab_a = np.array([t[0]["A_left_of_link"][0] for t in T])
    res = dict(n=len(rows), buildings=len(set(rooms)), binary={}, multiclass={}, regression={})
    for tg in BIN:
        y = np.array([t[0][tg][0] for t in T], int); valid = np.array([t[0][tg][1] for t in T])
        out = dict(n_valid=int(valid.sum()), positive_rate=float(y[valid].mean()))
        maj = int(np.round(y[valid].mean()))
        out["majority"] = dict(accuracy=float((y[valid] == maj).mean()), balanced=.5)
        P = {}
        for m in MODELS:
            pr = cv(rows, m, y, "cls", 2, valid, lab_a); P[m] = pr.argmax(1)
            yy, pp = y[valid], P[m][valid]
            cm = [[int(((yy == a) & (pp == b)).sum()) for b in (0, 1)] for a in (0, 1)]
            tp = cm[1][1]; f1p = 2 * tp / max(1, 2 * tp + cm[0][1] + cm[1][0]); tn = cm[0][0]; f1n = 2 * tn / max(1, 2 * tn + cm[0][1] + cm[1][0])
            out[m] = dict(accuracy=float((yy == pp).mean()), balanced=bal_acc(yy, pp, 2), macro_f1=(f1p + f1n) / 2, confusion=cm,
                          ci=boot_bal(yy, pp, None, rooms[valid], 2))
        nonc = max(("geometry", "map", "map_tx", "shuffled_csi", "no_person"), key=lambda k: out[k]["balanced"])
        out["strongest_non_csi_or_control"] = nonc
        out["full_minus_best"] = dict(diff=out["full"]["balanced"] - out[nonc]["balanced"], ci=boot_bal(y[valid], P["full"][valid], P[nonc][valid], rooms[valid], 2))
        wrong = valid & (P["map_tx"] != y)
        out["full_when_map_tx_wrong"] = dict(n=int(wrong.sum()), accuracy=float((P["full"][wrong] == y[wrong]).mean()) if wrong.any() else None)
        both = [u for u in np.unique(rooms[valid]) if len(set(y[valid & (rooms == u)])) == 2]
        out["buildings_with_both_sides"] = len(both)
        if both:
            m_ = valid & np.isin(rooms, both)
            out["matched_both_sides"] = {k: bal_acc(y[m_], P[k][m_], 2) for k in ("map_tx", "full", "shuffled_csi")}
        out["rule"] = dict(bal_ge_65=out["full"]["balanced"] >= .65, gain_ge_5_ci=out["full_minus_best"]["diff"] >= .05 and out["full_minus_best"]["ci"][0] > 0,
                           planted_ge_80=out["planted"]["balanced"] >= .80,
                           negatives_ok=max(out["no_person"]["balanced"], out["shuffled_csi"]["balanced"]) <= max(out[k]["balanced"] for k in ("geometry", "map", "map_tx")) + .02)
        out["passed"] = bool(all(out["rule"].values()))
        res["binary"][tg] = out
        print(tg, {m: round(out[m]["balanced"], 3) for m in MODELS}, "gain", round(out["full_minus_best"]["diff"], 3), [round(c, 3) for c in out["full_minus_best"]["ci"]], "passed", out["passed"], flush=True)
    for tg, n in (("quadrant", 4), ("sector8", 8)):
        y = np.array([t[1][tg] for t in T]); valid = np.ones(len(y), bool)
        res["multiclass"][tg] = {m: bal_acc(y, cv(rows, m, y, "cls", n, valid, lab_a).argmax(1), n) for m in ("map_tx", "full", "shuffled_csi", "no_person")}
        print(tg, {k: round(v, 3) for k, v in res["multiclass"][tg].items()}, flush=True)
    yreg = np.array([[t[2]["along"], t[2]["perp_signed"], t[2]["perp_abs"], np.sin(t[2]["angle"]), np.cos(t[2]["angle"])] for t in T])
    for m in ("map_tx", "full", "shuffled_csi", "no_person"):
        p = cv(rows, m, yreg, "reg", 5, np.ones(len(rows), bool), lab_a)
        ang = np.abs(np.angle(np.exp(1j * (np.arctan2(p[:, 3], p[:, 4]) - np.arctan2(yreg[:, 3], yreg[:, 4])))))
        res["regression"][m] = dict(mae_along=float(np.abs(p[:, 0] - yreg[:, 0]).mean()), mae_perp_signed=float(np.abs(p[:, 1] - yreg[:, 1]).mean()),
                                    mae_perp_abs=float(np.abs(p[:, 2] - yreg[:, 2]).mean()), angle_err_median_deg=float(np.degrees(np.median(ang))))
        print("reg", m, {k: round(v, 3) for k, v in res["regression"][m].items()}, flush=True)
    (L.OUT / "direction.json").write_text(json.dumps(res, indent=1, default=float))


if __name__ == "__main__":
    main()
