"""Transfer 08 phase 3 (P3-A2): the validated raw-amplitude CNN (4 s) applied to direction (A left/right of link,
H near Tx) and regional ranking (T4 three regions; peaks-10 secondary). CPU. Same folds/seeds; controls.
    python simulation/v6next/t8p3_rawloc.py -> transfer_08_phase3/rawloc.json"""
import json, sys, zlib, time
from pathlib import Path
import numpy as np
import torch
from torch import nn
ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "simulation/v6next"), str(ROOT / "slam"), str(ROOT), str(ROOT / "simulation"), str(ROOT / "simulation/robot_testing")]
import t8p3_lib as L, t8p2_learn as P2, t8p3_phase2 as P, t8p3_direction as DR, t8p3_rank as RK
W = 400


class Head(nn.Module):
    """Raw CNN embedding + optional map/Tx context -> class logits, or listwise candidate scores (+ none)."""
    def __init__(self, nctx, mode, nout=2):
        super().__init__()
        self.enc = P.Enc("raw"); self.mode = mode; e = self.enc.out
        if mode == "cls":
            self.h = nn.Sequential(nn.Linear(e + nctx, 48), nn.SiLU(), nn.Linear(48, nout))
        else:
            self.s = nn.Sequential(nn.Linear(e + 9, 48), nn.SiLU(), nn.Linear(48, 1)); self.none = nn.Sequential(nn.Linear(e, 16), nn.SiLU(), nn.Linear(16, 1))

    def forward(self, x, ctx=None, tx=None, cand=None, prior=None, use_csi=True):
        e = self.enc(x) * (1. if use_csi else 0.)
        if self.mode == "cls":
            return self.h(torch.cat([e, ctx], 1))
        K = cand.shape[1]
        g = torch.cat([cand / 3, cand.norm(dim=-1, keepdim=True) / 3, (cand - tx[:, None]) / 3, (cand - tx[:, None]).norm(dim=-1, keepdim=True) / 3,
                       prior[..., None], (prior - prior.mean(1, keepdim=True))[..., None], torch.ones_like(prior[..., None])], -1)
        return torch.cat([self.s(torch.cat([e[:, None].expand(-1, K, -1), g], -1))[..., 0], self.none(e)], 1)


def obs(arrays, idx, gen, kind, planted_left=None):
    clean, empty, traj = arrays
    c = clean[idx, -W:]
    if kind == "no_person":
        c = empty[idx][:, None].expand(-1, W, -1)
    if kind == "planted" and planted_left is not None:
        t = torch.arange(W) / 100.
        f = torch.where(torch.tensor(planted_left[idx]), 1.0, 2.2)[:, None]
        c = c * (1 + .02 * torch.sin(2 * np.pi * f * t))[..., None]
    sig = .02 * empty[idx].mean(1)[:, None, None]
    return (c + sig * torch.randn(c.shape, generator=gen)).abs()


def cv(rows, arrays, mode, kind, y, ctx=None, cand=None, prior=None, valid=None, planted_left=None, nout=2):
    rooms = np.array([r["room"] for r in rows]); ub = np.unique(rooms)
    fold = {u: i % 4 for i, u in enumerate(np.random.default_rng(3).permutation(ub))}
    F = np.array([fold[r] for r in rooms]); valid = np.ones(len(rows), bool) if valid is None else valid
    tx = torch.tensor(np.stack([r["tx"] for r in rows]), dtype=torch.float32)
    out = np.zeros((len(rows), nout if mode == "cls" else cand.shape[1] + 1))
    use_csi = kind not in ("map_only",)
    for k in range(4):
        tr = np.flatnonzero((F != k) & valid); te = np.flatnonzero(F == k)
        for s in P2.SEEDS:
            torch.manual_seed(s); rng = np.random.default_rng(s); gen = torch.Generator().manual_seed(s)
            net = Head(0 if ctx is None else ctx.shape[1], mode, nout); opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=1e-2)
            yt = y.copy()
            if kind == "random_labels":
                yt[tr] = np.random.default_rng(9).permutation(yt[tr])
            if mode == "cls":
                wts = torch.tensor(len(tr) / (nout * np.bincount(y[tr], minlength=nout).clip(1)), dtype=torch.float32)
            for step in range(400):
                j = rng.choice(tr, 48)
                x = obs(arrays, j, gen, kind, planted_left)
                if kind == "shuffled_csi":
                    perm = j.copy()
                    for u in np.unique(rooms[j]):
                        m = np.flatnonzero(rooms[j] == u); perm[m] = j[m][rng.permutation(len(m))]
                    x = obs(arrays, perm, gen, kind, planted_left)
                if mode == "cls":
                    o = net(x, torch.tensor(ctx[j], dtype=torch.float32), use_csi=use_csi)
                    loss = nn.functional.cross_entropy(o, torch.tensor(yt[j]), weight=wts)
                else:
                    o = net(x, tx=tx[j], cand=torch.tensor(cand[j]), prior=torch.tensor(prior[j]), use_csi=use_csi)
                    loss = nn.functional.cross_entropy(o, torch.tensor(yt[j]))
                opt.zero_grad(); loss.backward(); opt.step()
            net.eval()
            with torch.no_grad():
                g2 = torch.Generator().manual_seed(1000 + k)
                idx = te.copy()
                if kind == "shuffled_csi":
                    for u in np.unique(rooms[te]):
                        m = np.flatnonzero(rooms[te] == u); idx[m] = te[m][np.random.default_rng(6).permutation(len(m))]
                x = obs(arrays, idx, g2, kind, planted_left)
                o = net(x, torch.tensor(ctx[te], dtype=torch.float32), use_csi=use_csi) if mode == "cls" else \
                    net(x, tx=tx[te], cand=torch.tensor(cand[te]), prior=torch.tensor(prior[te]), use_csi=use_csi)
                out[te] += o.log_softmax(1).numpy() / len(P2.SEEDS)
    return out


def main():
    torch.set_num_threads(6)
    rows = P2.build("walk12"); arrays = tuple(torch.tensor(a) for a in P.mission_arrays(rows))
    rooms = np.array([r["room"] for r in rows]); res = dict(direction={}, ranking={})
    T = [DR.targets(r) for r in rows]
    mapf = np.stack([DR.map_feats(r["room"], np.random.default_rng(zlib.crc32(f"map|{r['room']}|{r['mi']}|0".encode()))) for r in rows])
    ctx = np.c_[mapf, np.stack([r["tx"] for r in rows]) / 3, np.linalg.norm(np.stack([r["tx"] for r in rows]), axis=1, keepdims=True) / 3].astype("f")
    left = np.array([t[0]["A_left_of_link"][0] for t in T])
    for tg in ("A_left_of_link", "H_near_tx"):
        y = np.array([t[0][tg][0] for t in T], int); valid = np.array([t[0][tg][1] for t in T])
        P_ = {}
        for kind in ("full", "map_only", "shuffled_csi", "no_person") + (("planted",) if tg == "A_left_of_link" else ()):
            t0 = time.time(); P_[kind] = cv(rows, arrays, "cls", kind, y, ctx=ctx, valid=valid, planted_left=left).argmax(1)
            print(tg, kind, round(DR.bal_acc(y[valid], P_[kind][valid], 2), 3), round(time.time() - t0), flush=True)
        o = {k: DR.bal_acc(y[valid], v[valid], 2) for k, v in P_.items()}
        best = max(("map_only", "shuffled_csi", "no_person"), key=lambda k: o[k])
        o["strongest"] = best; o["full_minus_best"] = dict(diff=o["full"] - o[best], ci=DR.boot_bal(y[valid], P_["full"][valid], P_[best][valid], rooms[valid], 2))
        o["passed"] = bool(o["full"] >= .65 and o["full_minus_best"]["diff"] >= .05 and o["full_minus_best"]["ci"][0] > 0 and (tg != "A_left_of_link" or o["planted"] >= .8))
        res["direction"][tg] = o; print(tg, o, flush=True)
    C = RK.candidates(rows); yv = np.stack([r["traj"][-1] for r in rows])
    for cs in ("t4_3", "peaks_10"):
        cand = np.stack([C[r["room"]][cs][0] for r in rows]).astype("f"); prior = np.stack([C[r["room"]][cs][1] for r in rows]).astype("f")
        e = np.linalg.norm(cand - yv[:, None], axis=-1); tgt = np.where(e.min(1) < 2, e.argmin(1), cand.shape[1])
        R = {}
        for kind in ("full", "map_only", "shuffled_csi", "no_person", "random_labels"):
            t0 = time.time(); sc = cv(rows, arrays, "rank", kind, tgt, cand=cand, prior=prior)
            first = e[np.arange(len(rows)), sc[:, :-1].argmax(1)] < 2
            R[kind] = first.astype(float); print(cs, kind, round(RK.side_balanced(R[kind], yv), 3), round(time.time() - t0), flush=True)
        pf = (e[np.arange(len(rows)), prior.argmax(1)] < 2).astype(float)
        o = {k: RK.side_balanced(v, yv) for k, v in R.items()}; o["prior_order"] = RK.side_balanced(pf, yv); o["coverage"] = RK.side_balanced((e.min(1) < 2).astype(float), yv)
        best = max(("map_only", "shuffled_csi", "no_person", "prior_order"), key=lambda k: o[k])
        o["strongest"] = best; base = pf if best == "prior_order" else R[best]
        o["full_minus_best"] = dict(diff=o["full"] - o[best], ci=RK.boot(R["full"], base, yv, rooms))
        o["passed_primary"] = bool(cs == "t4_3" and o["full_minus_best"]["diff"] >= .05 and o["full_minus_best"]["ci"][0] > 0)
        res["ranking"][cs] = o; print(cs, o, flush=True)
    (L.OUT / "rawloc.json").write_text(json.dumps(res, indent=1, default=float))


if __name__ == "__main__":
    main()
