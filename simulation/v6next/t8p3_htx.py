"""Transfer 08 phase 3, amendment P3-A3 (CPU): (verify) full frozen check of H_near_tx and secondary targets B/C/G with
the raw CNN, incl. planted-H, geometry-only, scan-only, shuffled-Tx and Holm; (aux) learned Tx-distance auxiliary
supervision for regional ranking (T4-3) and dense heatmaps. No distance formula at inference.
    python simulation/v6next/t8p3_htx.py verify | aux"""
import json
import sys
import time
import zlib
from pathlib import Path

import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "simulation/v6next"), str(ROOT / "slam"), str(ROOT), str(ROOT / "simulation"), str(ROOT / "simulation/robot_testing")]
import t8p3_lib as L  # noqa: E402
import t8p2_learn as P2  # noqa: E402
import t8p3_phase2 as P  # noqa: E402
import t8p3_direction as DR  # noqa: E402
import t8p3_rank as RK  # noqa: E402

W = 400
DEV = "cuda" if "--gpu" in sys.argv else "cpu"
BINS = np.array([2., 3., 4., 5.])


def folds(rows):
    rooms = np.array([r["room"] for r in rows]); ub = np.unique(rooms)
    fold = {u: i % 4 for i, u in enumerate(np.random.default_rng(3).permutation(ub))}
    return rooms, np.array([fold[r] for r in rooms])


def observe(arrays, idx, gen, kind, plant_label=None):
    clean, empty, traj = arrays
    c = clean[idx, -W:]
    if kind == "no_person":
        c = empty[idx][:, None].expand(-1, W, -1)
    if kind == "planted":
        f = torch.where(torch.tensor(plant_label[idx], device=c.device).bool(), 1.0, 2.2)[:, None]
        c = c * (1 + .02 * torch.sin(2 * np.pi * f * torch.arange(W, device=c.device) / 100.))[..., None]
    sig = .02 * empty[idx].mean(1)[:, None, None]
    return (c + sig * torch.randn(c.shape, generator=gen, device=c.device)).abs()


def shuffle_within(j, rooms, rng):
    perm = j.copy()
    for u in np.unique(rooms[j]):
        m = np.flatnonzero(rooms[j] == u); perm[m] = j[m][rng.permutation(len(m))]
    return perm


# ----------------------------------------------------------------------------------------------- verify
class Cls(nn.Module):
    def __init__(self, nctx):
        super().__init__()
        self.enc = P.Enc("raw")
        self.h = nn.Sequential(nn.Linear(self.enc.out + nctx, 48), nn.SiLU(), nn.Linear(48, 2))

    def forward(self, x, ctx, use_csi=True):
        # The masked controls never use the encoder or its gradients.
        e = self.enc(x) if use_csi else ctx.new_zeros((len(ctx), self.enc.out))
        return self.h(torch.cat([e, ctx], 1))


def cls_cv(rows, arrays, y, valid, ctx, kind, plant_label=None):
    rooms, F = folds(rows)
    pred = np.zeros((len(rows), 2)); use_csi = kind in ("full", "shuffled_csi", "no_person", "planted", "shuffled_tx")
    for k in range(4):
        tr = np.flatnonzero((F != k) & valid); te = np.flatnonzero(F == k)
        C = ctx.copy()
        if kind == "shuffled_tx":                                   # Tx context columns (last 3) permuted across missions
            C[:, -3:] = C[np.random.default_rng(6 + k).permutation(len(C)), -3:]
        wts = torch.tensor(len(tr) / (2 * np.bincount(y[tr], minlength=2).clip(1)), dtype=torch.float32)
        for s in P2.SEEDS:
            torch.manual_seed(s); rng = np.random.default_rng(s); gen = torch.Generator().manual_seed(s)
            net = Cls(C.shape[1]); opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=1e-2)
            for step in range(400):
                j = rng.choice(tr, 48)
                src = shuffle_within(j, rooms, rng) if kind == "shuffled_csi" else j
                x = observe(arrays, src, gen, kind, plant_label)
                loss = nn.functional.cross_entropy(net(x, torch.tensor(C[j], dtype=torch.float32), use_csi), torch.tensor(y[j]), weight=wts)
                opt.zero_grad(); loss.backward(); opt.step()
            net.eval()
            with torch.no_grad():
                src = shuffle_within(te, rooms, np.random.default_rng(66)) if kind == "shuffled_csi" else te
                x = observe(arrays, src, torch.Generator().manual_seed(1000 + k), kind, plant_label)
                pred[te] += net(x, torch.tensor(C[te], dtype=torch.float32), use_csi).log_softmax(1).numpy() / len(P2.SEEDS)
    return pred.argmax(1)


def boot_p(y, pa, pb, rooms, B=5000):
    """One-sided bootstrap p-value of balanced-accuracy gain <= 0 (building resampling)."""
    ub = np.unique(rooms); ix = {u: np.flatnonzero(rooms == u) for u in ub}; rng = np.random.default_rng(745); d = []
    for _ in range(B):
        s = np.concatenate([ix[u] for u in rng.choice(ub, len(ub))])
        d.append(DR.bal_acc(y[s], pa[s], 2) - DR.bal_acc(y[s], pb[s], 2))
    d = np.array(d)
    return float((d <= 0).mean()), [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]


def verify(target=None):
    torch.set_num_threads(3 if target else 6)
    rows = P2.build("walk12"); arrays = tuple(torch.tensor(a) for a in P.mission_arrays(rows))
    rooms, _ = folds(rows)
    T = [DR.targets(r) for r in rows]
    mapf = np.stack([DR.map_feats(r["room"], np.random.default_rng(zlib.crc32(f"map|{r['room']}|{r['mi']}|0".encode()))) for r in rows]).astype("f")
    txf = np.c_[np.stack([r["tx"] for r in rows]) / 3, np.linalg.norm(np.stack([r["tx"] for r in rows]), axis=1, keepdims=True) / 3].astype("f")
    dst = L.OUT / "htx_verify.json"
    res = json.loads(dst.read_text()) if dst.exists() else {}
    for tg in ("H_near_tx", "B_left_of_heading", "C_ahead", "G_near_robot"):
        if tg in res or (target and tg != target):
            continue
        y = np.array([t[0][tg][0] for t in T], int); valid = np.array([t[0][tg][1] for t in T])
        ctxs = dict(full=np.c_[mapf, txf], geometry=txf, scan=mapf, map_tx=np.c_[mapf, txf])
        runs = [("full", "full"), ("geometry", "geometry"), ("scan", "scan"), ("map_tx", "map_tx"), ("shuffled_csi", "full"), ("no_person", "full")]
        if tg == "H_near_tx":
            runs += [("shuffled_tx", "full"), ("planted", "full")]
        Pd = {}
        for kind, cx in runs:
            t0 = time.time()
            cache = L.OUT / f"resume_{tg}_{kind}.npz"
            if cache.exists():
                with np.load(cache) as q:
                    assert np.array_equal(q["rooms"], rooms) and np.array_equal(q["y"], y)
                    Pd[kind] = q["pred"]
            else:
                Pd[kind] = cls_cv(rows, arrays, y, valid, ctxs[cx], kind, plant_label=y if kind == "planted" else None)
                tmp = cache.with_suffix(".tmp.npz")
                np.savez(tmp, rooms=rooms, y=y, valid=valid, pred=Pd[kind])
                tmp.replace(cache)
            print(tg, kind, round(DR.bal_acc(y[valid], Pd[kind][valid], 2), 3), round(time.time() - t0), flush=True)
        o = {k: DR.bal_acc(y[valid], v[valid], 2) for k, v in Pd.items()}
        best = max(("geometry", "scan", "map_tx", "shuffled_csi", "no_person"), key=lambda k: o[k])
        p, ci = boot_p(y[valid], Pd["full"][valid], Pd[best][valid], rooms[valid])
        nonc = max(o[k] for k in ("geometry", "scan", "map_tx"))
        o.update(strongest=best, gain=o["full"] - o[best], gain_ci=ci, p_one_sided=p,
                 rule_wo_holm=dict(full_ge_65=o["full"] >= .65, gain_ge_5_ci=(o["full"] - o[best]) >= .05 and ci[0] > 0,
                                   planted_ge_80=(o.get("planted", 0) >= .80) if tg == "H_near_tx" else None,
                                   negatives_ok=max(o["no_person"], o["shuffled_csi"]) <= nonc + .02))
        res[tg] = o
        if target:
            return
        (L.OUT / "htx_verify.json").write_text(json.dumps(res, indent=1, default=float))
    ps = sorted((res[t]["p_one_sided"], t) for t in res)
    holm = {}
    for i, (p, t) in enumerate(ps):
        holm[t] = dict(p=p, threshold=.05 / (len(ps) - i))
    passed_flag = True
    for p, t in ps:                                                   # step-down: stop at the first non-rejection
        holm[t]["rejected"] = passed_flag and p <= holm[t]["threshold"]
        passed_flag = holm[t]["rejected"]
    res["holm"] = holm
    r = res["H_near_tx"]["rule_wo_holm"]
    res["H_near_tx"]["passed"] = bool(all(v for v in r.values() if v is not None) and holm["H_near_tx"]["rejected"])
    (L.OUT / "htx_verify.json").write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps({t: {k: res[t][k] for k in ("strongest", "gain", "gain_ci", "p_one_sided")} for t in ("H_near_tx", "B_left_of_heading", "C_ahead", "G_near_robot")}, indent=0, default=float))
    print("holm", holm, "H passed", res["H_near_tx"]["passed"], "rule", r)


# ----------------------------------------------------------------------------------------------- aux
class RankAux(nn.Module):
    def __init__(self, aux):
        super().__init__()
        self.enc = P.Enc("raw"); e = self.enc.out; self.aux = aux
        self.s = nn.Sequential(nn.Linear(e + 9, 48), nn.SiLU(), nn.Linear(48, 1)); self.none = nn.Sequential(nn.Linear(e, 16), nn.SiLU(), nn.Linear(16, 1))
        self.a = nn.Linear(e + 3, dict(none=1, near=2, bins=5, reg=1)[aux])

    def forward(self, x, tx, cand, prior, use_csi=True):
        e = self.enc(x) * float(use_csi); K = cand.shape[1]
        g = torch.cat([cand / 3, cand.norm(dim=-1, keepdim=True) / 3, (cand - tx[:, None]) / 3, (cand - tx[:, None]).norm(dim=-1, keepdim=True) / 3,
                       prior[..., None], (prior - prior.mean(1, keepdim=True))[..., None], torch.ones_like(prior[..., None])], -1)
        sc = torch.cat([self.s(torch.cat([e[:, None].expand(-1, K, -1), g], -1))[..., 0], self.none(e)], 1)
        aux = self.a(torch.cat([e, tx / 3, tx.norm(dim=-1, keepdim=True) / 3], 1))   # aux head sees the embedding + known Tx pose
        return sc, aux


def rank_cv(rows, arrays, cand, prior, tgt, dtx, aux, kind):
    rooms, F = folds(rows)
    tx = torch.tensor(np.stack([r["tx"] for r in rows]), dtype=torch.float32, device=DEV)
    out = np.zeros((len(rows), cand.shape[1] + 1)); use_csi = kind != "map_only"
    lab_near = (dtx < 3.5).astype(int); lab_bin = np.digitize(dtx, BINS)
    for k in range(4):
        tr, te = np.flatnonzero(F != k), np.flatnonzero(F == k)
        for s in P2.SEEDS:
            torch.manual_seed(s); rng = np.random.default_rng(s); gen = torch.Generator(device=DEV).manual_seed(s)
            net = RankAux(aux).to(DEV); opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=1e-2)
            for step in range(400):
                j = rng.choice(tr, 48)
                src = shuffle_within(j, rooms, rng) if kind == "shuffled_csi" else j
                x = observe(arrays, src, gen, "no_person" if kind == "no_person" else "natural")
                sc, a = net(x, tx[j], torch.tensor(cand[j], device=DEV), torch.tensor(prior[j], device=DEV), use_csi)
                loss = nn.functional.cross_entropy(sc, torch.tensor(tgt[j], device=DEV))
                if aux == "near":
                    loss = loss + .5 * nn.functional.cross_entropy(a, torch.tensor(lab_near[src], device=DEV))
                elif aux == "bins":
                    loss = loss + .5 * nn.functional.cross_entropy(a, torch.tensor(lab_bin[src], device=DEV))
                elif aux == "reg":
                    loss = loss + .5 * ((a[:, 0] - torch.tensor((dtx[src] - 3.5) / 2, dtype=torch.float32, device=DEV)) ** 2).mean()
                opt.zero_grad(); loss.backward(); opt.step()
            net.eval()
            with torch.no_grad():
                src = shuffle_within(te, rooms, np.random.default_rng(66)) if kind == "shuffled_csi" else te
                x = observe(arrays, src, torch.Generator(device=DEV).manual_seed(1000 + k), "no_person" if kind == "no_person" else "natural")
                out[te] += net(x, tx[te], torch.tensor(cand[te], device=DEV), torch.tensor(prior[te], device=DEV), use_csi)[0].log_softmax(1).cpu().numpy() / len(P2.SEEDS)
    return out


def aux():
    torch.set_num_threads(6)
    rows = P2.build("walk12"); arrays = tuple(torch.tensor(a, device=DEV) for a in P.mission_arrays(rows))
    rooms, _ = folds(rows); yv = np.stack([r["traj"][-1] for r in rows]); dtx = np.linalg.norm(yv - np.stack([r["tx"] for r in rows]), axis=1)
    C = RK.candidates(rows)
    import gpu_budget as gb
    gb.LEDGER, gb.HEART = L.OUT / "gpu.jsonl", L.OUT / ".heartbeat.json"
    gb.CAP_S, gb.PHASE_CAP_S = 1800. + 2700., None                   # user-authorised extension (17 Dec): +45 min hard cap
    bud = gb.Budget("T8p3 aux Tx-distance study (GPU, user-authorised extension)", 2400) if DEV == "cuda" else None
    if bud:
        bud.__enter__(); bud.watchdog()
    dst = L.OUT / "htx_aux.json"
    res = json.loads(dst.read_text()) if dst.exists() else {}
    hits = {}
    for cs in ("t4_3", "dense"):
        cand = np.stack([C[r["room"]][cs][0] for r in rows]).astype("f"); prior = np.stack([C[r["room"]][cs][1] for r in rows]).astype("f")
        e = np.linalg.norm(cand - yv[:, None], axis=-1); tgt = np.where(e.min(1) < 2, e.argmin(1), cand.shape[1])
        pf = (e[np.arange(len(rows)), prior.argmax(1)] < 2).astype(float)
        res.setdefault(cs, dict(prior_order=RK.side_balanced(pf, yv), coverage=RK.side_balanced((e.min(1) < 2).astype(float), yv)))
        hits[(cs, "prior_order")] = pf
        runs = [(a, "full") for a in ("none", "near", "bins", "reg")] + [(a, "shuffled_csi") for a in ("none", "near", "bins", "reg")] + [("none", "map_only"), ("bins", "no_person")]
        for a, kind in runs:
            t0 = time.time()
            sc = rank_cv(rows, arrays, cand, prior, tgt, dtx, a, kind)
            np.savez_compressed(L.OUT / f"resume_{cs}_{a}_{kind}.npz", scores=sc, rooms=rooms, y=yv, cand=cand, prior=prior)
            first = (e[np.arange(len(rows)), sc[:, :-1].argmax(1)] < 2).astype(float); hits[(cs, f"{a}_{kind}")] = first
            o = dict(first=RK.side_balanced(first, yv), median_first_err=float(np.median(e[np.arange(len(rows)), sc[:, :-1].argmax(1)])))
            if cs == "dense":
                p = np.exp(sc[:, :-1]); p /= p.sum(1, keepdims=True)
                o["mass_within_2m"] = float((p * (e < 2)).sum(1).mean())
            res[cs][f"{a}_{kind}"] = o
            print(cs, a, kind, {k: round(v, 3) for k, v in o.items()}, round(time.time() - t0), flush=True)
            dst.write_text(json.dumps(res, indent=1, default=float))
        for a in ("none", "near", "bins", "reg"):
            ctrl = {k: hits[(cs, k)] for k in ("prior_order", "none_map_only", f"{a}_shuffled_csi")}
            if a != "none":
                ctrl["none_full"] = hits[(cs, "none_full")]
            best = max(ctrl, key=lambda k: RK.side_balanced(ctrl[k], yv))
            res[cs][f"{a}_vs_strongest"] = dict(strongest=best, diff=RK.side_balanced(hits[(cs, f"{a}_full")], yv) - RK.side_balanced(ctrl[best], yv),
                                               ci=RK.boot(hits[(cs, f"{a}_full")], ctrl[best], yv, rooms))
            if a != "none":
                res[cs][f"{a}_minus_none"] = dict(diff=RK.side_balanced(hits[(cs, f"{a}_full")], yv) - RK.side_balanced(hits[(cs, "none_full")], yv),
                                                 ci=RK.boot(hits[(cs, f"{a}_full")], hits[(cs, "none_full")], yv, rooms))
    v = res["t4_3"]["bins_vs_strongest"]
    res["primary_passed"] = bool(v["diff"] >= .05 and v["ci"][0] > 0)
    res["aux_helps"] = bool(res["t4_3"]["bins_minus_none"]["ci"][0] > 0)
    dst.write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps({cs: {k: v for k, v in res[cs].items() if k.endswith(("_vs_strongest", "_minus_none"))} for cs in ("t4_3", "dense")}, indent=0, default=float))
    print("primary", res["primary_passed"], "aux helps", res["aux_helps"])
    if bud:
        bud.__exit__(None, None, None)


if __name__ == "__main__":
    if sys.argv[1] == "resume":
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(max_workers=3) as pool:
            list(pool.map(verify, ["B_left_of_heading", "C_ahead", "G_near_robot"]))
        verify()
    else:
        dict(verify=verify, aux=aux)[sys.argv[1]]()
