"""E1 Stage 1 training (v6, 14 Dec 2026) - design: slam_out/v6/e1/E1_design_frozen.md (+ amendments A1, A2).

Fully learned, randomly initialised; no detour / formula supervision; inputs strictly causal (CSI of each stop, robot
stop positions and Tx in the robot's own route frame, elapsed time, the online LiDAR map at the end of each stop).
Targets only in the losses: person cell (heatmap cross-entropy), along-route side, presence.

Variants (identical network = identical capacity; only inputs change):
  main | map_only (CSI zeroed) | geometry_only (CSI + map zeroed) | csi_only (map + stops/Tx/time zeroed) |
  shuffled_csi (CSI from another cluster of the same partition, occupancy-matched) |
  shuffled_pose (stops/Tx/time from another cluster of the same partition)
Folds: folds.json (test fold k, validation fold (k+1) % 5, training = the rest). Checkpoint by validation loss.

    python simulation/robot_testing/e1_train.py --variants all --seeds 0 1   -> slam_out/v6/e1/stage1_results/
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "simulation/robot_testing")]
RES = ROOT / "slam_out/v6/e1/stage1_results"
VARIANTS = ("main", "map_only", "geometry_only", "csi_only", "shuffled_csi", "shuffled_pose")
SHUFFLED = ("shuffled_csi", "shuffled_pose")        # both use occupancy-matched donors (amendment A2 item 3)
from e1_data import GRID, CELL, MAP_FILE  # noqa: E402  (single source of the heatmap geometry)
EPOCHS, BATCH, LR = 25, 32, 2e-3


# --------------------------------------------------------------------------- data
def load_all():
    from e1_data import FEAT
    from e1_render import stage1_missions, key
    folds = json.loads((ROOT / "slam_out/v6/e1/folds.json").read_text())
    cl_of = {room: c["cluster"] for c in folds["clusters"] for room in c["rooms"]}
    maps = dict(np.load(FEAT / MAP_FILE))
    D = dict(amp=[], stops=[], t_end=[], tx=[], target=[], presence=[], side=[], maps=[], meta=[])
    missing = 0
    for src, i, s in stage1_missions():
        f = FEAT / f"{key(src, i, s)}.npz"
        if not f.is_file():
            missing += 1
            continue
        d = np.load(f)
        meta = json.loads(str(d["meta"]))
        meta.update(cluster=cl_of[s["room"]], fold=folds["room_fold"][s["room"]])
        for k in ("amp", "stops", "t_end", "tx", "target", "presence", "side"):
            D[k].append(d[k])
        D["maps"].append(maps[s["room"]])
        D["meta"].append(meta)
    out = {k: (np.stack(v) if k != "meta" else v) for k, v in D.items()}
    out["missing"] = missing
    return out


def smoke_data(n_per_fold=24):
    """Synthetic arrays with the real Stage-1 metadata / folds (code-path test; no real CSI)."""
    from e1_render import stage1_missions, key
    folds = json.loads((ROOT / "slam_out/v6/e1/folds.json").read_text())
    cl_of = {room: c["cluster"] for c in folds["clusters"] for room in c["rooms"]}
    rng = np.random.default_rng(0)
    mis = stage1_missions()
    pick = []
    for f in range(5):
        cand = [m for m in mis if folds["room_fold"][m[2]["room"]] == f]
        groups = sorted({(m[2]["room"], m[2]["tx_key"]) for m in cand})
        for gi in rng.permutation(len(groups))[:4]:                 # whole (room, Tx) groups -> complete pairs present
            pick += [m for m in cand if (m[2]["room"], m[2]["tx_key"]) == groups[gi]]
    meta = [dict(key=key(*m), source=m[0], room=m[2]["room"], tx_key=m[2]["tx_key"], kind=m[2]["kind"], motion=m[2]["motion"], label=m[2]["label"],
                 cluster=cl_of[m[2]["room"]], fold=folds["room_fold"][m[2]["room"]], approach=False) for m in pick]
    n = len(pick)
    occ = np.array([m["kind"] != "empty" for m in meta])
    tgt = np.where(occ[:, None], rng.uniform(-4, 4, (n, 2)), np.nan).astype(np.float32)
    return dict(amp=rng.uniform(5, 20, (n, 24, 3, 250, 52)).astype(np.float16), stops=np.zeros((n, 3, 2), np.float32),
                t_end=np.tile(np.array([10, 25, 40], np.float32), (n, 1)), tx=rng.normal(0, 3, (n, 2)).astype(np.float32),
                target=tgt, presence=occ.astype(np.float32), side=np.where(occ, (tgt[:, 0] > 0), np.nan).astype(np.float32),
                maps=rng.integers(0, 2, (n, 3, 3, GRID, GRID)).astype(np.uint8), meta=meta, missing=0)


def donors(meta, idx, partition_of, occupancy_matched, rng):
    """For each sample in idx: a donor from ANOTHER cluster of the SAME partition (optionally same occupancy)."""
    out = np.empty(len(idx), int)
    cl = np.array([meta[i]["cluster"] for i in idx])
    occ = np.array([meta[i]["kind"] != "empty" for i in idx])
    part = np.array([partition_of[meta[i]["fold"]] for i in idx])
    for j, i in enumerate(idx):
        ok = (cl != cl[j]) & (part == part[j])
        if occupancy_matched:
            ok &= occ == occ[j]
        cand = np.flatnonzero(ok)
        assert len(cand), "no donor in another cluster of the same partition"
        out[j] = idx[rng.choice(cand)]
    return out


# --------------------------------------------------------------------------- model
def build_model():
    import torch
    import torch.nn as nn

    class CSIEnc(nn.Module):                               # [B, 52, 250] -> 64
        def __init__(self):
            super().__init__()
            self.sub = nn.Conv1d(52, 48, 1)                # learned subcarrier mixing
            self.t = nn.ModuleList([nn.Conv1d(48, 48, 5, padding=2 * d, dilation=d) for d in (1, 2, 4)])
            self.n = nn.ModuleList([nn.GroupNorm(4, 48) for _ in range(3)])
            self.att = nn.Conv1d(48, 1, 1)
            self.out = nn.Linear(96, 64)

        def forward(self, x):
            h = torch.nn.functional.gelu(self.sub(x))
            for c, n in zip(self.t, self.n):
                h = h + torch.nn.functional.gelu(n(c(h)))
            w = torch.softmax(self.att(h), -1)
            return self.out(torch.cat([(h * w).sum(-1), h.std(-1)], -1))

    class MapEnc(nn.Module):                               # [B, 3, 64, 64] -> features [B, 16, 64, 64], emb 32
        def __init__(self):
            super().__init__()
            self.c = nn.Sequential(nn.Conv2d(3, 16, 3, padding=1), nn.GELU(), nn.Conv2d(16, 16, 3, padding=1), nn.GELU())
            self.e = nn.Linear(32, 32)

        def forward(self, m):
            f = self.c(m)
            return f, self.e(torch.cat([f.mean((2, 3)), f.amax((2, 3))], -1))

    class E1Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.csi, self.map = CSIEnc(), MapEnc()
            self.gru = nn.GRU(64 + 2 + 2 + 1 + 32, 96, batch_first=True)
            self.hproj = nn.Linear(96, 16)
            self.heat = nn.Sequential(nn.Conv2d(16 + 16 + 2, 32, 3, padding=1), nn.GELU(), nn.Conv2d(32, 32, 3, padding=1), nn.GELU(),
                                      nn.Conv2d(32, 1, 1))
            self.side = nn.Sequential(nn.Linear(96, 32), nn.GELU(), nn.Linear(32, 1))
            self.pres = nn.Sequential(nn.Linear(96, 32), nn.GELU(), nn.Linear(32, 1))
            g = (torch.arange(GRID) + 0.5) / GRID * 2 - 1
            yy, xx = torch.meshgrid(g, g, indexing="ij")
            self.register_buffer("coords", torch.stack([xx, yy])[None])

        def forward(self, amp, stops, tx, t_end, maps):
            B = amp.shape[0]
            med = amp.flatten(-2).median(-1).values[..., None, None]           # ONE median per window (time x subcarriers):
            x = torch.log(amp.clamp_min(1e-3) / med.clamp_min(1e-3))          # keeps the static frequency profile (no time-mean removal)
            e = self.csi(x.reshape(B * 3, 250, 52).transpose(1, 2)).reshape(B, 3, 64)
            mf, me = self.map(maps.reshape(B * 3, 3, GRID, GRID))
            me = me.reshape(B, 3, 32)
            seq = torch.cat([e, stops / 5.0, tx[:, None].expand(B, 3, 2) / 5.0, t_end[..., None] / 60.0, me], -1)
            h = self.gru(seq)[0][:, -1]
            f_last = mf.reshape(B, 3, 16, GRID, GRID)[:, -1]
            z = torch.cat([f_last, self.hproj(h)[..., None, None].expand(B, 16, GRID, GRID), self.coords.expand(B, 2, GRID, GRID)], 1)
            return self.heat(z).reshape(B, GRID * GRID), self.side(h)[:, 0], self.pres(h)[:, 0]
    return E1Net()


def target_cell(target):
    from e1_data import to_cell
    return to_cell(target)


# --------------------------------------------------------------------------- train / predict
def batch_inputs(D, idx, draws, variant, donor):
    import torch
    amp = np.stack([D["amp"][donor[j] if variant == "shuffled_csi" else i, draws[j]] for j, i in enumerate(idx)]).astype(np.float32)
    ctx = donor if variant == "shuffled_pose" else idx
    stops, tx, t_end = D["stops"][ctx].copy(), D["tx"][ctx].copy(), D["t_end"][ctx].copy()
    maps = D["maps"][idx].astype(np.float32)
    if variant in ("map_only", "geometry_only"):
        amp[:] = 1.0                                      # constant CSI -> zero after the robust scaling
    if variant in ("geometry_only", "csi_only"):
        maps[:] = 0.0
    if variant == "csi_only":
        stops[:], tx[:], t_end[:] = 0.0, 0.0, 0.0
    T = lambda a: torch.as_tensor(a, device=DEV)
    return T(amp), T(stops), T(tx), T(t_end), T(maps)


def swap_inputs(D, csi_idx, ctx_idx, draws, variant):
    """Counterfactual pair swap: CSI of csi_idx with the context (stops, Tx, time, maps) of ctx_idx."""
    import torch
    amp = np.stack([D["amp"][i, d] for i, d in zip(csi_idx, draws)]).astype(np.float32)
    stops, tx, t_end = D["stops"][ctx_idx].copy(), D["tx"][ctx_idx].copy(), D["t_end"][ctx_idx].copy()
    maps = D["maps"][ctx_idx].astype(np.float32)
    if variant in ("map_only", "geometry_only"):
        amp[:] = 1.0
    T = lambda a: torch.as_tensor(a, device=DEV)
    return T(amp), T(stops), T(tx), T(t_end), T(maps)


def complete_pairs(D, idx):
    """Complete matched pairs (same room, Tx, motion; labels 0 and 1) inside idx -> list of (ahead, behind) indices."""
    by = {}
    for i in idx:
        m = D["meta"][i]
        if m["kind"] == "matched":
            by.setdefault((m["room"], m["tx_key"], m["motion"]), {})[m["label"]] = i
    return [(d[1], d[0]) for d in by.values() if 0 in d and 1 in d]


def predict(model, D, idx, variant, donor):
    import torch
    heat = np.zeros((len(idx), GRID * GRID), np.float32)
    side = np.zeros(len(idx), np.float32)
    pres = np.zeros(len(idx), np.float32)
    with torch.no_grad():
        for d in range(16, 24):                            # 8 held-out draws, averaged
            for b in range(0, len(idx), 64):
                sl = slice(b, b + 64)
                h, s, p = model(*batch_inputs(D, idx[sl], np.full(len(idx[sl]), d), variant, donor[sl]))
                heat[sl] += torch.softmax(h, -1).cpu().numpy() / 8
                side[sl] += torch.sigmoid(s).cpu().numpy() / 8
                pres[sl] += torch.sigmoid(p).cpu().numpy() / 8
    return heat, side, pres


def run(D, variant, fold, seed, log):
    import torch
    import torch.nn.functional as F
    torch.manual_seed(seed)
    rng = np.random.default_rng([seed, fold, VARIANTS.index(variant)])
    folds = np.array([m["fold"] for m in D["meta"]])
    part = {f: ("test" if f == fold else "val" if f == (fold + 1) % 5 else "train") for f in range(5)}
    tr, va, te = (np.flatnonzero([part[f] == p for f in folds]) for p in ("train", "val", "test"))
    cell = target_cell(D["target"])
    model = build_model().to(DEV)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=LR, total_steps=EPOCHS * int(np.ceil(len(tr) / BATCH)))
    don_va = donors(D["meta"], va, part, variant in SHUFFLED, np.random.default_rng([seed, fold, 99]))
    don_va_map = dict(zip(va, don_va))

    def loss_of(out, idx):
        heat, side, pres = out
        c = torch.as_tensor(cell[idx], device=DEV)
        p = torch.as_tensor(D["presence"][idx], device=DEV)
        s = torch.as_tensor(np.nan_to_num(D["side"][idx]), device=DEV)
        occ = c >= 0
        l = F.binary_cross_entropy_with_logits(pres, p)
        if occ.any():
            l = l + F.cross_entropy(heat[occ], c[occ]) + F.binary_cross_entropy_with_logits(side[occ], s[occ])
        return l
    best, best_state = 1e9, None
    for ep in range(EPOCHS):
        model.train()
        don_tr = donors(D["meta"], tr, part, variant in SHUFFLED, rng)   # fresh donors each epoch
        order = rng.permutation(len(tr))
        for b in range(0, len(tr), BATCH):
            j = order[b:b + BATCH]
            idx = tr[j]
            out = model(*batch_inputs(D, idx, rng.integers(0, 16, len(idx)), variant, don_tr[j]))
            loss = loss_of(out, idx)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
        model.eval()
        with torch.no_grad():
            vl = []
            for d in (16, 17):                             # two fixed held-out draws for validation
                for b in range(0, len(va), 64):
                    idx = va[b:b + 64]
                    vl.append(float(loss_of(model(*batch_inputs(D, idx, np.full(len(idx), d), variant,
                                                                np.array([don_va_map[i] for i in idx]))), idx)) * len(idx))
            vl = sum(vl) / (2 * len(va))
        if vl < best:
            best, best_state = vl, {k: v.detach().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    model.eval()
    don_te = donors(D["meta"], te, part, variant in SHUFFLED, np.random.default_rng([seed, fold, 7]))
    heat_p, side_p, pres_p = predict(model, D, te, variant, don_te)
    _vh, val_side, val_pres = predict(model, D, va, variant, don_va)          # validation predictions (frozen thresholds)
    swap = dict(csi=[], ctx=[], side=[])
    if variant in ("main", "map_only"):                                       # counterfactual pair swap (test pairs)
        import torch as _t
        for a_i, b_i in complete_pairs(D, te):
            for c_i, x_i in ((a_i, b_i), (b_i, a_i)):
                acc = 0.0
                with _t.no_grad():
                    for d in range(16, 24):
                        acc += float(_t.sigmoid(model(*swap_inputs(D, [c_i], [x_i], [d], variant))[1])[0]) / 8
                swap["csi"].append(D["meta"][c_i]["key"])
                swap["ctx"].append(D["meta"][x_i]["key"])
                swap["side"].append(acc)
    RES.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(RES / f"pred_{variant}_fold{fold}_seed{seed}.npz", test_index=te, heat=heat_p.astype(np.float16),
                        side=side_p, pres=pres_p, best_val_loss=best,
                        keys=np.array([D["meta"][i]["key"] for i in te]),
                        donor_keys=np.array([D["meta"][i]["key"] for i in don_te]),
                        donor_clusters=np.array([D["meta"][i]["cluster"] for i in don_te]),
                        donor_folds=np.array([D["meta"][i]["fold"] for i in don_te]),
                        val_keys=np.array([D["meta"][i]["key"] for i in va]), val_side=val_side, val_pres=val_pres,
                        swap_csi_keys=np.array(swap["csi"]), swap_ctx_keys=np.array(swap["ctx"]), swap_side=np.array(swap["side"], np.float32))
    log.write(json.dumps(dict(variant=variant, fold=fold, seed=seed, best_val_loss=best, n_train=len(tr), n_val=len(va), n_test=len(te))) + "\n")
    log.flush()


def main():
    global DEV
    import torch
    ap = argparse.ArgumentParser()
    ap.add_argument("--variants", nargs="+", default=["all"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1])
    ap.add_argument("--folds", nargs="+", type=int, default=list(range(5)))
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--budget-h", type=float, default=1.8)
    ap.add_argument("--smoke", action="store_true", help="synthetic data, 1 epoch, CPU - code-path test only")
    args = ap.parse_args()
    DEV = "cpu" if args.cpu or not torch.cuda.is_available() else "cuda"
    # priority under the budget: the decisive comparison first (A2 item 8)
    PRIORITY = ("main", "map_only", "shuffled_csi", "shuffled_pose", "geometry_only", "csi_only")
    variants = PRIORITY if args.variants == ["all"] else args.variants
    D = smoke_data() if args.smoke else load_all()
    print("missions", len(D["meta"]), "missing", D["missing"], "params", sum(p.numel() for p in build_model().parameters()), flush=True)
    if D["missing"]:
        raise SystemExit("features missing - run e1_data.py after the render finishes")
    if args.smoke:
        global RES, EPOCHS
        RES, EPOCHS = RES.parent / "smoke_results_v2", 1
    RES.mkdir(parents=True, exist_ok=True)
    log = open(RES / "train_log.jsonl", "a")
    t0 = perf_counter()
    for seed in args.seeds:
        for variant in variants:
            for fold in args.folds:
                if (RES / f"pred_{variant}_fold{fold}_seed{seed}.npz").is_file():
                    continue
                if perf_counter() - t0 > args.budget_h * 3600:
                    print("TRAIN BUDGET STOP", variant, fold, seed, flush=True)
                    return
                t = perf_counter()
                run(D, variant, fold, seed, log)
                print(f"{variant} fold {fold} seed {seed} {perf_counter() - t:.0f} s (total {(perf_counter() - t0) / 3600:.2f} h)", flush=True)


DEV = "cpu"

if __name__ == "__main__":
    main()
