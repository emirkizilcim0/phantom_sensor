"""E2 pilots Phase 2 training (GPU): architecture B (AM1 + early FiLM geometry + GRU + causal map) with a learned 2D
heatmap (or coordinate) head on the 96-mission unseen-position dataset. Design: PILOT_DESIGN_FROZEN.md.

    python simulation/robot_testing/e2p_lab.py run <exp> [<exp> ...]       (see EXPS)
"""
import json, sys, time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "simulation/robot_testing")]
import e2p_body as BL  # noqa: E402  ledger
import e15_lab as L  # noqa: E402  impairment port
from e20_lab import dyn  # noqa: E402  AM1 dynamic stream

OUT = BL.OUT
GRID, STEPS, BATCH, LR = 64, 1000, 32, 2e-3
E1_DIR = Path("D:/kiroshi_cache/v6_e1/stage1_E_v6-centreline-2_r1000000_s1_seg10")
POS_DIR = Path("D:/kiroshi_cache/v6_e2p/pos_E_v6-centreline-2_r1000000_s1_seg10")


# ---------------------------------------------------------------------------------------------------------- data
def load_data():
    from e1_data import FEAT, MAP_FILE, to_cell, cell_centres
    M = json.loads((OUT / "POSITION_MANIFEST.json").read_text())
    maps = dict(np.load(FEAT / MAP_FILE))
    rows = []
    for ro in M["rooms"]:
        t_end = [w["packets"][1] / 100.0 for w in ro["windows"]]
        for p in ro["positions"]:
            f = E1_DIR / f"{p['stage1_key']}.npz" if p["origin"] == "E1_stage1" else POS_DIR / f"{p['pid']}.npz"
            rows.append(dict(pid=p["pid"], room=ro["room"], cluster=ro["cluster"], source=ro["source"], motion=p["motion"],
                             origin=p["origin"], file=str(f), target=p["route"], stops=ro["stops_route"], tx=ro["tx_route"], t_end=t_end,
                             wall=ro["wall_material"]))
    D = dict(meta=rows, cfr=np.stack([np.load(r["file"])["cfr"] for r in rows]).astype(np.complex64),
             target=np.array([r["target"] for r in rows], np.float32), stops=np.array([r["stops"] for r in rows], np.float32),
             tx=np.array([r["tx"] for r in rows], np.float32), t_end=np.array([r["t_end"] for r in rows], np.float32),
             maps=np.stack([maps[r["room"]] for r in rows]))
    D["cell"] = to_cell(D["target"])
    D["XY"] = cell_centres().astype(np.float32)
    assert (D["cell"] >= 0).all(), "a target falls outside the 9.6 m grid"
    return D


# ---------------------------------------------------------------------------------------------------------- model
def build(head="heat", H=88, film_dim=32):
    import torch
    import torch.nn as nn
    F = nn.functional

    class MapEnc(nn.Module):
        def __init__(self):
            super().__init__()
            self.c = nn.Sequential(nn.Conv2d(3, 16, 3, padding=1), nn.GELU(), nn.Conv2d(16, 16, 3, padding=1), nn.GELU())
            self.e = nn.Linear(32, 32)

        def forward(self, m):
            f = self.c(m)
            return f, self.e(torch.cat([f.mean((2, 3)), f.amax((2, 3))], -1))

    class B2D(nn.Module):
        """E2-0 architecture B trunk (FiLM inside every encoder block) + 2D head."""
        def __init__(self):
            super().__init__()
            self.sub = nn.Conv1d(52, 48, 1)
            self.t = nn.ModuleList([nn.Conv1d(48, 48, 5, padding=2 * k, dilation=k) for k in (1, 2, 4)])
            self.n = nn.ModuleList([nn.GroupNorm(4, 48) for _ in range(3)])
            self.att = nn.Conv1d(48, 1, 1)
            self.out = nn.Linear(96, 64)
            self.map = MapEnc()
            self.geo = nn.Sequential(nn.Linear(5, film_dim), nn.GELU(), nn.Linear(film_dim, film_dim), nn.GELU())
            self.film = nn.ModuleList([nn.Linear(film_dim, 96) for _ in range(3)])
            for f in self.film:
                nn.init.zeros_(f.weight), nn.init.zeros_(f.bias)
            self.gru = nn.GRU(64 + 5 + 32, H, batch_first=True)
            self.head_kind = head
            if head == "heat":
                self.hproj = nn.Linear(H, 16)
                self.heat = nn.Sequential(nn.Conv2d(34, 32, 3, padding=1), nn.GELU(), nn.Conv2d(32, 32, 3, padding=1), nn.GELU(),
                                          nn.Conv2d(32, 1, 1))
                g = (torch.arange(GRID) + 0.5) / GRID * 2 - 1
                yy, xx = torch.meshgrid(g, g, indexing="ij")
                self.register_buffer("coords", torch.stack([xx, yy])[None])
            else:
                self.coord = nn.Sequential(nn.Linear(H + 32, 64), nn.GELU(), nn.Linear(64, 2))

        def forward(self, x, geo, maps):
            B = x.shape[0]
            h = F.gelu(self.sub(x.reshape(B * 3, -1, 52).transpose(1, 2)))
            g = self.geo(geo.reshape(B * 3, 5))
            for i, (c, n) in enumerate(zip(self.t, self.n)):
                z = n(c(h))
                gb = self.film[i](g)
                h = h + F.gelu(z * (1 + gb[:, :48, None]) + gb[:, 48:, None])
            w = torch.softmax(self.att(h), -1)
            e = self.out(torch.cat([(h * w).sum(-1), h.std(-1)], -1)).reshape(B, 3, 64)
            mf, me = self.map(maps.reshape(B * 3, 3, GRID, GRID))
            me = me.reshape(B, 3, 32)
            s = self.gru(torch.cat([e, geo, me], -1))[0][:, -1]
            if self.head_kind == "heat":
                f_last = mf.reshape(B, 3, 16, GRID, GRID)[:, -1]
                z = torch.cat([f_last, self.hproj(s)[..., None, None].expand(B, 16, GRID, GRID), self.coords.expand(B, 2, GRID, GRID)], 1)
                return self.heat(z).reshape(B, GRID * GRID)
            return self.coord(torch.cat([s, me[:, -1]], -1)) * 5.0          # route-frame metres
    return B2D()


# ---------------------------------------------------------------------------------------------------------- inputs
class Ctx:
    def __init__(self, D):
        import torch
        self.D, self.dev = D, "cuda"
        T = lambda a, dt=torch.float32: torch.as_tensor(np.asarray(a), dtype=dt, device=self.dev)
        self.cfr = torch.as_tensor(D["cfr"], device=self.dev)
        self.geo = torch.cat([T(D["stops"]) / 5.0, T(D["tx"])[:, None].expand(-1, 3, 2) / 5.0, T(D["t_end"])[..., None] / 60.0], -1)
        self.maps = T(D["maps"], torch.uint8)
        self.cell = torch.as_tensor(D["cell"], device=self.dev)
        self.target = T(D["target"])
        self.XY = T(D["XY"])

    def batch(self, idx, cfg, gen, csi_from=None):
        import torch
        src = idx if csi_from is None else csi_from
        h = self.cfr[torch.as_tensor(src, device=self.dev)]
        B = h.shape[0]
        a = h.abs() if cfg["src"] == "clean" else L.impair_t(h.reshape(B * 3, 1000, 52), gen).reshape(B, 3, 1000, 52)
        a = a.reshape(B, 3, 250, 4, 52).mean(3)
        i = torch.as_tensor(idx, device=self.dev)
        geo, maps = self.geo[i], self.maps[i].float()
        v = cfg.get("variant", "main")
        if v == "map_only":
            a = torch.ones_like(a)
        if v == "csi_only":
            geo, maps = 0 * geo, 0 * maps
        return dyn(a), geo, maps


def donors(D, idx, pool, kind, rng):
    """kind 'other_room': donor from another room within `pool`; 'within_room': another position of the same room in `pool`."""
    rooms = np.array([m["room"] for m in D["meta"]])
    out = np.empty(len(idx), int)
    for j, i in enumerate(idx):
        cand = pool[(rooms[pool] != rooms[i])] if kind == "other_room" else pool[(rooms[pool] == rooms[i]) & (pool != i)]
        out[j] = rng.choice(cand)
    return out


# ---------------------------------------------------------------------------------------------------------- training
def split_indices(D, fold, building=False):
    S = json.loads((OUT / "POSITION_SPLITS.json").read_text())
    pid = np.array([m["pid"] for m in D["meta"]]); room = np.array([m["room"] for m in D["meta"]])
    if not building:
        fs = S["folds"][fold]
        tr, va, te = (np.flatnonzero(np.isin(pid, fs[k])) for k in ("train", "val", "test"))
    else:
        bf = S["building_folds"][fold]
        te, va = np.flatnonzero(np.isin(room, bf["test_rooms"])), np.flatnonzero(np.isin(room, bf["val_rooms"]))
        tr = np.setdiff1d(np.arange(len(pid)), np.r_[te, va])
    assert not (set(pid[tr]) & set(pid[te])) and not (set(pid[va]) & set(pid[te])) and not (set(pid[tr]) & set(pid[va]))
    return tr, va, te


def loss_fn(out, C, idx, head):
    import torch
    import torch.nn.functional as F
    i = torch.as_tensor(idx, device=C.dev)
    return F.cross_entropy(out, C.cell[i]) if head == "heat" else F.l1_loss(out, C.target[i])


def predict(C, net, cfg, idx, seed_base, csi_from=None):
    import torch
    net.eval()
    with torch.no_grad():
        gen = torch.Generator(device=C.dev).manual_seed(seed_base)
        out = net(*C.batch(idx, cfg, gen, csi_from))
        if cfg["head"] == "heat":
            p = torch.softmax(out, -1)
            return dict(heat=p.cpu().numpy().astype(np.float16), xy_arg=C.XY[p.argmax(-1)].cpu().numpy(), xy_exp=(p @ C.XY).cpu().numpy())
        xy = out.cpu().numpy()
        return dict(heat=None, xy_arg=xy, xy_exp=xy)


def train_fold(C, cfg, fold, seed, log):
    import torch
    D = C.D
    building = cfg.get("building", False)
    tr, va, te = split_indices(D, fold, building)
    torch.manual_seed(seed)
    rng = np.random.default_rng([seed, fold, 16])
    net = build(cfg["head"]).to(C.dev)
    opt = torch.optim.AdamW(net.parameters(), lr=LR, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=LR, total_steps=STEPS)
    gen = torch.Generator(device=C.dev).manual_seed(int(1e6 * seed + 1000 * fold + 3))
    shuf = cfg.get("variant") in ("shuffled_other_room", "shuffled_within_room")
    kind = "other_room" if cfg.get("variant") == "shuffled_other_room" else "within_room"
    don_va = donors(D, va, va if kind == "other_room" else tr, kind, np.random.default_rng([seed, fold, 99])) if shuf else None
    # validation donors: other-room donors come from the validation partition; within-room donors (only 1 val position per
    # room) come from that room's TRAINING positions (never from test)
    best, best_state, curve, t0 = 1e9, None, [], time.time()
    for step in range(STEPS):
        net.train()
        idx = tr[rng.choice(len(tr), BATCH, replace=len(tr) < BATCH)]
        don = donors(D, idx, tr, kind, rng) if shuf else None
        out = net(*C.batch(idx, cfg, gen, don))
        loss = loss_fn(out, C, idx, cfg["head"])
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        if (step + 1) % 50 == 0:
            net.eval()
            with torch.no_grad():
                vl = 0.0
                for d in range(4):                                         # 4 fixed validation draws
                    g2 = torch.Generator(device=C.dev).manual_seed(8_000_000 + 1000 * fold + d)
                    vl += float(loss_fn(net(*C.batch(va, cfg, g2, don_va)), C, va, cfg["head"])) / 4
            curve.append(dict(step=step + 1, train_loss=float(loss), val_loss=vl))
            if vl < best:
                best, best_state = vl, {k: t.detach().clone() for k, t in net.state_dict().items()}
    net.load_state_dict(best_state)
    ck = OUT / "checkpoints"; ck.mkdir(parents=True, exist_ok=True)
    torch.save(dict(state=best_state, cfg=cfg, fold=fold, seed=seed, val_loss=best), ck / f"{cfg['name']}_fold{fold}_seed{seed}.pt")
    eval_seed = 9_000_000 + 1000 * fold                                   # ONE realistic draw per mission (never trained on)
    res = dict(test_idx=te, train_idx=tr, val_idx=va, best_val=best, train_s=time.time() - t0)
    te_don = None
    if shuf:
        if kind == "other_room":
            te_don = donors(D, te, te, "other_room", np.random.default_rng([seed, fold, 7]))
        else:                                                              # deterministic within-room pair swap at test
            te_don = donors(D, te, te, "within_room", np.random.default_rng([seed, fold, 7]))
    res["test"] = predict(C, net, cfg, te, eval_seed, te_don)
    res["train"] = predict(C, net, cfg, tr, eval_seed + 1, donors(D, tr, tr, kind, np.random.default_rng([seed, fold, 6])) if shuf else None)
    res["val"] = predict(C, net, cfg, va, eval_seed + 2, don_va)
    res["test_donors"] = te_don if te_don is not None else np.full(len(te), -1)
    # counterfactual position swap (test): own context, CSI of the other test position of the same room
    sw = donors(D, te, te, "within_room", np.random.default_rng([seed, fold, 5]))
    res["swap_donor"] = sw
    res["swap"] = predict(C, net, dict(cfg, variant="main") if cfg.get("variant", "main") != "map_only" else cfg, te, eval_seed, sw)
    log.write(json.dumps(dict(name=cfg["name"], fold=fold, seed=seed, curve=curve, best_val=best, train_s=round(res["train_s"], 1))) + "\n")
    log.flush()
    return res


def run(C, cfg, seed=0):
    R = OUT / "runs"; R.mkdir(parents=True, exist_ok=True)
    f = R / f"{cfg['name']}_seed{seed}.npz"
    if f.is_file():
        print("exists", f.name, flush=True); return
    est = 4 * 60
    if BL.left() < est:
        print("BUDGET STOP before", cfg["name"], flush=True); return
    log = open(R / "curves.jsonl", "a")
    t0 = time.time()
    store = {}
    for fold in range(4):
        if BL.left() < 50:
            print("BUDGET STOP inside", cfg["name"], fold, flush=True); return
        r = train_fold(C, cfg, fold, seed, log)
        for k, v in r.items():
            if isinstance(v, dict):
                for kk, vv in v.items():
                    if vv is not None:
                        store.setdefault(f"{k}/{kk}", []).append(vv)
            else:
                store.setdefault(k, []).append(v)
    np.savez_compressed(f, cfg=json.dumps(cfg), **{k: (np.concatenate(v) if np.ndim(v[0]) else np.array(v)) for k, v in store.items()})
    print(f"{cfg['name']}: {time.time() - t0:.0f} s (left {BL.left():.0f} s)", flush=True)


HEAT_IMP = dict(src="port", head="heat")
EXPS = {
    "B":   dict(name="B_heat_imp", **HEAT_IMP),
    "MAP": dict(name="MAPGEO_heat_imp", variant="map_only", **HEAT_IMP),
    "SHO": dict(name="SHUF_other_room_heat_imp", variant="shuffled_other_room", **HEAT_IMP),
    "SHW": dict(name="SHUF_within_room_heat_imp", variant="shuffled_within_room", **HEAT_IMP),
    "CSI": dict(name="CSIONLY_heat_imp", variant="csi_only", **HEAT_IMP),
    "BC":  dict(name="B_heat_clean", src="clean", head="heat"),
    "BXY": dict(name="B_coord_imp", src="port", head="coord"),
    "BB":  dict(name="B_heat_imp_BUILDING", building=True, **HEAT_IMP),
    "MAPB": dict(name="MAPGEO_heat_imp_BUILDING", variant="map_only", building=True, **HEAT_IMP),
}


def main():
    names = sys.argv[2:]
    BL.start_ledger("phase2 train " + " ".join(names), 240)
    D = load_data()
    C = Ctx(D)
    print("loaded", len(D["meta"]), "missions", flush=True)
    for n in names:
        run(C, EXPS[n])


if __name__ == "__main__":
    main()
