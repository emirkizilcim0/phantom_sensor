"""E1.5 lab (14 Dec 2026) - design: slam_out/v6/e1_5/E1_5_design_frozen.md. Exploratory; E1 verdict untouched.

Reuses E1 Stage-1 renders + cached features only. Every GPU process appends its wall time to
slam_out/v6/e1_5/gpu_ledger.jsonl and refuses to start a run past the cap (3300 s of 3600 s).

    python simulation/robot_testing/e15_lab.py cache                 # CPU: single-file caches on D: (not GPU)
    python simulation/robot_testing/e15_lab.py portcheck             # CPU: GPU-port vs numpy esp32_impair
    python simulation/robot_testing/e15_lab.py run <exp> [...]       # GPU experiments (see EXPS)
"""
from __future__ import annotations

import atexit
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "simulation/robot_testing")]
OUT = ROOT / "slam_out/v6/e1_5"
CACHE = Path("D:/kiroshi_cache/v6_e1/e15_cache")
LEDGER = OUT / "gpu_ledger.jsonl"
CAP_S, TOTAL_S = 3300.0, 3600.0
GRID = 64


# =========================================================================== budget ledger
def gpu_used():
    if not LEDGER.is_file():
        return 0.0
    return sum(json.loads(l)["seconds"] for l in LEDGER.read_text().splitlines() if l.strip() and json.loads(l).get("kind") == "process")


def start_ledger(tag):
    t0 = time.time()
    used = gpu_used()
    if used >= CAP_S:
        raise SystemExit(f"GPU cap reached ({used:.0f} s)")

    def done():
        with open(LEDGER, "a") as f:
            f.write(json.dumps(dict(kind="process", tag=tag, start=time.strftime("%F %T", time.localtime(t0)),
                                    seconds=round(time.time() - t0, 1))) + "\n")
    atexit.register(done)
    return used


# =========================================================================== data
def build_cache():
    """CPU: pack the 684 cached feature files + clean CFRs into single .npy files for fast loading."""
    from e1_render import stage1_missions, key, STAGE1_DIR
    from e1_data import FEAT, MAP_FILE
    CACHE.mkdir(parents=True, exist_ok=True)
    folds = json.loads((ROOT / "slam_out/v6/e1/folds.json").read_text())
    cl_of = {room: c["cluster"] for c in folds["clusters"] for room in c["rooms"]}
    mis = stage1_missions()
    n = len(mis)
    amp = np.lib.format.open_memmap(CACHE / "amp.npy", "w+", np.float16, (n, 24, 3, 250, 52))
    cfr = np.lib.format.open_memmap(CACHE / "cfr.npy", "w+", np.complex64, (n, 3, 1000, 52))
    small = {k: [] for k in ("stops", "t_end", "tx", "target", "presence", "side")}
    meta = []
    for j, (src, i, s) in enumerate(mis):
        k = key(src, i, s)
        d = np.load(FEAT / f"{k}.npz")
        amp[j] = d["amp"]
        cfr[j] = np.load(STAGE1_DIR / f"{k}.npz")["cfr"]
        for q in small:
            small[q].append(d[q])
        m = json.loads(str(d["meta"]))
        m.update(cluster=cl_of[s["room"]], fold=folds["room_fold"][s["room"]], wall_material=s.get("wall_material"),
                 area=s.get("area"))
        meta.append(m)
    amp.flush(), cfr.flush()
    np.savez(CACHE / "small.npz", **{q: np.stack(v) for q, v in small.items()})
    maps = dict(np.load(FEAT / MAP_FILE))
    np.save(CACHE / "maps.npy", np.stack([maps[m["room"]] for m in meta]))
    (CACHE / "meta.json").write_text(json.dumps(meta))
    print("cache", n)


def load(need_cfr=True):
    D = dict(np.load(CACHE / "small.npz"))
    D["meta"] = json.loads((CACHE / "meta.json").read_text())
    D["amp"] = np.load(CACHE / "amp.npy", mmap_mode="r")
    D["maps"] = np.load(CACHE / "maps.npy")
    if need_cfr:
        D["cfr"] = np.load(CACHE / "cfr.npy", mmap_mode="r")
    D["fold"] = np.array([m["fold"] for m in D["meta"]])
    D["cluster"] = np.array([m["cluster"] for m in D["meta"]])
    D["occ"] = D["presence"] > 0.5
    return D


def pairs_of(D, idx):
    by = {}
    for i in idx:
        m = D["meta"][i]
        if m["kind"] == "matched":
            by.setdefault((m["room"], m["tx_key"], m["motion"]), {})[m["label"]] = i
    return [(d[1], d[0]) for d in by.values() if 0 in d and 1 in d]          # (ahead, behind)


# =========================================================================== GPU port of esp32_impair (amplitude)
def imp_consts():
    import complex_csi_study as c
    return dict(target=c.IMP.get("median_iq_magnitude", 13.3), slope=c.IMP.get("phase_slope_sd_rad_per_sc", 0.0037),
                jitter=c.IMP.get("packet_log_gain_jitter_sd", 0.063), step_rate=0.02, loss=0.005)


def impair_t(h, gen, comps=("noise", "phase", "agc", "quant", "loss"), C=None):
    """h: complex64 [B, T, K] clean CFR (one window per row) -> impaired amplitude [B, T, K] (float32).
    Same order and statistics as complex_csi_study.esp32_impair; components can be switched off one at a time."""
    import torch
    C = C or imp_consts()
    B, T, K = h.shape
    dev = h.device
    R = lambda *s: torch.rand(*s, generator=gen, device=dev)
    N = lambda *s: torch.randn(*s, generator=gen, device=dev)
    h = h.clone()
    if "noise" in comps:
        snr = 15 + 15 * R(B, 1, 1)
        p = (h.abs() ** 2).mean((1, 2), keepdim=True)
        sd = torch.sqrt(p / 10 ** (snr / 10) / 2)
        h = h + sd * torch.complex(N(B, T, K), N(B, T, K))
    if "phase" in comps:
        k = torch.arange(K, device=dev) - K / 2
        ph = 2 * np.pi * R(B, T, 1) + C["slope"] * N(B, T, 1) * k
        h = h * torch.exp(1j * ph)
    if "agc" in comps:
        g = C["target"] / (h.abs().median(-1, keepdim=True).values + 1e-12)
        rate = C["step_rate"] * R(B, 1)
        steps = torch.cumsum((R(B, T) < rate).long(), 1)                      # [B, T]
        table = 0.1 * N(B, T + 1)
        g = g * torch.exp(C["jitter"] * N(B, T, 1) + torch.gather(table, 1, steps)[..., None])
        h = h * g
    elif "quant" in comps:                                                    # quantize at the AGC target level
        h = h * (C["target"] / (h.abs().median(-1, keepdim=True).values.median(1, keepdim=True).values + 1e-12))
    if "quant" in comps:
        h = torch.complex(torch.round(h.real), torch.round(h.imag))
    if "loss" in comps:
        keep = R(B, T) >= C["loss"]
        keep[:, 0] = True
        ar = torch.arange(T, device=dev).expand(B, T)
        src = torch.cummax(torch.where(keep, ar, torch.zeros_like(ar)), 1).values
        h = torch.gather(h, 1, src[..., None].expand(B, T, K))
    return h.abs().float()


def add_cue(h, side, depth, stop):
    """Positive control: on window `stop` of the stop nearest the person, multiply the clean CFR by
    1 + depth * sin(2 pi 0.25 t) * cos(2 pi 3 k / 52) (zero-mean across subcarriers -> survives AGC)."""
    import torch
    T, K = h.shape[-2:]
    t = torch.arange(T, device=h.device) / 100.0
    k = torch.arange(K, device=h.device)
    mod = 1 + depth * torch.sin(2 * np.pi * 0.25 * t)[:, None] * torch.cos(2 * np.pi * 3 * k / K)[None]
    return h * mod


def port_check():
    """CPU: compare the GPU port (run on CPU) with numpy esp32_impair on 20 windows x 8 draws."""
    import torch
    from complex_csi_study import esp32_impair
    D = load()
    rng = np.random.default_rng(0)
    rows = rng.choice(len(D["meta"]), 20, replace=False)
    stats = {"numpy": [], "port": []}
    for r in rows:
        w = np.asarray(D["cfr"][r, 1])
        for d in range(8):
            a = np.abs(esp32_impair(w, np.random.default_rng([r, d])))
            g = torch.Generator().manual_seed(int(r * 100 + d))
            b = impair_t(torch.as_tensor(w)[None], g)[0].numpy()
            for name, x in (("numpy", a), ("port", b)):
                lx = np.log(np.maximum(x, 1e-3))
                stats[name].append([np.median(x), np.median(x.std(0)), np.median(np.abs(np.diff(lx, axis=0)))])
    s = {k: np.median(np.array(v), 0).tolist() for k, v in stats.items()}
    rel = (np.abs(np.array(s["port"]) - np.array(s["numpy"])) / np.abs(np.array(s["numpy"]))).tolist()
    res = dict(metrics=["median amplitude", "median temporal std", "median |dlog|"], numpy=s["numpy"], port=s["port"],
               relative_difference=rel, ok=bool(max(rel) < 0.05))
    (OUT / "audit/port_check.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


# =========================================================================== model (E1 family)
def build_net(fs=25, use_map=True, rep="e1"):
    import torch
    import torch.nn as nn
    F = nn.functional
    Tn = 250 if fs == 25 else 1000
    CH = 104 if rep == "both" else 52                      # AM1: static (E1) and/or self-normalised dynamic stream

    class CSIEnc(nn.Module):
        def __init__(self):
            super().__init__()
            if fs == 100:                                  # learned stride-4 front end, initialised to the 4-packet mean
                self.front = nn.Conv1d(CH, CH, 4, stride=4)
                with torch.no_grad():
                    self.front.weight.zero_()
                    self.front.weight[torch.arange(CH), torch.arange(CH)] = 0.25
                    self.front.bias.zero_()
            self.sub = nn.Conv1d(CH, 48, 1)
            self.t = nn.ModuleList([nn.Conv1d(48, 48, 5, padding=2 * d, dilation=d) for d in (1, 2, 4)])
            self.n = nn.ModuleList([nn.GroupNorm(4, 48) for _ in range(3)])
            self.att = nn.Conv1d(48, 1, 1)
            self.out = nn.Linear(96, 64)

        def forward(self, x):
            if fs == 100:
                x = self.front(x)
            h = F.gelu(self.sub(x))
            for c, n in zip(self.t, self.n):
                h = h + F.gelu(n(c(h)))
            w = torch.softmax(self.att(h), -1)
            return self.out(torch.cat([(h * w).sum(-1), h.std(-1)], -1))

    class MapEnc(nn.Module):
        def __init__(self):
            super().__init__()
            self.c = nn.Sequential(nn.Conv2d(3, 16, 3, padding=1), nn.GELU(), nn.Conv2d(16, 16, 3, padding=1), nn.GELU())
            self.e = nn.Linear(32, 32)

        def forward(self, m):
            f = self.c(m)
            return f, self.e(torch.cat([f.mean((2, 3)), f.amax((2, 3))], -1))

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.csi, self.map = CSIEnc(), MapEnc()
            self.gru = nn.GRU(64 + 2 + 2 + 1 + 32, 96, batch_first=True)
            self.hproj = nn.Linear(96, 16)
            self.heat = nn.Sequential(nn.Conv2d(34, 32, 3, padding=1), nn.GELU(), nn.Conv2d(32, 32, 3, padding=1), nn.GELU(),
                                      nn.Conv2d(32, 1, 1))
            self.side = nn.Sequential(nn.Linear(96, 32), nn.GELU(), nn.Linear(32, 1))
            self.pres = nn.Sequential(nn.Linear(96, 32), nn.GELU(), nn.Linear(32, 1))
            g = (torch.arange(GRID) + 0.5) / GRID * 2 - 1
            yy, xx = torch.meshgrid(g, g, indexing="ij")
            self.register_buffer("coords", torch.stack([xx, yy])[None])
            self.stats = {}

        def forward(self, amp, stops, tx, t_end, maps):
            B = amp.shape[0]
            med = amp.flatten(-2).median(-1).values[..., None, None]
            x = torch.log(amp.clamp_min(1e-3) / med.clamp_min(1e-3))           # E1: static profile kept, one median per window
            if rep in ("dyn", "both"):                                         # AM1: dynamic stream, as installed v4's normalisation
                d = x - x.mean(-2, keepdim=True)
                noise = (d[..., 1:, :] - d[..., :-1, :]).abs().flatten(-2).median(-1).values[..., None, None] + 1e-6
                d = (d / noise).clamp(-30, 30)
                x = d if rep == "dyn" else torch.cat([x, d], -1)
            e = self.csi(x.reshape(B * 3, Tn, CH).transpose(1, 2)).reshape(B, 3, 64)
            if not use_map:
                maps = torch.zeros_like(maps)
            mf, me = self.map(maps.reshape(B * 3, 3, GRID, GRID))
            seq = torch.cat([e, stops / 5.0, tx[:, None].expand(B, 3, 2) / 5.0, t_end[..., None] / 60.0, me.reshape(B, 3, 32)], -1)
            h = self.gru(seq)[0][:, -1]
            self.stats = dict(emb=e, h=h)
            if not getattr(self, "need_heat", True):
                return torch.zeros(B, GRID * GRID, device=h.device), self.side(h)[:, 0], self.pres(h)[:, 0]
            f_last = mf.reshape(B, 3, 16, GRID, GRID)[:, -1]
            z = torch.cat([f_last, self.hproj(h)[..., None, None].expand(B, 16, GRID, GRID), self.coords.expand(B, 2, GRID, GRID)], 1)
            return self.heat(z).reshape(B, GRID * GRID), self.side(h)[:, 0], self.pres(h)[:, 0]
    return Net()


# =========================================================================== engine
class Ctx:
    def __init__(self, D, need):
        import torch
        self.D, self.dev = D, "cuda"
        T = lambda a, dt=torch.float32: torch.as_tensor(np.asarray(a), dtype=dt, device=self.dev)
        self.stops, self.tx, self.t_end = T(D["stops"]), T(D["tx"]), T(D["t_end"])
        self.maps = T(D["maps"], torch.uint8)
        self.side = T(np.nan_to_num(D["side"])); self.pres = T(D["presence"])
        from e1_data import to_cell, cell_centres
        self.cell = torch.as_tensor(to_cell(D["target"]), device=self.dev)
        self.XY = T(cell_centres())
        self.amp = T(D["amp"], torch.float16) if "cached" in need else None
        self.cfr = torch.as_tensor(np.asarray(D["cfr"]), device=self.dev) if "cfr" in need else None

    def csi(self, idx, draws, cfg, gen):
        import torch
        idx_t = torch.as_tensor(idx, device=self.dev)
        if cfg["src"] == "cached":
            return self.amp[idx_t, torch.as_tensor(draws, device=self.dev)].float()
        h = self.cfr[idx_t]                                                   # [B, 3, 1000, 52]
        if cfg.get("cue"):
            s = self.side[idx_t]
            near = torch.where(s > 0.5, 2, 0)                                 # s3 if ahead, s1 if behind
            for b in range(len(idx)):
                if self.pres[idx_t[b]] > 0.5:
                    w = int(near[b])
                    h[b, w] = add_cue(h[b, w], 1, cfg["cue"], w)
        B = h.shape[0]
        if cfg["src"] == "clean":
            a = h.abs()
        else:
            a = impair_t(h.reshape(B * 3, 1000, 52), gen, cfg.get("comps", ("noise", "phase", "agc", "quant", "loss"))).reshape(B, 3, 1000, 52)
        if cfg["fs"] == 25:
            a = a.reshape(B, 3, 250, 4, 52).mean(3)
        return a

    def inputs(self, idx, draws, cfg, gen, donor=None):
        import torch
        v = cfg.get("variant", "main")
        cidx = donor if v == "shuffled_csi" else idx
        amp = self.csi(cidx, draws, cfg, gen)
        i = torch.as_tensor(idx, device=self.dev)
        ctx = torch.as_tensor(donor if v == "shuffled_pose" else idx, device=self.dev)
        stops, tx, t_end, maps = self.stops[ctx], self.tx[ctx], self.t_end[ctx], self.maps[i].float()
        if v == "map_only":
            amp = torch.ones_like(amp)
        if v == "csi_only":
            maps, stops, tx, t_end = 0 * maps, 0 * stops, 0 * tx, 0 * t_end
        return amp, stops, tx, t_end, maps


def losses(net_out, C, idx, w):
    import torch
    import torch.nn.functional as F
    heat, side, pres = net_out
    i = torch.as_tensor(idx, device=C.dev)
    occ = C.cell[i] >= 0
    L = {"pres": F.binary_cross_entropy_with_logits(pres, C.pres[i])}
    L["heat"] = F.cross_entropy(heat[occ], C.cell[i][occ]) if occ.any() else heat.sum() * 0
    L["side"] = F.binary_cross_entropy_with_logits(side[occ], C.side[i][occ]) if occ.any() else side.sum() * 0
    L["total"] = sum(w[k] * L[k] for k in ("heat", "side", "pres"))
    return L


def module_grad_norms(net):
    out = {}
    for name in ("csi", "map", "gru", "heat", "side", "pres"):
        g = [p.grad.norm() ** 2 for p in getattr(net, name).parameters() if p.grad is not None]
        out[name] = float(sum(g) ** 0.5) if g else 0.0
    return out


def eval_draw_seed(fold, d):
    return 7_000_000 + 1000 * fold + d                                       # held-out port draws (never used in training)


def train_fold(C, cfg, fold, seed, log):
    """Cross-room run for one fold. cfg: name, w (loss weights), src, fs, variant, use_map, steps, ckpt (metrics)."""
    import torch
    from e1_train import donors
    D = C.D
    torch.manual_seed(seed)
    rng = np.random.default_rng([seed, fold, 15])
    part = {f: ("test" if f == fold else "val" if f == (fold + 1) % 5 else "train") for f in range(5)}
    tr, va, te = (np.flatnonzero([part[f] == p for f in D["fold"]]) for p in ("train", "val", "test"))
    if cfg["w"]["pres"] == 0:
        tr = tr[D["occ"][tr]]
    net = build_net(cfg["fs"], cfg.get("use_map", True), cfg.get("rep", "e1")).to(C.dev)
    net.need_heat = cfg["w"]["heat"] > 0
    opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=1e-4)
    steps = cfg["steps"]
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=2e-3, total_steps=steps)
    shuf = cfg.get("variant") in ("shuffled_csi", "shuffled_pose")
    dv = donors(D["meta"], va, part, True, np.random.default_rng([seed, fold, 99])) if shuf else va
    gen = torch.Generator(device=C.dev).manual_seed(int(1e6 * seed + 1000 * fold + 1))
    best = {m: (1e9, None) for m in cfg["ckpt"]}
    curve = []
    for step in range(steps):
        net.train()
        j = rng.choice(len(tr), 32, replace=len(tr) < 32)
        idx = tr[j]
        don = donors(D["meta"], tr, part, True, rng)[j] if shuf else None
        draws = rng.integers(0, 16, len(idx))
        out = net(*C.inputs(idx, draws, cfg, gen, don))
        L = losses(out, C, idx, cfg["w"])
        opt.zero_grad()
        L["total"].backward()
        gn = module_grad_norms(net) if (step + 1) % 100 == 0 else None
        opt.step()
        sched.step()
        if (step + 1) % 100 == 0 or step == steps - 1:
            v = validate(C, net, cfg, va, dv, fold)
            curve.append(dict(step=step + 1, train={k: float(x) for k, x in L.items()}, val=v, grad=gn))
            for m in cfg["ckpt"]:
                if v[m] < best[m][0]:
                    best[m] = (v[m], {k: t.detach().clone() for k, t in net.state_dict().items()})
    res = {}
    for m, (score, state) in best.items():
        net.load_state_dict(state)
        res[m] = dict(val_score=score, test=predict(C, net, cfg, te, fold, part, seed, "test"),
                      val=predict(C, net, cfg, va, fold, part, seed, "val"))
        if m == cfg["ckpt"][0] and cfg.get("states"):
            res[m]["states"] = states(C, net, cfg, np.arange(len(D["meta"])), fold)
    log.write(json.dumps(dict(name=cfg["name"], fold=fold, seed=seed, curve=curve)) + "\n")
    log.flush()
    return res, (tr, va, te)


def validate(C, net, cfg, va, dv, fold):
    import torch
    net.eval()
    acc = {k: 0.0 for k in ("heat", "side", "pres", "total")}
    n = 0
    with torch.no_grad():
        for d in (16, 17):
            gen = torch.Generator(device=C.dev).manual_seed(eval_draw_seed(fold, d) + 500)
            for b in range(0, len(va), 64):
                idx = va[b:b + 64]
                L = losses(net(*C.inputs(idx, np.full(len(idx), d), cfg, gen, dv[b:b + 64])), C, idx, cfg["w"])
                for k in acc:
                    acc[k] += float(L[k]) * len(idx)
                n += len(idx)
    return {k: v / n for k, v in acc.items()}


def predict(C, net, cfg, idx_all, fold, part, seed, which):
    """Per mission and per test draw 16..23: side prob, presence prob, expected / argmax xy; + 8-draw-mean heatmap decode."""
    import torch
    from e1_train import donors
    shuf = cfg.get("variant") in ("shuffled_csi", "shuffled_pose")
    don = donors(C.D["meta"], idx_all, part, True, np.random.default_rng([seed, fold, 7 if which == "test" else 8])) if shuf else idx_all
    n = len(idx_all)
    side = np.zeros((n, 8), np.float32); pres = np.zeros((n, 8), np.float32)
    xy_e = np.zeros((n, 8, 2), np.float32); xy_a = np.zeros((n, 8, 2), np.float32)
    hm = torch.zeros(n, GRID * GRID, device=C.dev)
    net.eval()
    with torch.no_grad():
        for d in range(16, 24):
            gen = torch.Generator(device=C.dev).manual_seed(eval_draw_seed(fold, d))
            for b in range(0, n, 64):
                sl = slice(b, b + 64)
                h, s, p = net(*C.inputs(idx_all[sl], np.full(len(idx_all[sl]), d), cfg, gen, don[sl]))
                ph = torch.softmax(h, -1)
                hm[sl] += ph / 8
                side[sl, d - 16] = torch.sigmoid(s).cpu().numpy(); pres[sl, d - 16] = torch.sigmoid(p).cpu().numpy()
                xy_e[sl, d - 16] = (ph @ C.XY).cpu().numpy(); xy_a[sl, d - 16] = C.XY[ph.argmax(-1)].cpu().numpy()
    return dict(idx=idx_all, side=side, pres=pres, xy_exp=xy_e, xy_arg=xy_a,
                xy_exp_mean=(hm @ C.XY).cpu().numpy(), xy_arg_mean=C.XY[hm.argmax(-1)].cpu().numpy())


def states(C, net, cfg, idx_all, fold):
    import torch
    out = np.zeros((len(idx_all), 96), np.float32)
    net.eval()
    with torch.no_grad():
        gen = torch.Generator(device=C.dev).manual_seed(eval_draw_seed(fold, 16))
        for b in range(0, len(idx_all), 64):
            sl = slice(b, b + 64)
            net(*C.inputs(idx_all[sl], np.full(len(idx_all[sl]), 16), dict(cfg, variant="main"), gen))
            out[sl] = net.stats["h"].cpu().numpy()
    return out


def run_cross(C, cfg, seeds=(0,)):
    """5 folds x seeds -> slam_out/v6/e1_5/runs/<name>_seed<s>.npz (per checkpoint metric)."""
    R = OUT / "runs"
    R.mkdir(parents=True, exist_ok=True)
    log = open(OUT / "runs" / "curves.jsonl", "a")
    for seed in seeds:
        f_out = R / f"{cfg['name']}_seed{seed}.npz"
        if f_out.is_file():
            print("exists", f_out.name); continue
        t0 = time.time()
        if gpu_used() + (time.time() - T_PROC) > CAP_S:
            print("CAP STOP before", cfg["name"], seed, flush=True); return False
        store = {}
        for fold in cfg.get("folds", range(5)):
            res, _ = train_fold(C, cfg, fold, seed, log)
            for m, r in res.items():
                for part in ("test", "val"):
                    for k, v in r[part].items():
                        store.setdefault(f"{m}/{part}/{k}", []).append(v)
                store.setdefault(f"{m}/val_score", []).append(r["val_score"])
                if "states" in r:
                    store.setdefault(f"{m}/states", []).append(r["states"])
        np.savez_compressed(f_out, cfg=json.dumps(cfg), **{k: np.concatenate(v) if np.ndim(v[0]) else np.array(v) for k, v in store.items()})
        print(f"{cfg['name']} seed {seed}: {time.time() - t0:.0f} s (process {time.time() - T_PROC:.0f} s, ledger before {gpu_used():.0f} s)", flush=True)
    return True


T_PROC = time.time()


# =========================================================================== A: memorization
def memorize(C, name, src, fs=25, fixed_draw=None, cue=None, steps=1000, comps=None, rep="e1"):
    import torch
    import torch.nn.functional as F
    D = C.D
    rng = np.random.default_rng(1515)
    tr_pairs = pairs_of(D, np.flatnonzero(np.isin(D["fold"], [2, 3, 4])))
    va_pairs = pairs_of(D, np.flatnonzero(D["fold"] == 1))
    tp = [tr_pairs[i] for i in rng.choice(len(tr_pairs), 32, replace=False)]
    vp = [va_pairs[i] for i in rng.choice(len(va_pairs), 16, replace=False)]
    tr = np.array([i for p in tp for i in p]); va = np.array([i for p in vp for i in p])
    cfg = dict(src=src, fs=fs, cue=cue, variant="main")
    if comps:
        cfg["comps"] = comps
    torch.manual_seed(0)
    net = build_net(fs, use_map=False, rep=rep).to(C.dev)
    net.need_heat = False
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    gen = torch.Generator(device=C.dev).manual_seed(424242)
    y_tr = C.side[torch.as_tensor(tr, device=C.dev)]
    y_va = C.side[torch.as_tensor(va, device=C.dev)]

    def batch(idx, draw, g):
        return C.inputs(idx, np.full(len(idx), draw), cfg, g)

    fixed = None
    if fixed_draw is not None:                      # A1/A2: identical inputs every step
        fixed = batch(tr, fixed_draw, torch.Generator(device=C.dev).manual_seed(1))

    def evaluate(idx, y, draws):
        net.eval()
        with torch.no_grad():
            lg = []
            for d in draws:
                g = torch.Generator(device=C.dev).manual_seed(9_000_000 + d)
                inp = fixed if (fixed is not None and idx is tr and d == fixed_draw) else batch(idx, d, g)
                lg.append(net(*inp)[1])
            lg = torch.stack(lg)                                              # [draws, n]
            p = torch.sigmoid(lg).mean(0)
            loss = float(F.binary_cross_entropy_with_logits(lg, y.expand_as(lg)))
            acc = float(((p > 0.5).float() == y).float().mean())
            dl = (lg.mean(0)[0::2] - lg.mean(0)[1::2]).abs()                  # within-pair |logit difference| (ahead, behind order)
            order = float((lg.mean(0)[0::2] > lg.mean(0)[1::2]).float().mean())
            return dict(loss=loss, acc=acc, pair_logit_gap=float(dl.mean()), pair_order=order,
                        p_mean=float(p.mean()), p_std=float(p.std()))
    held = list(range(16, 24))
    curve = []
    t0 = time.time()
    for step in range(steps + 1):
        if step % 50 == 0:
            row = dict(step=step,
                       train_fixed=evaluate(tr, y_tr, [fixed_draw]) if fixed is not None else None,
                       train_heldout_draws=evaluate(tr, y_tr, held),
                       val_pairs=evaluate(va, y_va, held))
            net.eval()
            with torch.no_grad():
                net(*(fixed if fixed is not None else batch(tr, 16, torch.Generator(device=C.dev).manual_seed(3))))
            e, h = net.stats["emb"], net.stats["h"]
            row.update(emb_var=float(e.reshape(-1, 64).var(0).mean()), h_mean=float(h.mean()), h_std=float(h.std()),
                       grad=gn if step else None)
            curve.append(row)
        if step == steps:
            break
        net.train()
        inp = fixed if fixed is not None else batch(tr, 0, gen)
        lg = net(*inp)[1]
        loss = F.binary_cross_entropy_with_logits(lg, y_tr)
        opt.zero_grad()
        loss.backward()
        gn = module_grad_norms(net)
        opt.step()
    res = dict(name=name, src=src, fs=fs, fixed_draw=fixed_draw, cue=cue, comps=comps, steps=steps, n_train_pairs=32, n_val_pairs=16,
               seconds=round(time.time() - t0, 1), final=curve[-1], curve=curve)
    (OUT / "memorization").mkdir(parents=True, exist_ok=True)
    (OUT / "memorization" / f"{name}.json").write_text(json.dumps(res, indent=1))
    f = curve[-1]
    print(name, f"{res['seconds']} s", "train_fixed", f["train_fixed"] and round(f["train_fixed"]["acc"], 3),
          "train_heldout", round(f["train_heldout_draws"]["acc"], 3), "val", round(f["val_pairs"]["acc"], 3), flush=True)
    return res


# =========================================================================== experiment table (frozen design §3)
SIDE = dict(heat=0.0, side=1.0, pres=0.0)
EXPS = {
    "P":   dict(name="P_cue010", w=SIDE, src="port", fs=25, cue=0.01, ckpt=["side"]),
    "C2":  dict(name="C2_clean25", w=SIDE, src="clean", fs=25, ckpt=["side"]),
    "C4":  dict(name="C4_imp25", w=SIDE, src="port", fs=25, ckpt=["side"]),
    "C1":  dict(name="C1_clean100", w=SIDE, src="clean", fs=100, ckpt=["side"]),
    "C3":  dict(name="C3_imp100", w=SIDE, src="port", fs=100, ckpt=["side"]),
    "B0":  dict(name="B0_multitask", w=dict(heat=1.0, side=1.0, pres=1.0), src="cached", fs=25, ckpt=["total", "side"], states=True),
    "B1":  dict(name="B1_side", w=SIDE, src="cached", fs=25, ckpt=["side"], states=True),
    "B1s": dict(name="B1s_side_shuffled", w=SIDE, src="cached", fs=25, variant="shuffled_csi", ckpt=["side"]),
    "B2":  dict(name="B2_heat", w=dict(heat=1.0, side=0.0, pres=0.0), src="cached", fs=25, ckpt=["heat"]),
    "B2m": dict(name="B2m_heat_maponly", w=dict(heat=1.0, side=0.0, pres=0.0), src="cached", fs=25, variant="map_only", ckpt=["heat"]),
    "B3":  dict(name="B3_pres", w=dict(heat=0.0, side=0.0, pres=1.0), src="cached", fs=25, ckpt=["pres"], states=True),
    "B3c": dict(name="B3c_pres_csionly", w=dict(heat=0.0, side=0.0, pres=1.0), src="cached", fs=25, variant="csi_only", ckpt=["pres"]),
    "C5":  dict(name="C5_noise25", w=SIDE, src="port", fs=25, comps=("noise",), ckpt=["side"]),
    "C6":  dict(name="C6_agc25", w=SIDE, src="port", fs=25, comps=("agc",), ckpt=["side"]),
    "C7":  dict(name="C7_quant25", w=SIDE, src="port", fs=25, comps=("phase", "quant"), ckpt=["side"]),
    "C8":  dict(name="C8_loss25", w=SIDE, src="port", fs=25, comps=("loss",), ckpt=["side"]),
}
for _k in list(EXPS):                                                       # AM1 variants (dated 14 Dec 2026, before results)
    for _r in ("dyn", "both"):
        EXPS[f"{_k}-{_r}"] = dict(EXPS[_k], name=f"{EXPS[_k]['name']}_{_r}", rep=_r)
EXPS["Pdbg-dyn"] = dict(EXPS["P-dyn"], name="DEBUG_P_cue010_dyn_folds01", folds=[0, 1])
EXPS["Pdbg-both"] = dict(EXPS["P-both"], name="DEBUG_P_cue010_both_folds01", folds=[0, 1])
EXPS["P-dyn-234"] = dict(EXPS["P-dyn"], name="P_cue010_dyn_folds234", folds=[2, 3, 4])   # folds 0-1 = DEBUG run (same cfg/seed)
MEM = {
    "A1": dict(src="cached", fixed_draw=0),
    "A2": dict(src="clean", fixed_draw=16),
    "A3": dict(src="port", cue=0.01),
    "A4": dict(src="port"),
    "A3-dyn": dict(src="port", cue=0.01, rep="dyn"),
    "A4-dyn": dict(src="port", rep="dyn"),
}


def main():
    cmd = sys.argv[1]
    if cmd == "cache":
        return build_cache()
    if cmd == "portcheck":
        return port_check()
    if cmd == "run":
        import torch
        names = sys.argv[2:]
        seeds = (0,)
        if "--seeds" in names:
            k = names.index("--seeds"); seeds = tuple(int(x) for x in names[k + 1:]); names = names[:k]
        used = start_ledger("run " + " ".join(sys.argv[2:]))
        print(f"GPU ledger before: {used:.0f} s of {TOTAL_S:.0f}", flush=True)
        D = load()
        need = {"cfr" if (n in MEM and MEM[n]["src"] != "cached") or (n in EXPS and EXPS[n]["src"] != "cached") else "cached" for n in names}
        need |= {"cached"} if any(n in MEM and MEM[n]["src"] == "cached" for n in names) else set()
        C = Ctx(D, need)
        print("loaded", round(time.time() - T_PROC), "s", torch.cuda.memory_allocated() / 1e9, "GB", flush=True)
        for n in names:
            if gpu_used() + (time.time() - T_PROC) > CAP_S:
                print("CAP STOP before", n, flush=True); break
            if n in MEM:
                memorize(C, n, **MEM[n])
            else:
                cfg = dict(EXPS[n], steps=1500)
                run_cross(C, cfg, seeds)


if __name__ == "__main__":
    main()
