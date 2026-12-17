"""E2-0 lab (15 Dec 2026) - design: slam_out/v6/e2_0/E2_0_DESIGN_FROZEN.md. Exploratory (E1 development data).

2 x 2 architecture matrix on AM1 (dynamic-stream) CSI, along-route side task:
  A  pooled per-stop CSI encoder, geometry LATE (GRU input)            (E1.5 reference family)
  B  A + EARLY geometry: FiLM from a learned per-stop geometry embedding inside every encoder block
  C  30 preserved temporal CSI tokens (1 s patches x 3 stops) + cross-stop Transformer, geometry LATE (after it)
  D  C + EARLY geometry: learned per-stop geometry embedding ADDED to every CSI token before the Transformer
Geometry = raw route-frame coordinates only (stop xy, Tx xy, elapsed time); no distances / formulas. Map = E1 MapEnc.
Reuses E1.5 data caches and loaders (e15_lab, unchanged). Own GPU ledger: slam_out/v6/e2_0/E2_0_GPU_LEDGER.jsonl.

    python simulation/robot_testing/e20_lab.py params                 # CPU: parameter audit
    python simulation/robot_testing/e20_lab.py run <exp> ... [--seeds 0 1]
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
import e15_lab as L  # noqa: E402  (unchanged E1.5 code: data, Ctx, impairment port)

OUT = ROOT / "slam_out/v6/e2_0"
LEDGER = OUT / "E2_0_GPU_LEDGER.jsonl"
CAP_S, TOTAL_S = 2550.0, 2700.0                       # 45 min hard maximum, 150 s reserve
GRID = 64
STEPS, BATCH, LR = 1500, 32, 2e-3
CUE_DEPTH = 0.01
T_PROC = time.time()


# =========================================================================== ledger
def gpu_used():
    if not LEDGER.is_file():
        return 0.0
    return sum(json.loads(l)["seconds"] for l in LEDGER.read_text().splitlines() if l.strip())


def start_ledger(tag):
    used = gpu_used()
    if used >= CAP_S:
        raise SystemExit(f"E2-0 GPU cap reached ({used:.0f} s)")
    t0 = time.time()

    def done():
        with open(LEDGER, "a") as f:
            f.write(json.dumps(dict(kind="process", tag=tag, start=time.strftime("%F %T", time.localtime(t0)),
                                    seconds=round(time.time() - t0, 1))) + "\n")
    atexit.register(done)
    return used


# =========================================================================== geometry bit for the planted control
def tx_closer_to_s3(D):
    """Per mission: is the Tx closer to the third stop than to the first? (planted-label generation + strata only)."""
    s1, s3 = D["stops"][:, 0], D["stops"][:, 2]
    return np.linalg.norm(D["tx"] - s3, axis=1) < np.linalg.norm(D["tx"] - s1, axis=1)


# =========================================================================== models
def dyn(amp):
    """AM1 dynamic stream (identical to e15_lab rep='dyn')."""
    import torch
    med = amp.flatten(-2).median(-1).values[..., None, None]
    x = torch.log(amp.clamp_min(1e-3) / med.clamp_min(1e-3))
    d = x - x.mean(-2, keepdim=True)
    noise = (d[..., 1:, :] - d[..., :-1, :]).abs().flatten(-2).median(-1).values[..., None, None] + 1e-6
    return (d / noise).clamp(-30, 30)


def build(arch, H=96, film_dim=32, d=64, ff=128):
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
            return self.e(torch.cat([f.mean((2, 3)), f.amax((2, 3))], -1))

    class Pooled(nn.Module):                                   # A / B
        def __init__(self, early):
            super().__init__()
            self.early = early
            self.sub = nn.Conv1d(52, 48, 1)
            self.t = nn.ModuleList([nn.Conv1d(48, 48, 5, padding=2 * k, dilation=k) for k in (1, 2, 4)])
            self.n = nn.ModuleList([nn.GroupNorm(4, 48) for _ in range(3)])
            self.att = nn.Conv1d(48, 1, 1)
            self.out = nn.Linear(96, 64)
            self.map = MapEnc()
            if early:
                self.geo = nn.Sequential(nn.Linear(5, film_dim), nn.GELU(), nn.Linear(film_dim, film_dim), nn.GELU())
                self.film = nn.ModuleList([nn.Linear(film_dim, 96) for _ in range(3)])
                for f in self.film:                             # start as identity modulation
                    nn.init.zeros_(f.weight), nn.init.zeros_(f.bias)
            self.gru = nn.GRU(64 + 5 + 32, H, batch_first=True)
            self.head = nn.Sequential(nn.Linear(H, 32), nn.GELU(), nn.Linear(32, 1))

        def forward(self, x, geo, maps):                        # x [B,3,T,52] dyn; geo [B,3,5]; maps [B,3,3,64,64]
            B = x.shape[0]
            h = F.gelu(self.sub(x.reshape(B * 3, -1, 52).transpose(1, 2)))
            g = self.geo(geo.reshape(B * 3, 5)) if self.early else None
            for i, (c, n) in enumerate(zip(self.t, self.n)):
                z = n(c(h))
                if self.early:
                    gb = self.film[i](g)
                    z = z * (1 + gb[:, :48, None]) + gb[:, 48:, None]
                h = h + F.gelu(z)
            w = torch.softmax(self.att(h), -1)
            e = self.out(torch.cat([(h * w).sum(-1), h.std(-1)], -1)).reshape(B, 3, 64)
            me = self.map(maps.reshape(B * 3, 3, GRID, GRID)).reshape(B, 3, 32)
            s = self.gru(torch.cat([e, geo, me], -1))[0][:, -1]
            self.state = s
            return self.head(s)[:, 0]

    class Tokens(nn.Module):                                   # C / D
        def __init__(self, early):
            super().__init__()
            self.early = early
            self.mix = nn.Conv1d(52, 16, 1)                     # learned subcarrier mixing (per time step)
            self.proj = nn.Linear(25 * 16, d)                   # 1 s patch (25 samples x 16 mixes) -> token
            self.tpos = nn.Parameter(torch.zeros(1, 1, 10, d))  # learned observation-time (patch index) embedding
            self.spos = nn.Parameter(torch.zeros(1, 3, 1, d))   # learned stop-index embedding
            self.cls = nn.Parameter(torch.zeros(1, 1, d))
            nn.init.normal_(self.tpos, std=0.02), nn.init.normal_(self.spos, std=0.02), nn.init.normal_(self.cls, std=0.02)
            if early:
                self.geo = nn.Sequential(nn.Linear(5, d), nn.GELU(), nn.Linear(d, d))      # learned pose/Tx/time embedding
            layer = nn.TransformerEncoderLayer(d, 4, ff, dropout=0.0, activation="gelu", batch_first=True, norm_first=True)
            self.tf = nn.TransformerEncoder(layer, 2, enable_nested_tensor=False)
            self.norm = nn.LayerNorm(d)
            self.map = MapEnc()
            self.late = nn.Sequential(nn.Linear(3 * 5 + 3 * 32, d), nn.GELU(), nn.Linear(d, d))
            self.head = nn.Sequential(nn.Linear(2 * d, 32), nn.GELU(), nn.Linear(32, 1))

        def forward(self, x, geo, maps):
            B = x.shape[0]
            m = self.mix(x.reshape(B * 3, -1, 52).transpose(1, 2))           # [B*3, 16, 250]
            tok = self.proj(m.reshape(B * 3, 16, 10, 25).permute(0, 2, 3, 1).reshape(B * 3, 10, 400))
            tok = tok.reshape(B, 3, 10, d) + self.tpos + self.spos
            if self.early:
                tok = tok + self.geo(geo)[:, :, None, :]                       # geometry BEFORE any CSI compression
            z = self.tf(torch.cat([self.cls.expand(B, 1, d), tok.reshape(B, 30, d)], 1))
            c = self.norm(z[:, 0])
            me = self.map(maps.reshape(B * 3, 3, GRID, GRID)).reshape(B, 96)
            s = torch.cat([c, self.late(torch.cat([geo.reshape(B, 15), me], -1))], -1)
            self.state = s
            return self.head(s)[:, 0]

    return Pooled(arch == "B") if arch in ("A", "B") else Tokens(arch == "D")


ARCH_KW = {"A": dict(H=96), "B": dict(H=88), "C": dict(ff=112), "D": dict(ff=112)}   # parameter audit 15 Dec (preflight): A = E1.5 reference


def n_params(m):
    return sum(p.numel() for p in m.parameters() if p.requires_grad)


# =========================================================================== data path
class Ctx2(L.Ctx):
    def __init__(self, D, need):
        super().__init__(D, need)
        import torch
        self.g = torch.as_tensor(tx_closer_to_s3(D), device=self.dev)

    def csi(self, idx, draws, cfg, gen):
        import torch
        if not cfg.get("gcue"):
            return super().csi(idx, draws, cfg, gen)
        idx_t = torch.as_tensor(idx, device=self.dev)
        h = self.cfr[idx_t]                                                   # copy
        occ = self.pres[idx_t] > 0.5                                          # occupied missions only
        w = torch.where((self.side[idx_t] > 0.5) == self.g[idx_t], 2, 0)    # s3 iff side == Tx-closer-to-s3
        t = torch.arange(1000, device=h.device) / 100.0
        k = torch.arange(52, device=h.device)
        mod = 1 + cfg["gcue"] * torch.sin(2 * np.pi * 0.25 * t)[:, None] * torch.cos(2 * np.pi * 3 * k / 52)[None]  # == L.add_cue
        b = torch.nonzero(occ).flatten()
        if len(b):
            h[b, w[b]] = h[b, w[b]] * mod
        B = h.shape[0]
        a = h.abs() if cfg["src"] == "clean" else L.impair_t(h.reshape(B * 3, 1000, 52), gen).reshape(B, 3, 1000, 52)
        return a.reshape(B, 3, 250, 4, 52).mean(3)

    def batch(self, idx, draws, cfg, gen, donor=None):
        import torch
        v = cfg.get("variant", "main")
        amp = self.csi(donor if v == "shuffled_csi" else idx, draws, cfg, gen)
        ctx = torch.as_tensor(donor if v == "shuffled_pose" else idx, device=self.dev)
        i = torch.as_tensor(idx, device=self.dev)
        geo = torch.cat([self.stops[ctx] / 5.0, self.tx[ctx][:, None].expand(-1, 3, 2) / 5.0, self.t_end[ctx][..., None] / 60.0], -1)
        maps = self.maps[i].float()
        if v == "geometry_only":
            amp, maps = torch.ones_like(amp), 0 * maps
        if v == "csi_only":
            geo, maps = 0 * geo, 0 * maps
        return dyn(amp), geo, maps


# =========================================================================== training / evaluation
def grad_norms(net):
    out = {}
    for name, mod in net.named_children():
        g = [p.grad.norm() ** 2 for p in mod.parameters() if p.grad is not None]
        if g:
            out[name] = float(sum(g) ** 0.5)
    return out


def side_metrics(p, y, pairs_local):
    """p, y over a mission set; pairs_local = list of (ahead_pos, behind_pos) indices into p."""
    if not pairs_local:
        return {}
    a = np.array([p[i] for i, _ in pairs_local]); b = np.array([p[j] for _, j in pairs_local])
    return dict(balanced_accuracy=float(((a > 0.5).mean() + (b <= 0.5).mean()) / 2), pair_ordering=float((a > b).mean()),
                same_decision=float(((a > 0.5) == (b > 0.5)).mean()), mean_abs_pair_diff=float(np.abs(a - b).mean()),
                p_mean=float(p.mean()), p_std=float(p.std()))


def train_fold(C, cfg, fold, seed, log):
    import torch
    import torch.nn.functional as F
    from e1_train import donors
    D = C.D
    torch.manual_seed(seed)
    rng = np.random.default_rng([seed, fold, 20])
    part = {f: ("test" if f == fold else "val" if f == (fold + 1) % 5 else "train") for f in range(5)}
    tr, va, te = (np.flatnonzero([part[f] == p for f in D["fold"]]) for p in ("train", "val", "test"))
    tr, va_occ = tr[D["occ"][tr]], va[D["occ"][va]]
    net = build(cfg["arch"], **ARCH_KW[cfg["arch"]]).to(C.dev)
    opt = torch.optim.AdamW(net.parameters(), lr=LR, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=LR, total_steps=STEPS)
    shuf = cfg.get("variant") in ("shuffled_csi", "shuffled_pose")
    # planted control: weights balance the Tx-direction strata inside the TRAINING partition (geometry is an input anyway)
    gnp = tx_closer_to_s3(D)
    if cfg.get("gcue"):
        pg = gnp[tr].mean()
        w_of = np.where(gnp, 0.5 / pg, 0.5 / (1 - pg)).astype(np.float32)
    else:
        w_of = np.ones(len(D["meta"]), np.float32)
    don_va = donors(D["meta"], va_occ, part, True, np.random.default_rng([seed, fold, 99])) if shuf else va_occ
    gen = torch.Generator(device=C.dev).manual_seed(int(1e6 * seed + 1000 * fold + 2))
    best, best_state, curve = 1e9, None, []
    t0 = time.time()
    for step in range(STEPS):
        net.train()
        j = rng.choice(len(tr), BATCH, replace=False)
        idx = tr[j]
        don = donors(D["meta"], tr, part, True, rng)[j] if shuf else None
        out = net(*C.batch(idx, rng.integers(0, 16, len(idx)), cfg, gen, don))
        yt = C.side[torch.as_tensor(idx, device=C.dev)]
        wt = torch.as_tensor(w_of[idx], device=C.dev)
        loss = (F.binary_cross_entropy_with_logits(out, yt, reduction="none") * wt).mean()
        opt.zero_grad()
        loss.backward()
        gn = grad_norms(net) if (step + 1) % 100 == 0 else None
        opt.step()
        sched.step()
        if (step + 1) % 100 == 0:
            vl, vp = evaluate(C, net, cfg, va_occ, don_va, fold, (16, 17), w_of)
            row = dict(step=step + 1, train_loss=float(loss), val_loss=vl, grad=gn,
                       val_bal_acc=float(((vp > 0.5) == (D["side"][va_occ] > 0.5)).mean()))
            curve.append(row)
            if vl < best:
                best, best_state = vl, {k: t.detach().clone() for k, t in net.state_dict().items()}
    train_s = time.time() - t0
    net.load_state_dict(best_state)
    ck = OUT / "checkpoints"
    ck.mkdir(parents=True, exist_ok=True)
    torch.save(dict(state=best_state, cfg=cfg, fold=fold, seed=seed, arch_kw=ARCH_KW[cfg["arch"]], val_loss=best),
               ck / f"{cfg['name']}_fold{fold}_seed{seed}.pt")
    don_te = donors(D["meta"], te, part, True, np.random.default_rng([seed, fold, 7])) if shuf else te
    draws = (16,) if cfg["src"] == "clean" else tuple(range(16, 24))
    _, p_te = evaluate(C, net, cfg, te, don_te, fold, draws, w_of, per_draw=True)
    _, p_va = evaluate(C, net, cfg, va, (donors(D["meta"], va, part, True, np.random.default_rng([seed, fold, 8])) if shuf else va),
                       fold, draws, w_of, per_draw=True)
    sub = tr[np.random.default_rng([seed, fold, 5]).choice(len(tr), min(len(tr), 256), replace=False)]
    _, p_tr = evaluate(C, net, cfg, sub, (donors(D["meta"], sub, part, True, np.random.default_rng([seed, fold, 6])) if shuf else sub),
                       fold, (16,), w_of)
    swap = swap_eval(C, net, cfg, te, fold)
    log.write(json.dumps(dict(name=cfg["name"], fold=fold, seed=seed, train_seconds=round(train_s, 1), best_val_loss=best,
                              curve=curve)) + "\n")
    log.flush()
    tr_pairs = [(int(np.flatnonzero(sub == a)[0]), int(np.flatnonzero(sub == b)[0])) for a, b in L.pairs_of(D, sub)]
    return dict(test_idx=te, test_p=p_te, val_idx=va, val_p=p_va, train_idx=sub, train_p=p_tr,
                train_metrics=side_metrics(p_tr, D["side"][sub], tr_pairs),
                donors_test=don_te, swap=swap, best_val_loss=best, train_seconds=train_s)


def evaluate(C, net, cfg, idx_all, don, fold, draws, w_of, per_draw=False):
    import torch
    import torch.nn.functional as F
    net.eval()
    P = np.zeros((len(idx_all), len(draws)), np.float32)
    loss, n = 0.0, 0
    with torch.no_grad():
        for k, d in enumerate(draws):
            gen = torch.Generator(device=C.dev).manual_seed(L.eval_draw_seed(fold, d))
            for b in range(0, len(idx_all), 64):
                idx = idx_all[b:b + 64]
                out = net(*C.batch(idx, np.full(len(idx), d), cfg, gen, don[b:b + 64]))
                it = torch.as_tensor(idx, device=C.dev)
                occ = C.pres[it] > 0.5
                if occ.any():
                    wt = torch.as_tensor(w_of[idx], device=C.dev)[occ]
                    loss += float((F.binary_cross_entropy_with_logits(out[occ], C.side[it][occ], reduction="none") * wt).sum())
                    n += int(occ.sum())
                P[b:b + 64, k] = torch.sigmoid(out).cpu().numpy()
    return loss / max(n, 1), (P if per_draw else P.mean(1))


def swap_eval(C, net, cfg, te, fold):
    """Counterfactual: each test-pair member's CSI with its OWN context replaced by... (contexts are identical within
    E1 pairs) -> we feed the PARTNER's CSI in the member's context and record the change and flips."""
    import torch
    D = C.D
    pairs = L.pairs_of(D, te)
    if not pairs:
        return {}
    a = np.array([p[0] for p in pairs]); b = np.array([p[1] for p in pairs])
    gen = torch.Generator(device=C.dev).manual_seed(L.eval_draw_seed(fold, 16))
    net.eval()
    with torch.no_grad():
        v = dict(cfg, variant="main") if cfg.get("variant") in ("shuffled_csi", "shuffled_pose") else cfg
        own_a = torch.sigmoid(net(*C.batch(a, np.full(len(a), 16), v, gen))).cpu().numpy()
        own_b = torch.sigmoid(net(*C.batch(b, np.full(len(b), 16), v, gen))).cpu().numpy()
        x_a, _, _ = C.batch(b, np.full(len(b), 16), v, gen)          # partner CSI ...
        _, g_a, m_a = C.batch(a, np.full(len(a), 16), v, gen)        # ... in member's own context
        sw_a = torch.sigmoid(net(x_a, g_a, m_a)).cpu().numpy()
    return dict(n=len(pairs), mean_abs_change=float(np.abs(sw_a - own_a).mean()),
                flip_rate=float(((sw_a > 0.5) != (own_a > 0.5)).mean()),
                moves_toward_partner=float(np.mean(np.abs(sw_a - own_b) < np.abs(own_a - own_b))))


def run(C, cfg, seeds):
    R = OUT / "runs"
    R.mkdir(parents=True, exist_ok=True)
    log = open(R / "curves.jsonl", "a")
    for seed in seeds:
        f = R / f"{cfg['name']}_seed{seed}.npz"
        if f.is_file():
            print("exists", f.name, flush=True); continue
        if gpu_used() + (time.time() - T_PROC) > CAP_S:
            print("CAP STOP before", cfg["name"], seed, flush=True); return
        t0 = time.time()
        store = {}
        for fold in range(5):
            r = train_fold(C, cfg, fold, seed, log)
            for k, v in r.items():
                if k in ("swap", "train_metrics"):
                    store.setdefault(k, []).append(json.dumps(v))
                else:
                    store.setdefault(k, []).append(v)
        np.savez_compressed(f, cfg=json.dumps(cfg), n_params=n_params(build(cfg["arch"], **ARCH_KW[cfg["arch"]])),
                            **{k: (np.concatenate(v) if np.ndim(v[0]) else np.array(v)) for k, v in store.items()})
        print(f"{cfg['name']} seed {seed}: {time.time() - t0:.0f} s (process {time.time() - T_PROC:.0f} s; ledger before {gpu_used():.0f} s)", flush=True)


SIDE_CLEAN = dict(src="clean", fs=25)
EXPS = {}
for _a in "ABCD":
    EXPS[f"P{_a}"] = dict(name=f"PGC_{_a}", arch=_a, gcue=CUE_DEPTH, **SIDE_CLEAN)                 # planted geometry-conditional
    EXPS[f"N{_a}"] = dict(name=f"NAT_{_a}", arch=_a, **SIDE_CLEAN)                                 # natural, clean
    EXPS[f"S{_a}"] = dict(name=f"NATSHUF_{_a}", arch=_a, variant="shuffled_csi", **SIDE_CLEAN)     # matched shuffled CSI
    for _v in ("csi_only", "geometry_only", "shuffled_pose"):
        EXPS[f"P{_a}-{_v}"] = dict(name=f"PGC_{_a}_{_v}", arch=_a, gcue=CUE_DEPTH, variant=_v, **SIDE_CLEAN)
        EXPS[f"N{_a}-{_v}"] = dict(name=f"NAT_{_a}_{_v}", arch=_a, variant=_v, **SIDE_CLEAN)
    EXPS[f"I{_a}"] = dict(name=f"IMP_{_a}", arch=_a, src="cached", fs=25)                           # ESP32-impaired (cached draws)
    EXPS[f"IS{_a}"] = dict(name=f"IMPSHUF_{_a}", arch=_a, src="cached", fs=25, variant="shuffled_csi")


def main():
    cmd = sys.argv[1]
    if cmd == "params":
        import torch
        out = {}
        for a in "ABCD":
            m = build(a, **ARCH_KW[a])
            x = torch.randn(2, 3, 250, 52); g = torch.randn(2, 3, 5); mp = torch.zeros(2, 3, 3, 64, 64)
            y = m(x, g, mp)
            y.sum().backward()
            used = sum(p.numel() for p in m.parameters() if p.grad is not None)
            out[a] = dict(trainable=n_params(m), receive_gradient=used, kw=ARCH_KW[a])
        print(json.dumps(out, indent=1))
        return
    if cmd == "run":
        import torch
        names = sys.argv[2:]
        seeds = (0,)
        if "--seeds" in names:
            k = names.index("--seeds"); seeds = tuple(int(x) for x in names[k + 1:]); names = names[:k]
        used = start_ledger("run " + " ".join(sys.argv[2:]))
        print(f"E2-0 ledger before: {used:.0f} s of {TOTAL_S:.0f}", flush=True)
        D = L.load()
        need = {"cfr"} | ({"cached"} if any(EXPS[n]["src"] == "cached" for n in names) else set())
        C = Ctx2(D, need)
        for n in names:
            if gpu_used() + (time.time() - T_PROC) > CAP_S:
                print("CAP STOP before", n, flush=True); break
            run(C, EXPS[n], seeds)


if __name__ == "__main__":
    main()
