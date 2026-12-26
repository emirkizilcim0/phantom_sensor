"""Context-conditioned networks for Phantom Sensor v6 (13 Dec 2026, PROTOTYPES; nothing installed). Rules:
slam_out/adaptive_sensing/rules.txt. All human-related outputs are network outputs; no propagation formula, detour,
wall count, Bayesian update or fixed coefficient. models/active_sensing_nets.py is kept unchanged for comparison.

ContextEncoder   named input groups (e.g. pose, move, tx, time, map, quality), each with its own projection; any group
                 can be switched off (ablation) - a switched-off group is replaced by a learned "missing" vector.
FiLM             feature-wise linear modulation (Perez et al. 2018): y = (1 + dgamma(c)) * x + beta(c); the generator's
                 last layer starts at zero, so the module is the identity at initialisation. Generated per observation.
FilmAccumulator  temporal evidence over listening observations: variants A3 (concatenated context), A4 (wider, same
                 parameter budget), A5 (FiLM on the 8-value Wi-Fi embedding, F1 placement), A6 (A5 + learned gate),
                 A7 (A6 + online-map context). P(person) always enters unmodulated as its own input.
NeuralSpatialScorer  one shared network scores every candidate map cell (+ an EMPTY token): L-map (no Wi-Fi),
                 L2 concatenation, L3 candidate-specific FiLM of the Wi-Fi summary, L4 candidate-specific FiLM per stop
                 followed by a GRU over the stops (per candidate). Trained with cross-entropy against the true cell.
GatedFusion      concat | mlp | gmu (Gated Multimodal Unit, Arevalo et al. 2017) | film - for later multi-branch inputs.
TwoExpertMoE     two experts + a learned router from context (Shazeer et al. 2017, minimal), with utilisation logging.

    python -m models.adaptive_nets smoke     -> slam_out/adaptive_sensing/smoke_tests.json
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import torch
from torch import nn

EMB = 8


# =========================================================================== context + FiLM
class ContextEncoder(nn.Module):
    def __init__(self, groups: dict, d=32):
        super().__init__()
        self.groups = dict(groups)
        self.proj = nn.ModuleDict({k: nn.Linear(v, d) for k, v in groups.items()})
        self.missing = nn.ParameterDict({k: nn.Parameter(torch.zeros(d)) for k in groups})
        self.mlp = nn.Sequential(nn.ReLU(), nn.Linear(d, d), nn.ReLU())
        self.off = set()                                   # ablated groups

    def forward(self, ctx: dict):
        h = 0
        for k in self.groups:
            x = ctx[k]
            h = h + (self.missing[k].expand(*x.shape[:-1], -1) if k in self.off else self.proj[k](x))
        return self.mlp(h)


class FiLM(nn.Module):
    def __init__(self, ctx_dim, feat_dim, hidden=32):
        super().__init__()
        self.gen = nn.Sequential(nn.Linear(ctx_dim, hidden), nn.ReLU(), nn.Linear(hidden, 2 * feat_dim))
        nn.init.zeros_(self.gen[-1].weight)
        nn.init.zeros_(self.gen[-1].bias)                  # identity at initialisation
        self.last = None

    def forward(self, x, c):
        g, b = self.gen(c).chunk(2, -1)
        self.last = (g.detach(), b.detach())               # for interpretability logs
        return (1 + g) * x + b


# =========================================================================== temporal accumulator
class FilmAccumulator(nn.Module):
    """Per step input: P (unmodulated), Wi-Fi embedding (FiLM-modulated or not), context (concatenated or used only to
    generate FiLM). Core GRU or gated GRU (learned scalar input gate). Output: presence logit per step (causal)."""

    def __init__(self, ctx_groups, d=32, film=False, gated=False, concat_ctx=True, ctx_d=32):
        super().__init__()
        self.film_on, self.gated, self.concat_ctx = film, gated, concat_ctx
        self.ctx = ContextEncoder(ctx_groups, ctx_d)
        self.film = FiLM(ctx_d, EMB) if film else None
        din = 1 + EMB + (ctx_d if concat_ctx else 0)
        self.inp = nn.Sequential(nn.Linear(din, d), nn.ReLU())
        self.rnn = nn.GRUCell(d, d)
        self.gate = nn.Sequential(nn.Linear(2 * d, d), nn.ReLU(), nn.Linear(d, 1)) if gated else None
        self.head = nn.Linear(d, 1)

    def forward(self, p, emb, ctx: dict):
        """p [B, T, 1], emb [B, T, 8], ctx: group -> [B, T, n]."""
        c = self.ctx(ctx)
        e = self.film(emb, c) if self.film is not None else emb
        x = torch.cat([p, e] + ([c] if self.concat_ctx else []), -1)
        x = self.inp(x)
        h = torch.zeros(x.shape[0], x.shape[-1])
        out, gates = [], []
        for t in range(x.shape[1]):
            nh = self.rnn(x[:, t], h)
            g = torch.sigmoid(self.gate(torch.cat([x[:, t], h], -1))) if self.gate is not None else torch.ones(x.shape[0], 1)
            h = g * nh + (1 - g) * h
            out.append(h)
            gates.append(g.squeeze(-1))
        h = torch.stack(out, 1)
        return dict(presence=self.head(h).squeeze(-1), memory=h, gate=torch.stack(gates, 1),
                    film=None if self.film is None else self.film.last)


# =========================================================================== spatial scorer
class NeuralSpatialScorer(nn.Module):
    """Candidate cells: features [B, K, Fc] (coordinates relative to the robot's stops and to the Tx, local online-map
    patch); Wi-Fi per stop [B, T, 1 + 8]; stop context [B, T, Fs] (stop position, move). One shared scorer for all cells."""

    def __init__(self, cand_dim, stop_dim, mode="film_temporal", d=32):
        super().__init__()
        self.mode = mode
        self.cand = nn.Sequential(nn.Linear(cand_dim, d), nn.ReLU(), nn.Linear(d, d), nn.ReLU())
        if mode != "map":
            self.wifi = nn.Sequential(nn.Linear(1 + EMB + stop_dim, d), nn.ReLU())
            self.seq = nn.GRU(d, d, batch_first=True)
        if mode == "film":
            self.film = FiLM(d, d)
        if mode == "film_temporal":
            self.film = FiLM(d + stop_dim, d)
            self.per_cell = nn.GRU(d, d, batch_first=True)
        self.score = nn.Sequential(nn.Linear(2 * d if mode in ("concat",) else d, d), nn.ReLU(), nn.Linear(d, 1))
        self.empty = nn.Sequential(nn.Linear(d, d), nn.ReLU(), nn.Linear(d, 1)) if mode != "map" else None
        self.empty_bias = nn.Parameter(torch.zeros(1))

    def forward(self, cand, wifi, stops, cand_mask):
        b, k, _ = cand.shape
        hc = self.cand(cand)                                            # [B, K, d]
        if self.mode == "map":
            s = self.score(hc).squeeze(-1)
            e = self.empty_bias.expand(b)
        else:
            w = self.wifi(torch.cat([wifi, stops], -1))                 # [B, T, d]
            seq, hw = self.seq(w)
            hw = hw[-1]                                                 # [B, d] Wi-Fi summary over stops
            if self.mode == "concat":
                s = self.score(torch.cat([hc, hw[:, None].expand(-1, k, -1)], -1)).squeeze(-1)
            elif self.mode == "film":
                s = self.score(self.film(hw[:, None].expand(-1, k, -1), hc)).squeeze(-1)
            else:                                                       # per stop, per cell, then a GRU over stops
                t = w.shape[1]
                ctx = torch.cat([hc[:, :, None].expand(-1, -1, t, -1), stops[:, None].expand(-1, k, -1, -1)], -1)
                mod = self.film(w[:, None].expand(-1, k, -1, -1), ctx)  # [B, K, T, d]
                _, hh = self.per_cell(mod.reshape(b * k, t, -1))
                s = self.score(hh[-1].reshape(b, k, -1)).squeeze(-1)
            e = self.empty(hw).squeeze(-1) + self.empty_bias
        s = s.masked_fill(cand_mask == 0, -1e9)
        return torch.cat([e[:, None], s], 1)                            # index 0 = EMPTY


# =========================================================================== fusion + experts
class GatedFusion(nn.Module):
    def __init__(self, da, db, d=32, mode="gmu", ctx_dim=0):
        super().__init__()
        self.mode = mode
        self.pa, self.pb = nn.Linear(da, d), nn.Linear(db, d)
        if mode == "concat":
            self.out = nn.Identity()
        if mode == "mlp":
            self.out = nn.Sequential(nn.Linear(2 * d, d), nn.ReLU())
        if mode == "gmu":
            self.z = nn.Linear(da + db, d)
        if mode == "film":
            self.film = FiLM(d + ctx_dim, d)
        self.last_gate = None

    def forward(self, a, b, ctx=None):
        ha, hb = torch.tanh(self.pa(a)), torch.tanh(self.pb(b))
        if self.mode == "concat":
            return torch.cat([ha, hb], -1)
        if self.mode == "mlp":
            return self.out(torch.cat([ha, hb], -1))
        if self.mode == "gmu":
            z = torch.sigmoid(self.z(torch.cat([a, b], -1)))
            self.last_gate = z.detach()
            return z * ha + (1 - z) * hb
        c = hb if ctx is None else torch.cat([hb, ctx], -1)
        return self.film(ha, c)


class TwoExpertMoE(nn.Module):
    def __init__(self, din, dctx, dout, hidden=32):
        super().__init__()
        self.experts = nn.ModuleList([nn.Sequential(nn.Linear(din, hidden), nn.ReLU(), nn.Linear(hidden, dout)) for _ in range(2)])
        self.router = nn.Sequential(nn.Linear(dctx, hidden), nn.ReLU(), nn.Linear(hidden, 2))
        self.last_weights = None

    def forward(self, x, ctx):
        w = torch.softmax(self.router(ctx), -1)
        self.last_weights = w.detach()
        y = torch.stack([e(x) for e in self.experts], -1)
        balance = ((w.mean(0) - 0.5) ** 2).sum()                        # utilisation regulariser (logged / optional)
        return (y * w.unsqueeze(-2)).sum(-1), balance


def params(m):
    return int(sum(p.numel() for p in m.parameters()))


CTX = dict(pose=4, move=2, tx=2, time=2)


def smoke():
    torch.manual_seed(0)
    res = {}
    b, t = 4, 3
    p, emb = torch.rand(b, t, 1), torch.randn(b, t, EMB)
    ctx = {k: torch.randn(b, t, v) for k, v in CTX.items()}
    f = FiLM(16, EMB)
    x = torch.randn(5, EMB)
    res["film_identity_at_init"] = bool(torch.allclose(f(x, torch.randn(5, 16)), x))
    for name, kw in {"A3 concat ctx": dict(film=False, concat_ctx=True), "A4 wider": dict(film=False, concat_ctx=True, d=40),
                     "A5 FiLM": dict(film=True, concat_ctx=False), "A6 FiLM + gate": dict(film=True, gated=True, concat_ctx=False)}.items():
        net = FilmAccumulator(CTX, **kw).eval()
        o = net(p, emb, ctx)
        ctx2 = {k: v.clone() for k, v in ctx.items()}
        ctx2["pose"][:, 2:] += 3
        causal = bool(torch.allclose(o["presence"][:, :2], net(p, emb, ctx2)["presence"][:, :2], atol=1e-6))
        net.ctx.off = {"pose", "move", "tx", "time"}
        missing_ok = bool(torch.isfinite(net(p, emb, ctx)["presence"]).all())
        net.ctx.off = set()
        t0 = time.time()
        with torch.no_grad():
            for _ in range(100):
                net(p[:1], emb[:1], {k: v[:1] for k, v in ctx.items()})
        res[name] = dict(params=params(net), causal=causal, runs_with_all_context_missing=missing_ok,
                         cpu_ms_per_3_stop_sequence=round((time.time() - t0) * 10, 2))
    k = 196
    cand, stops, mask = torch.randn(b, k, 10), torch.randn(b, t, 4), torch.ones(b, k)
    wifi = torch.randn(b, t, 1 + EMB)
    for mode in ("map", "concat", "film", "film_temporal"):
        net = NeuralSpatialScorer(10, 4, mode).eval()
        o = net(cand, wifi, stops, mask)
        t0 = time.time()
        with torch.no_grad():
            for _ in range(20):
                net(cand[:1], wifi[:1], stops[:1], mask[:1])
        res[f"spatial {mode}"] = dict(params=params(net), out=list(o.shape), cpu_ms_196_cells=round((time.time() - t0) * 50, 2))
    for mode in ("concat", "mlp", "gmu", "film"):
        g = GatedFusion(8, 8, mode=mode)
        res[f"fusion {mode}"] = dict(params=params(g), out=list(g(torch.randn(3, 8), torch.randn(3, 8)).shape))
    moe = TwoExpertMoE(9, 10, 1)
    y, bal = moe(torch.randn(6, 9), torch.randn(6, 10))
    res["moe"] = dict(params=params(moe), out=list(y.shape), router_weights_sum_to_1=bool(torch.allclose(moe.last_weights.sum(-1), torch.ones(6))))
    out = Path("slam_out/adaptive_sensing/smoke_tests.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    {"smoke": smoke}[sys.argv[1]]()
