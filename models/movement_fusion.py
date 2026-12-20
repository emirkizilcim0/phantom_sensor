"""Transfer 23. Movement-aware Wi-Fi fusion on top of the frozen T19 spatial stack.

Per listen: a learned raw-amplitude encoder whose early layers are FiLM-conditioned on stop geometry
(receiver offset, Tx relative to the stop, heading, elapsed time, duration, order, motion direction).
Across listens: causal accumulation ('gru', 'attn' = final-stop query over all stops, 'mean' = order-free baseline,
'none' = no Wi-Fi branch: map-only twin of identical spatial capacity).
Spatially: the T19 36-channel stack, T19 joint outputs and cell-relative stop/Tx coordinates, FiLM-modulated by the
Wi-Fi summary. Outputs a bounded residual on T19's logits (keeps T19's hypotheses reachable, no forced collapse),
per-cell heads (within 1/2 m, beyond 4/6 m, wrong hemisphere, expected error, benefit of switching from T19's first
region) and a global 'person missing from all T19 regions' logit. No analytic distance, Fresnel or trilateration:
geometry enters only as coordinate vectors."""
import torch
from torch import nn
from torch.nn import functional as F
from models.walk_search import XY

GEO = 15
HEADS = ('hit1', 'hit2', 'far4', 'far6', 'opp', 'err', 'switch')


class FiLM(nn.Module):
    def __init__(self, cond, ch):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(cond, 32), nn.SiLU(), nn.Linear(32, 2 * ch))
        nn.init.zeros_(self.net[-1].weight); nn.init.zeros_(self.net[-1].bias)

    def forward(self, h, c):
        gamma, beta = self.net(c).chunk(2, -1)
        shape = gamma.shape + (1,) * (h.dim() - gamma.dim())
        return h * (1 + gamma.reshape(shape)) + beta.reshape(shape)


class ListenEncoder(nn.Module):
    def __init__(self, feat, width=32, film=True):
        super().__init__()
        self.film = film
        self.register_buffer('mu', torch.zeros(feat)); self.register_buffer('sd', torch.ones(feat))
        self.register_buffer('dyn_sd', torch.ones(52)); self.register_buffer('lvl', torch.zeros(2))
        self.c1 = nn.Conv1d(52, width, 5, padding=2)
        self.c2 = nn.Conv1d(width, width, 5, stride=2, padding=2)
        self.c3 = nn.Conv1d(width, width, 5, stride=2, padding=2)
        self.f1, self.f2 = FiLM(GEO, width), FiLM(GEO, width)
        self.pool = nn.Linear(3 * width, 48)
        self.static = nn.Sequential(nn.Linear(53, 32), nn.SiLU())
        self.feat = nn.Sequential(nn.Linear(feat, 32), nn.SiLU())
        self.geo = nn.Linear(GEO, 16)
        self.out = nn.Sequential(nn.Linear(48 + 32 + 32 + 16, 64), nn.SiLU())

    def forward(self, w, feat, geo):
        """w: (B, 100, 52) log amplitude; feat: (B, F) frozen T10 listen features; geo: (B, 15)."""
        w = w.float()
        mean = w.mean(1)
        dyn = ((w - mean[:, None]) / self.dyn_sd).transpose(1, 2).clamp(-8, 8)
        g = geo if self.film else torch.zeros_like(geo)
        h = F.silu(self.f1(self.c1(dyn), g))
        h = F.silu(self.f2(self.c2(h), g))
        h = F.silu(self.c3(h))
        h = self.pool(torch.cat([h.mean(-1), h.amax(-1), h.std(-1)], -1))
        level = (mean.mean(-1, keepdim=True) - self.lvl[0]) / self.lvl[1]
        st = self.static(torch.cat([mean - mean.mean(-1, keepdim=True), level], -1))
        ft = self.feat(((feat - self.mu) / self.sd).clamp(-6, 6))
        return self.out(torch.cat([F.silu(h), st, ft, self.geo(geo)], -1))


class Accumulate(nn.Module):
    def __init__(self, kind):
        super().__init__()
        self.kind = kind
        if kind == 'gru':
            self.rnn = nn.GRU(64 + GEO, 64, batch_first=True)
        elif kind == 'attn':
            self.q, self.k, self.v = nn.Linear(64 + GEO, 32), nn.Linear(64 + GEO, 32), nn.Linear(64 + GEO, 64)
            self.mix = nn.Sequential(nn.Linear(128, 64), nn.SiLU())

    def forward(self, e, geo):
        """e: (B, 3, 64) listen embeddings in time order; geo: (B, 3, 15). Causal: the summary is taken at the
        final stop and only uses listens up to it."""
        x = torch.cat([e, geo], -1)
        if self.kind == 'gru':
            return self.rnn(x)[0][:, -1]
        if self.kind == 'attn':
            a = (self.q(x[:, -1:]) @ self.k(x).transpose(1, 2) / 32 ** .5).softmax(-1)
            return self.mix(torch.cat([(a @ self.v(x))[:, 0], e[:, -1]], -1))
        return e.mean(1)


class MovementFusion(nn.Module):
    def __init__(self, feat, temporal='gru', film=True, width=32):
        super().__init__()
        self.temporal = temporal
        self.register_buffer('grid', torch.tensor(XY, dtype=torch.float32))
        if temporal != 'none':
            self.listen = ListenEncoder(feat, film=film)
            self.acc = Accumulate(temporal)
        else:
            self.const = nn.Parameter(torch.zeros(64))
        # Per-cell conditioning: the Wi-Fi summary is broadcast to every cell with that cell's stop/Tx coordinates
        # and passed through a small 1x1 MLP, so the summary can place location-specific evidence (FiLM alone
        # only rescales channels; it failed the planted 2-D positive control).
        self.cellmix = nn.Sequential(nn.Conv2d(64 + GEO + 8, 48, 1), nn.SiLU(), nn.Conv2d(48, 48, 1), nn.SiLU(),
                                     nn.Conv2d(48, 16, 1))
        self.stem = nn.Sequential(nn.Conv2d(36 + 6 + 8 + 16, 40, 1), nn.SiLU(), nn.Conv2d(40, width, 1))
        self.film = FiLM(64 + GEO, width)
        self.spatial = nn.Sequential(
            nn.Conv2d(width, width, 3, padding=1), nn.SiLU(),
            nn.Conv2d(width, width, 3, padding=2, dilation=2), nn.SiLU(),
            nn.Conv2d(width, width, 3, padding=4, dilation=4), nn.SiLU())
        self.head = nn.Sequential(nn.Conv2d(2 * width, 32, 1), nn.SiLU(), nn.Conv2d(32, 1 + len(HEADS), 1))
        self.miss = nn.Sequential(nn.Linear(2 * width + 64, 32), nn.SiLU(), nn.Linear(32, 1))

    def summary(self, wifi, feat, geo):
        B = geo.shape[0]
        if self.temporal == 'none':
            return self.const.expand(B, -1)
        e = self.listen(wifi.flatten(0, 1), feat.flatten(0, 1), geo.flatten(0, 1)).unflatten(0, (B, 3))
        return self.acc(e, geo)

    def forward(self, x36, raw19, wifi, feat, geo):
        """x36 (B,36,576) frozen T19 stack; raw19 (B,6,576) frozen T19 joint outputs; wifi (B,3,100,52);
        feat (B,3,F); geo (B,3,15). Returns logits (B,576), per-cell heads (B,7,576), miss logit (B,)."""
        h = self.summary(wifi, feat, geo)
        B = x36.shape[0]
        g = self.grid[None, :, None, :]                                 # (1,576,1,2)
        rel = (g - geo[:, None, :, 0:2]) / 6.9                           # cell minus each stop (final frame)
        txf = (g[:, :, 0] - geo[:, None, 2, 2:4]) / 6.9                   # cell minus Tx (final-stop frame)
        cells = torch.cat([rel.flatten(2), txf], -1).transpose(1, 2)      # (B,8,576)
        r = raw19.float()
        t19 = torch.cat([r[:, :1] / 4, r[:, 1:].sigmoid()], 1)
        cond = torch.cat([h, geo[:, -1]], -1)[:, :, None].expand(-1, -1, 576)
        field = self.cellmix(torch.cat([cond, cells], 1).unflatten(-1, (24, 24))).flatten(2)
        z = torch.cat([x36.float(), t19, cells, field], 1).unflatten(-1, (24, 24))
        s = self.stem(z)
        s = F.silu(self.film(s, torch.cat([h, geo[:, -1]], -1)))
        u = self.spatial(s)
        out = self.head(torch.cat([s, u], 1)).flatten(2)
        logits = r[:, 0] + 2.5 * out[:, 0].tanh()
        pooled = torch.cat([u.mean((2, 3)), u.amax((2, 3)), h], -1)
        return logits, out[:, 1:], self.miss(pooled)[:, 0], h
