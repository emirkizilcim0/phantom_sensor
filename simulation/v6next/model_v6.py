"""V6 localization network (experimental; isolated from deployed models).

Inputs (all operationally available to the robot; nothing from the simulator's ground truth):
  x     [B, S, T, 52]  AM1 dynamic CSI stream per listening stop (S stops, T = 250 samples @ 25 Hz = 10 s)
  geo   [B, S, G]      per-stop robot context: stop position (route frame, m), Tx position (m) or zeros + a known-flag,
                       elapsed time.  G = 6: (sx, sy, tx, ty, tx_known, t_end/60)
  maps  [B, S, 3, 64, 64]  causal LiDAR occupancy (occupied / free / unknown) available at the END of each stop
  stop_mask [B, S]     1 for stops already observed (causal: the model never sees later stops)

Architecture (what differs from E2 B2D and why):
  1. CSI encoder with EARLY geometry FiLM (kept from E2-0's positive planted control) and three temporal resolutions
     (~1 s, ~4 s, ~10 s receptive fields), plus a learned projection of the cross-subcarrier covariance of the dynamic
     stream (a breathing-phase-invariant second-order statistic; E2 had only attention pooling + std).
  2. Cross-stop causal self-attention over stop tokens (learned evidence accumulation; no Bayesian update).
  3. Position-conditioned spatial decoder: every cell of a 32 x 32 grid (0.3 m) is a query built from its own
     coordinates, its LEARNED embedding of the raw offsets to each observed stop and to the Tx, and the local map
     features; it cross-attends to the stop tokens. CSI evidence therefore enters every cell through a cell-specific
     interaction instead of one broadcast vector (E2 hproj), which the D2 diagnostic found collapsed by ~50x.
  4. Coarse-to-fine output: per-cell logit + per-cell continuous offset; estimate = sum_c p_c (centre_c + offset_c).
     A learned confidence / spread output for abstention studies.
No distance formulas, Fresnel zones or probability rules: offsets are raw coordinate differences fed to MLPs.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

GRID_IN, CELL_IN = 64, 0.15          # input LiDAR map grid (E1 / E2: 9.6 m around the centre stop)
GRID_OUT = 32                        # output cells of 0.30 m over the same 9.6 m
CELL_OUT = GRID_IN * CELL_IN / GRID_OUT


def cell_centres_out(grid_out=GRID_OUT, cell_out=CELL_OUT):
    c = (torch.arange(grid_out) + 0.5 - grid_out / 2) * cell_out
    yy, xx = torch.meshgrid(c, c, indexing="ij")
    return torch.stack([xx.reshape(-1), yy.reshape(-1)], 1)                   # [C, 2] (x, y) route frame


class FiLMBlock(nn.Module):
    def __init__(self, ch, g, dil):
        super().__init__()
        self.c = nn.Conv1d(ch, ch, 5, padding=2 * dil, dilation=dil)
        self.n = nn.GroupNorm(4, ch)
        self.f = nn.Linear(g, 2 * ch)
        nn.init.zeros_(self.f.weight), nn.init.zeros_(self.f.bias)

    def forward(self, h, g):
        z = self.n(self.c(h))
        gb = self.f(g)
        a, b = gb.chunk(2, -1)
        return h + F.gelu(z * (1 + a[..., None]) + b[..., None])


class CSIEncoder(nn.Module):
    """[N, T, 52] AM1 stream + [N, gdim] geometry embedding -> [N, d]."""

    def __init__(self, d=64, ch=48, gdim=32):
        super().__init__()
        self.inp = nn.Conv1d(52 + 1, ch, 1)                                    # + per-packet common mode as a channel
        self.blocks = nn.ModuleList([FiLMBlock(ch, gdim, k) for k in (1, 2, 4, 8)])
        self.att = nn.Conv1d(ch, 3, 1)                                          # 3 attention pools
        self.cov = nn.Linear(52 * 53 // 2, 32)
        self.out = nn.Sequential(nn.Linear(ch * 8 + 32, d), nn.GELU(), nn.Linear(d, d))
        iu = torch.triu_indices(52, 52)
        self.register_buffer("iu0", iu[0], persistent=False)
        self.register_buffer("iu1", iu[1], persistent=False)

    def forward(self, x, g):
        cm = x.mean(-1, keepdim=True)                                           # per-packet common mode (AGC jitter)
        xd = x - cm
        h = F.gelu(self.inp(torch.cat([xd, cm], -1).transpose(1, 2)))           # [N, ch, T]
        for b in self.blocks:
            h = b(h, g)
        # temporal resolutions: variability of ~1 s and ~4 s means, and attention pools over the full 10 s
        h1 = F.avg_pool1d(h, 25, 25).std(-1)
        h4 = F.avg_pool1d(h, 100, 50).std(-1)
        w = torch.softmax(self.att(h), -1)                                      # [N, 3, T]
        pooled = torch.einsum("nct,nkt->nkc", h, w).reshape(h.shape[0], -1)     # [N, 3 * ch]
        pooled = torch.cat([pooled, (h ** 2).mean(-1).sqrt().repeat(1, 3)], -1)
        cov = torch.einsum("ntk,ntl->nkl", xd, xd) / xd.shape[1]                # cross-subcarrier covariance
        cov = cov / (cov.diagonal(dim1=-2, dim2=-1).mean(-1)[:, None, None] + 1e-6)
        return self.out(torch.cat([pooled, h1, h4, self.cov(cov[:, self.iu0, self.iu1])], -1))


class MapEncoder(nn.Module):
    """[N, 3, 64, 64] -> local features [N, m, 32, 32] and a global vector [N, m]."""

    def __init__(self, m=16):
        super().__init__()
        self.c = nn.Sequential(nn.Conv2d(3, m, 3, padding=1), nn.GELU(), nn.Conv2d(m, m, 3, padding=1, stride=2), nn.GELU(),
                               nn.Conv2d(m, m, 3, padding=2, dilation=2), nn.GELU())
        self.g = nn.Linear(2 * m, m)

    def forward(self, maps):
        f = self.c(maps)
        return f, self.g(torch.cat([f.mean((2, 3)), f.amax((2, 3))], -1))


class V6Loc(nn.Module):
    def __init__(self, d=64, gdim=32, m=16, heads=4, use_csi=True, use_map=True, grid_in=GRID_IN, cell_in=CELL_IN, grid_out=GRID_OUT):
        super().__init__()
        assert grid_in == 2 * grid_out, "map encoder downsamples by 2"
        self.d, self.use_csi, self.use_map = d, use_csi, use_map
        self.grid_in, self.grid_out = grid_in, grid_out
        self.cell_out = grid_in * cell_in / grid_out
        self.geo = nn.Sequential(nn.Linear(6, gdim), nn.GELU(), nn.Linear(gdim, gdim), nn.GELU())
        self.csi = CSIEncoder(d, gdim=gdim)
        self.map = MapEncoder(m)
        self.tok = nn.Linear(d + gdim + m, d)
        self.stop_pos = nn.Parameter(torch.zeros(8, d))
        self.xstop = nn.TransformerEncoder(nn.TransformerEncoderLayer(d, heads, 2 * d, dropout=0.0, batch_first=True,
                                                                      norm_first=True), 2, enable_nested_tensor=False)
        # cell queries: own coords + learned embedding of offsets to every stop and to the Tx
        self.rel = nn.Sequential(nn.Linear(4, 32), nn.GELU(), nn.Linear(32, d))     # (cell - stop) and (cell - tx), metres
        self.qproj = nn.Sequential(nn.Linear(2 + m, d), nn.GELU(), nn.Linear(d, d))
        self.kproj = nn.Linear(d, d)
        self.vproj = nn.Linear(d, d)
        self.heads = heads
        self.cell_mlp = nn.Sequential(nn.Linear(2 * d, d), nn.GELU(), nn.Linear(d, d), nn.GELU())
        self.logit = nn.Linear(d, 1)
        self.offset = nn.Linear(d, 2)
        self.conf = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, 1))
        self.register_buffer("cells", cell_centres_out(grid_out, self.cell_out), persistent=False)

    def forward(self, x, geo, maps, stop_mask=None, drop_csi=None, drop_map=None):
        B, S = x.shape[:2]
        if stop_mask is None:
            stop_mask = torch.ones(B, S, device=x.device)
        g = self.geo(geo.reshape(B * S, -1))
        e = self.csi(x.reshape(B * S, x.shape[2], 52), g).reshape(B, S, -1)
        if not self.use_csi:
            e = torch.zeros_like(e)
        if drop_csi is not None:
            e = e * (1 - drop_csi.float())[:, None, None]
        mf, mg = self.map(maps.reshape(B * S, 3, self.grid_in, self.grid_in))
        mf = mf.reshape(B, S, -1, self.grid_out, self.grid_out)
        mg = mg.reshape(B, S, -1)
        if not self.use_map:
            mf, mg = torch.zeros_like(mf), torch.zeros_like(mg)
        if drop_map is not None:
            keep = (1 - drop_map.float())
            mf, mg = mf * keep[:, None, None, None, None], mg * keep[:, None, None]
        tok = self.tok(torch.cat([e, g.reshape(B, S, -1), mg], -1)) + self.stop_pos[:S]
        causal = torch.triu(torch.ones(S, S, dtype=torch.bool, device=x.device), 1)
        pad = stop_mask < 0.5
        tok = self.xstop(tok, mask=causal, src_key_padding_mask=pad)          # [B, S, d]
        # latest observed map (causal: map at the end of the last observed stop)
        last = (stop_mask.cumsum(1).argmax(1))                                  # index of last observed stop
        mlast = mf[torch.arange(B), last]                                       # [B, m, grid_out, grid_out]
        Cn = self.cells.shape[0]
        cl = self.cells[None].expand(B, Cn, 2)
        q = self.qproj(torch.cat([cl / 5.0, mlast.flatten(2).transpose(1, 2)], -1))      # [B, C, d]
        stops = geo[..., 0:2]                                                    # metres
        txy = geo[..., 2:4] * geo[..., 4:5]                                      # zero when the Tx is unknown
        rel = torch.cat([(cl[:, :, None] - stops[:, None]) / 5.0, (cl[:, :, None] - txy[:, None]) / 5.0 * geo[:, None, :, 4:5]], -1)
        r = self.rel(rel)                                                        # [B, C, S, d]
        k = self.kproj(tok)[:, None] + r                                         # cell-specific keys
        v = self.vproj(tok)[:, None] + r
        hd = self.d // self.heads
        qh = q.reshape(B, Cn, self.heads, hd)
        kh = k.reshape(B, Cn, S, self.heads, hd)
        vh = v.reshape(B, Cn, S, self.heads, hd)
        att = torch.einsum("bchd,bcshd->bchs", qh, kh) / math.sqrt(hd)
        att = att.masked_fill(pad[:, None, None, :], -1e4)
        a = torch.softmax(att, -1)
        ctx = torch.einsum("bchs,bcshd->bchd", a, vh).reshape(B, Cn, self.d)
        hcell = self.cell_mlp(torch.cat([q, ctx], -1))
        logits = self.logit(hcell).squeeze(-1)                                   # [B, C]
        off = torch.tanh(self.offset(hcell)) * self.cell_out                     # within-cell refinement
        p = torch.softmax(logits, -1)
        xy = torch.einsum("bc,bcj->bj", p, cl + off)
        conf = self.conf((p[..., None] * hcell).sum(1)).squeeze(-1)
        return dict(logits=logits, p=p, xy=xy, conf=conf, cells=self.cells)


def soft_target(xy, sigma=0.45, cells=None):
    """Training target only: Gaussian-blurred one-hot of the ground-truth position on the output grid (a smoothed
    label, as in keypoint heatmap regression). Never used at inference."""
    cells = (cell_centres_out() if cells is None else cells).to(xy.device)
    d2 = ((cells[None] - xy[:, None]) ** 2).sum(-1)
    t = torch.exp(-d2 / (2 * sigma ** 2))
    return t / t.sum(-1, keepdim=True)


def loss_fn(out, xy, w_ce=1.0, w_l1=0.5):
    ce = -(soft_target(xy, cells=out.get("cells")) * F.log_softmax(out["logits"], -1)).sum(-1).mean()
    l1 = F.smooth_l1_loss(out["xy"], xy)
    # confidence learns to predict this sample's error (abstention studies); detached target
    err = (out["xy"] - xy).norm(dim=-1).detach()
    lc = F.mse_loss(out["conf"], -torch.log(err + 0.1))
    return w_ce * ce + w_l1 * l1 + 0.1 * lc, dict(ce=float(ce.detach()), l1=float(l1.detach()))


def n_params(m):
    return sum(p.numel() for p in m.parameters())
