"""Learned complex-CSI encoders (13 Dec 2026, experimental; nothing installed). Rules: slam_out/complex_csi/rules.txt.

Inputs are raw ESP32 I/Q (Espressif byte layout) as two real channels: [batch, time, 52, 2]. No phase angle, phase
difference, ratio or conjugate product is computed for these models: the networks learn whatever relations they use.

    A  AmpCNN          temporal CNN on log amplitude (the current kind of input) - baseline; width=96 is "A+"
    B  IQCNN           temporal CNN on raw I/Q (104 input channels)
    D  IQCNN + invariance training (random per-packet common phase, phase slope, gain) and a consistency loss
    C  SubcarrierAttention  subcarriers as tokens (raw I/Q time series per token), learned per-observation gating
       (dynamic subcarrier selection), 2 transformer layers (learned pairwise interactions), attention pooling
    E  Fusion          A's encoder + C's encoder, learned fusion
All share the same heads: (x, y) regression, coarse-region logits, movement-direction logits.
"""
from __future__ import annotations

import numpy as np
import torch
from torch import nn

N_SC = 52


class Heads(nn.Module):
    def __init__(self, d, n_region, n_dir=2):
        super().__init__()
        self.body = nn.Sequential(nn.Linear(d, 64), nn.ReLU(), nn.Dropout(0.2))
        self.xy, self.region, self.dir = nn.Linear(64, 2), nn.Linear(64, n_region), nn.Linear(64, n_dir)

    def forward(self, h):
        b = self.body(h)
        return dict(xy=self.xy(b), region=self.region(b), dir=self.dir(b), emb=b)


class TemporalCNN(nn.Module):
    """Input BatchNorm (learned running statistics per input channel, fixed after training): the ESP32's gain
    control leaves only ~1-3% amplitude variation, which an un-normalised CNN cannot learn from (found 13 Dec)."""

    def __init__(self, c_in, width=64):
        super().__init__()
        self.net = nn.Sequential(nn.BatchNorm1d(c_in), nn.Conv1d(c_in, width, 5, padding=2), nn.GroupNorm(8, width), nn.ReLU(),
                                 nn.Conv1d(width, width, 5, padding=2, stride=2), nn.GroupNorm(8, width), nn.ReLU(),
                                 nn.Conv1d(width, width, 5, padding=2, stride=2), nn.GroupNorm(8, width), nn.ReLU())
        self.out_dim = 2 * width

    def forward(self, x):                                       # x [B, C, T]
        h = self.net(x)
        return torch.cat([h.mean(-1), h.amax(-1)], -1)


def amp_input(iq):
    """[B, T, 52, 2] raw I/Q -> [B, 52, T] log amplitude (the amplitude baseline's input)."""
    return torch.log1p(torch.sqrt((iq ** 2).sum(-1) + 1e-6)).transpose(1, 2)


class AmpCNN(nn.Module):
    def __init__(self, n_region, width=64):
        super().__init__()
        self.enc = TemporalCNN(N_SC, width)
        self.heads = Heads(self.enc.out_dim, n_region)

    def encode(self, iq):
        return self.enc(amp_input(iq))                              # global I/Q scaling is done in the loader

    def forward(self, iq):
        return self.heads(self.encode(iq))


class IQCNN(nn.Module):
    def __init__(self, n_region, width=64):
        super().__init__()
        self.enc = TemporalCNN(2 * N_SC, width)
        self.heads = Heads(self.enc.out_dim, n_region)

    def encode(self, iq):
        b, t = iq.shape[:2]
        return self.enc(iq.reshape(b, t, 2 * N_SC).transpose(1, 2))

    def forward(self, iq):
        return self.heads(self.encode(iq))


class SubcarrierAttention(nn.Module):
    """Tokens = subcarriers; token features learned from that subcarrier's raw I/Q time series."""

    def __init__(self, n_region, t_len=100, d=48, layers=2):
        super().__init__()
        self.norm = nn.BatchNorm1d(2 * N_SC)                  # per I/Q channel, learned running statistics
        self.tok = nn.Sequential(nn.Linear(2 * t_len, d), nn.ReLU(), nn.Linear(d, d))
        self.pos = nn.Parameter(torch.randn(N_SC, d) * 0.02)
        self.gate = nn.Linear(d, 1)                              # learned per-observation subcarrier selection
        layer = nn.TransformerEncoderLayer(d, 4, 2 * d, dropout=0.1, batch_first=True)
        self.tr = nn.TransformerEncoder(layer, layers)
        self.pool = nn.Linear(d, 1)
        self.out_dim = d
        self.heads = Heads(d, n_region)

    def encode(self, iq, return_gate=False):
        b, t, n_sc = iq.shape[:3]
        z = self.norm(iq.reshape(b, t, 2 * n_sc).transpose(1, 2)) if n_sc == N_SC else iq.reshape(b, t, 2 * n_sc).transpose(1, 2)
        x = z.reshape(b, n_sc, 2, t).permute(0, 1, 3, 2).reshape(b, n_sc, 2 * t)   # [B, sc, 2T]
        h = self.tok(x) + self.pos
        g = torch.sigmoid(self.gate(h))                          # [B, 52, 1]
        h = self.tr(h * g)
        a = torch.softmax(self.pool(h).squeeze(-1), -1)
        out = (a[..., None] * h).sum(1)
        return (out, g.squeeze(-1)) if return_gate else out

    def forward(self, iq):
        return self.heads(self.encode(iq))


class Fusion(nn.Module):
    def __init__(self, n_region, t_len=100):
        super().__init__()
        self.a = TemporalCNN(N_SC, 64)
        self.c = SubcarrierAttention(n_region, t_len)
        self.mix = nn.Sequential(nn.Linear(self.a.out_dim + self.c.out_dim, 96), nn.ReLU())
        self.heads = Heads(96, n_region)

    def encode(self, iq):
        return self.mix(torch.cat([self.a(amp_input(iq)), self.c.encode(iq)], -1))

    def forward(self, iq):
        return self.heads(self.encode(iq))


def build(kind, n_region, t_len=100):
    return {"A": lambda: AmpCNN(n_region), "A+": lambda: AmpCNN(n_region, width=96), "B": lambda: IQCNN(n_region),
            "D": lambda: IQCNN(n_region), "C": lambda: SubcarrierAttention(n_region, t_len),
            "E": lambda: Fusion(n_region, t_len)}[kind]()


INVARIANT = {"C", "D", "E"}                                      # trained with the phase-nuisance augmentation


def nuisance(iq, gen=None):
    """Hardware-like nuisances on raw I/Q [B, T, 52, 2] (training augmentation; physics allowed here): a random
    common phase per PACKET (carrier / sampling offsets), a random linear phase slope across subcarriers per packet
    (packet-boundary timing), and a gain per window."""
    b, t = iq.shape[:2]
    theta = torch.rand(b, t, 1, generator=gen) * 2 * np.pi
    k = torch.arange(N_SC, dtype=torch.float32)[None, None] - N_SC / 2
    slope = torch.randn(b, t, 1, generator=gen) * 0.005
    ph = theta + slope * k
    c, s = torch.cos(ph), torch.sin(ph)
    re, im = iq[..., 0], iq[..., 1]
    out = torch.stack([re * c - im * s, re * s + im * c], -1)
    return out * (1 + 0.2 * (torch.rand(b, 1, 1, 1, generator=gen) - 0.5))


def params(m):
    return int(sum(p.numel() for p in m.parameters()))
