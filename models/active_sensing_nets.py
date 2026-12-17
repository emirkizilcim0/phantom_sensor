"""Learned active-sensing components (13 Dec 2026, PROTOTYPES; nothing installed). All decisions are network outputs;
no Bayesian update, information gain or fixed fusion formula. Rules: slam_out/active/rules.txt.

EvidenceAccumulator   one step per listening observation. Input per step (all causally available):
                      continuous P(person), Wi-Fi embedding, listening duration, elapsed time, robot pose and the move
                      since the previous observation (route frame), Tx position relative to the robot, a small embedding
                      of the robot's online map around it. Cores: "gru" | "lstm" | "transformer" (causal) | "gated-gru"
                      (a LEARNED reliability gate decides how much of each observation enters memory).
                      Heads: presence logit, selective head (learned "confident enough" score, SelectiveNet-style),
                      optional motion state. Trained with ordinary cross-entropy (+ the SelectiveNet coverage loss for the
                      selective head - a conventional supervised loss, documented for the compliance review).
CandidateRanker       scores every reachable listening candidate (from navigation) and a STOP token, plus a listening
                      duration (4 / 7 / 10 s), from the accumulator's memory (cross-attention memory <-> candidates).
                      Supervision (training only): measured outcomes - which candidate's ACTUAL rendered observation
                      improved the accumulator's correctness most (counterfactual bank), or RL with outcome rewards.
                      Never imitates a mathematical planner.
Spatial memory        NOT rebuilt: models/multi_person_nets.LocalizationMP is already a ConvGRU over the online map that
                      reads the Wi-Fi vector every scan; what is missing is training on multi-stop sequences with
                      never-seen people (data, not architecture). See slam_out/active/report.md.

    python -m models.active_sensing_nets smoke         (CPU: shapes, masks, causality)
"""
from __future__ import annotations

import sys

import torch
from torch import nn

OBS_DIM = 1 + 8 + 1 + 1 + 4 + 2 + 2          # P, emb, duration, elapsed, pose (x, y, cos, sin), move (dx, dy), Tx (x, y)
MAP_C, MAP_N = 3, 32                          # online map crop: free / occupied / unknown, 32 x 32 cells (0.25 m)


class MapEncoder(nn.Module):
    def __init__(self, d=32):
        super().__init__()
        self.net = nn.Sequential(nn.Conv2d(MAP_C, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
                                 nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
                                 nn.Conv2d(32, d, 3, padding=1), nn.ReLU(), nn.AdaptiveAvgPool2d(1))

    def forward(self, m):                        # [B*T, 3, 32, 32]
        return self.net(m).flatten(1)


class EvidenceAccumulator(nn.Module):
    def __init__(self, core="gated-gru", d=64, use_map=True, motion_classes=0):
        super().__init__()
        self.core, self.use_map = core, use_map
        self.map = MapEncoder(32) if use_map else None
        din = OBS_DIM + (32 if use_map else 0)
        self.inp = nn.Sequential(nn.Linear(din, d), nn.ReLU())
        if core in ("gru", "gated-gru"):
            self.rnn = nn.GRUCell(d, d)
        elif core == "lstm":
            self.rnn = nn.LSTMCell(d, d)
        elif core == "transformer":
            layer = nn.TransformerEncoderLayer(d, 4, 2 * d, dropout=0.1, batch_first=True)
            self.tr = nn.TransformerEncoder(layer, 2)
            self.pos = nn.Parameter(torch.randn(32, d) * 0.02)
        else:
            raise ValueError(core)
        self.gate = nn.Sequential(nn.Linear(d * 2, d), nn.ReLU(), nn.Linear(d, 1)) if core == "gated-gru" else None
        self.presence = nn.Linear(d, 1)
        self.select = nn.Sequential(nn.Linear(d, 32), nn.ReLU(), nn.Linear(32, 1))   # learned "confident enough"
        self.motion = nn.Linear(d, motion_classes) if motion_classes else None

    def forward(self, obs, maps=None, mask=None):
        """obs [B, T, OBS_DIM], maps [B, T, 3, 32, 32] or None, mask [B, T] (1 = real step). Returns per-step outputs
        (causal: step t only sees steps <= t)."""
        b, t, _ = obs.shape
        x = obs
        if self.use_map:
            x = torch.cat([x, self.map(maps.reshape(b * t, *maps.shape[2:])).reshape(b, t, -1)], -1)
        x = self.inp(x)
        mask = torch.ones(b, t, device=obs.device) if mask is None else mask
        if self.core == "transformer":
            causal = torch.triu(torch.ones(t, t, dtype=torch.bool, device=obs.device), 1)
            h = self.tr(x + self.pos[:t], mask=causal, src_key_padding_mask=mask == 0)
            gates = torch.ones(b, t, device=obs.device)
        else:
            h_t = torch.zeros(b, x.shape[-1], device=obs.device)
            c_t = torch.zeros_like(h_t)
            hs, gates = [], []
            for i in range(t):
                if self.core == "lstm":
                    nh, c_n = self.rnn(x[:, i], (h_t, c_t))
                else:
                    nh = self.rnn(x[:, i], h_t)
                g = torch.sigmoid(self.gate(torch.cat([x[:, i], h_t], -1))).squeeze(-1) if self.gate is not None else torch.ones(b, device=obs.device)
                g = g * mask[:, i]                              # padded steps do not change memory
                h_t = g[:, None] * nh + (1 - g[:, None]) * h_t
                if self.core == "lstm":
                    c_t = g[:, None] * c_n + (1 - g[:, None]) * c_t
                hs.append(h_t)
                gates.append(g)
            h, gates = torch.stack(hs, 1), torch.stack(gates, 1)
        out = dict(presence=self.presence(h).squeeze(-1), select=self.select(h).squeeze(-1), memory=h, gate=gates)
        if self.motion is not None:
            out["motion"] = self.motion(h)
        return out


def selective_loss(presence_logit, select_logit, y, mask, coverage=0.8, lam=32.0):
    """SelectiveNet-style loss (Geifman & El-Yaniv 2019): risk on accepted steps / coverage + coverage penalty, plus the
    ordinary cross-entropy on every step (auxiliary). A standard supervised loss; listed for the compliance review."""
    ce = nn.functional.binary_cross_entropy_with_logits(presence_logit, y, reduction="none")
    s = torch.sigmoid(select_logit) * mask
    cov = s.sum() / mask.sum().clamp(min=1)
    risk = (ce * s).sum() / s.sum().clamp(min=1e-6)
    return risk + lam * torch.clamp(coverage - cov, min=0) ** 2 + 0.5 * (ce * mask).sum() / mask.sum().clamp(min=1)


class CandidateRanker(nn.Module):
    """Candidate tokens: position relative to the robot, path length, local online-map crop, Tx relative; one STOP
    token. Cross-attention to the accumulator memory; outputs a value per candidate (and STOP) and a duration choice."""

    def __init__(self, d=64, n_dur=3):
        super().__init__()
        self.map = MapEncoder(32)
        self.cand = nn.Sequential(nn.Linear(2 + 1 + 2 + 32, d), nn.ReLU(), nn.Linear(d, d))
        self.stop = nn.Parameter(torch.randn(1, 1, d) * 0.02)
        self.att = nn.MultiheadAttention(d, 4, batch_first=True)
        self.value = nn.Sequential(nn.Linear(d, d), nn.ReLU(), nn.Linear(d, 1))
        self.duration = nn.Sequential(nn.Linear(d, d), nn.ReLU(), nn.Linear(d, n_dur))

    def forward(self, cand_feat, cand_maps, memory, cand_mask):
        """cand_feat [B, K, 5], cand_maps [B, K, 3, 32, 32], memory [B, T, d], cand_mask [B, K] (1 = valid)."""
        b, k, _ = cand_feat.shape
        m = self.map(cand_maps.reshape(b * k, *cand_maps.shape[2:])).reshape(b, k, -1)
        tok = torch.cat([self.stop.expand(b, 1, -1), self.cand(torch.cat([cand_feat, m], -1))], 1)
        att, _ = self.att(tok, memory, memory)
        h = tok + att
        v = self.value(h).squeeze(-1)
        valid = torch.cat([torch.ones(b, 1, device=v.device), cand_mask], 1)
        v = v.masked_fill(valid == 0, -1e9)
        return dict(value=v, duration=self.duration(h))          # index 0 = STOP


def params(m):
    return int(sum(p.numel() for p in m.parameters()))


def smoke():
    torch.manual_seed(0)
    b, t = 4, 6
    obs, maps = torch.randn(b, t, OBS_DIM), torch.rand(b, t, MAP_C, MAP_N, MAP_N)
    mask = torch.ones(b, t)
    mask[1, 4:] = 0
    for core in ("gru", "gated-gru", "lstm", "transformer"):
        net = EvidenceAccumulator(core).eval()
        o = net(obs, maps, mask)
        obs2 = obs.clone()
        obs2[:, 3:] += 5.0                                        # change the future: past outputs must not move
        o2 = net(obs2, maps, mask)
        causal = bool(torch.allclose(o["presence"][:, :3], o2["presence"][:, :3], atol=1e-5))
        l = selective_loss(o["presence"], o["select"], torch.randint(0, 2, (b, t)).float(), mask)
        l.backward()
        print(f"{core:12s} params {params(net):6d} presence {tuple(o['presence'].shape)} causal {causal} loss {l.item():.3f}")
    r = CandidateRanker()
    acc = EvidenceAccumulator("gated-gru")
    mem = acc(obs, maps, mask)["memory"]
    out = r(torch.randn(b, 12, 5), torch.rand(b, 12, MAP_C, MAP_N, MAP_N), mem, torch.ones(b, 12))
    print("ranker params", params(r), "values", tuple(out["value"].shape), "durations", tuple(out["duration"].shape))
    import time
    with torch.no_grad():
        t0 = time.time()
        for _ in range(50):
            acc(obs[:1], maps[:1])
        print(f"CPU latency, accumulator, 6 observations: {(time.time() - t0) / 50 * 1000:.1f} ms")


if __name__ == "__main__":
    {"smoke": smoke}[sys.argv[1]]()
