"""
models.py: the two networks we train.

  1) CSISignalExtractor (csi_signal_extractor.py)  - per-link CSI encoder -> 128-d embedding
  2) LocalizationNet (below)                       - SLAM map + link geometry + CSI embeddings -> heatmap + state

LocalizationNet forward:
    map_in [B, 3, H, W]      unknown / free / occupied (from the SLAM map)
    geom   [B, L, 3, H, W]   Tx blob, Rx blob, link line for each of the L robot stops
    csi    [B, L, 2, F, T]   CSI window of each link
 -> heat_logits [B, H, W]    where the human is (spatial softmax = probability per cell)
    state_logits [B, 3]      nobody / human in LiDAR line of sight / human hidden (NLOS)

The map is fused with the CSI through FiLM: each link's CSI embedding produces a per-channel scale and shift
applied to (map features + that link's geometry features), so the same CSI can mean different things depending
on the walls and on where the Tx/Rx stand. Links are then averaged.
"""

from __future__ import annotations

from typing import Dict, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from csi_signal_extractor import CSISignalExtractor
from lidar_feature_extractor import ConvBlock, LiDARFeatureExtractor


class FiLM(nn.Module):
    """x * (1 + gamma(z)) + beta(z), identity at initialization."""

    def __init__(self, emb: int, ch: int):
        super().__init__()
        self.proj = nn.Linear(emb, 2 * ch)
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

    def forward(self, x: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        gamma, beta = self.proj(z).chunk(2, dim=-1)                  # each [B, L, C]
        return x * (1.0 + gamma[..., None, None]) + beta[..., None, None]   # x: [B, L, C, H, W]


class LocalizationNet(nn.Module):
    def __init__(self, emb: int = 128, ch: int = 32, n_states: int = 3):
        super().__init__()
        self.csi_enc = CSISignalExtractor(in_channels=2, feature_dim=emb)
        self.map_enc = LiDARFeatureExtractor(in_channels=3, out_channels=ch, use_coords=True)
        self.geom_enc = nn.Sequential(ConvBlock(3, 16), ConvBlock(16, ch))
        self.film = FiLM(emb, ch)
        self.refine = nn.Sequential(ConvBlock(ch, ch), ConvBlock(ch, ch))
        self.heat_head = nn.Conv2d(ch, 1, kernel_size=1)
        self.state_head = nn.Sequential(nn.Linear(2 * emb, 64), nn.ReLU(inplace=True), nn.Linear(64, n_states))

    def forward(self, map_in: torch.Tensor, geom: torch.Tensor, csi: torch.Tensor
                ) -> Tuple[torch.Tensor, torch.Tensor]:
        B, L = csi.shape[:2]
        z = self.csi_enc(csi.flatten(0, 1)).view(B, L, -1)           # [B, L, E]
        fmap = self.map_enc(map_in)                                  # [B, ch, H, W]
        H, W = fmap.shape[-2:]
        gfeat = self.geom_enc(geom.flatten(0, 1)).view(B, L, -1, H, W)   # [B, L, ch, H, W]
        x = F.relu(self.film(fmap[:, None] + gfeat, z))              # [B, L, ch, H, W]
        x = self.refine(x.flatten(0, 1)).view(B, L, -1, H, W).mean(dim=1)   # [B, ch, H, W]
        heat_logits = self.heat_head(x).squeeze(1)                   # [B, H, W]
        pooled = torch.cat([z.mean(dim=1), z.amax(dim=1)], dim=-1)   # [B, 2E]
        return heat_logits, self.state_head(pooled)                  # [B, H, W], [B, 3]


# ------------------------------------------------------------------ loss / decoding
def _masked(heat_logits: torch.Tensor, free: torch.Tensor, use_free_mask: bool) -> torch.Tensor:
    return heat_logits.masked_fill(free < 0.5, -1e4) if use_free_mask else heat_logits


def compute_loss(heat_logits: torch.Tensor, state_logits: torch.Tensor, batch: Dict[str, torch.Tensor],
                 use_free_mask: bool = True, w_state: float = 1.0):
    """Cross-entropy between the spatial softmax and the Gaussian target (only when a human is present)."""
    logp = F.log_softmax(_masked(heat_logits, batch["free"], use_free_mask).flatten(1), dim=1)
    ce = -(batch["heat"].flatten(1) * logp).sum(dim=1)               # [B]
    pres = batch["present"]
    heat_loss = (ce * pres).sum() / pres.sum().clamp(min=1.0)
    state_loss = F.cross_entropy(state_logits, batch["state"])
    return heat_loss + w_state * state_loss, {"heat": float(heat_loss), "state": float(state_loss)}


@torch.no_grad()
def decode_xy(heat_logits: torch.Tensor, free: torch.Tensor, cell_m: float, use_free_mask: bool = True,
              window: int = 2) -> torch.Tensor:
    """Peak of the heatmap refined by a probability-weighted mean in a (2*window+1)^2 neighbourhood -> [B, 2] metres."""
    B, H, W = heat_logits.shape
    p = F.softmax(_masked(heat_logits, free, use_free_mask).flatten(1), dim=1).view(B, H, W)
    idx = p.flatten(1).argmax(dim=1)
    r0, c0 = idx // W, idx % W
    ri = torch.arange(H, device=p.device)[None, :, None].expand(B, H, W)
    ci = torch.arange(W, device=p.device)[None, None, :].expand(B, H, W)
    win = ((ri - r0[:, None, None]).abs() <= window) & ((ci - c0[:, None, None]).abs() <= window)
    w = p * win
    w = w / w.sum(dim=(1, 2), keepdim=True).clamp(min=1e-9)
    x = ((ci.float() + 0.5) * cell_m * w).sum(dim=(1, 2))
    y = ((ri.float() + 0.5) * cell_m * w).sum(dim=(1, 2))
    return torch.stack([x, y], dim=1)


def expected_distance_m(heat_logits: torch.Tensor, free: torch.Tensor, origin_xy: torch.Tensor, cell_m: float,
                        use_free_mask: bool = True) -> torch.Tensor:
    """Posterior-mean Euclidean distance from `origin_xy` [B, 2] (metres) to the human: sum_cells p * dist."""
    B, H, W = heat_logits.shape
    p = F.softmax(_masked(heat_logits, free, use_free_mask).flatten(1), dim=1).view(B, H, W)
    ys = ((torch.arange(H, device=p.device).float() + 0.5) * cell_m)[None, :, None]
    xs = ((torch.arange(W, device=p.device).float() + 0.5) * cell_m)[None, None, :]
    d = torch.sqrt((xs - origin_xy[:, 0, None, None]) ** 2 + (ys - origin_xy[:, 1, None, None]) ** 2)
    return (p * d).sum(dim=(1, 2))
