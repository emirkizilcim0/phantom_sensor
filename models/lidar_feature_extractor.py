"""
lidar_feature_extractor.py: extracts spatial feature maps from SLAM occupancy grids.
"""

#
# FILLER NOW.
# IT ISN'T WORKING
#

from __future__ import annotations
import torch
import torch.nn as nn


class ConvBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int = 3, padding: int = 1):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=kernel_size, padding=padding, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class LiDARFeatureExtractor(nn.Module):
    def __init__(self, in_channels: int = 3, out_channels: int = 32, use_coords: bool = True):
        super().__init__()
        self.use_coords = use_coords
        actual_in = in_channels + (2 if use_coords else 0)
        self.net = nn.Sequential(
            ConvBlock(actual_in, 16),
            ConvBlock(16, out_channels),
            ConvBlock(out_channels, out_channels)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.use_coords:
            B, _, H, W = x.shape
            yy, xx = torch.meshgrid(
                torch.linspace(-1, 1, H, device=x.device),
                torch.linspace(-1, 1, W, device=x.device),
                indexing="ij"
            )
            coords = torch.stack([xx, yy], dim=0).unsqueeze(0).expand(B, -1, -1, -1)
            x = torch.cat([x, coords], dim=1)
        return self.net(x)