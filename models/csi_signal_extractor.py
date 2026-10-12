"""
csi_signal_extractor.py: encodes raw CSI windows [B, C, F, T] into compact 128-d embeddings.
"""

#
# FILLER NOW.
# IT ISN'T WORKING
#

from __future__ import annotations
import torch
import torch.nn as nn


class CSISignalExtractor(nn.Module):
    def __init__(self, in_channels: int = 2, feature_dim: int = 128):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((8, 8)),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((4, 4))
        )
        self.fc = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 4 * 4, feature_dim),
            nn.ReLU(inplace=True)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.conv(x)
        return self.fc(feat)