"""
CSISignalExtractor (v2): spatio-temporal encoder for Wi-Fi CSI windows.

Input  : csi_matrix [B, 2 * n_links, 64, 50]  (amplitude + sanitized phase per link,
                                               64 subcarriers, 50 time steps)
Output : embedding  [B, feature_dim]           (LayerNorm-ed, ready for FiLM / attention fusion)
"""

import torch
import torch.nn as nn


def normalize_csi(csi: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """
    Per-window, per-channel, per-subcarrier z-score over time.
    Removes static offsets and AGC gain differences so the network sees the motion-induced
    variation (what a human changes), not the absolute signal level.
    csi: [B, C, F, T] -> [B, C, F, T]
    """
    mean = csi.mean(dim=-1, keepdim=True)              # Shape: [B, C, F, 1]
    std = csi.std(dim=-1, keepdim=True)                # Shape: [B, C, F, 1]
    return (csi - mean) / (std + eps)                  # Shape: [B, C, F, T]


class ChannelAttention(nn.Module):
    """Shared bottleneck MLP over avg- and max-pooled channel descriptors."""

    def __init__(self, channels: int, reduction: int = 8):
        super().__init__()
        hidden = max(channels // reduction, 1)
        self.mlp = nn.Sequential(
            nn.Linear(channels, hidden),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, channels),
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, _, _ = x.shape                           # Shape: [B, C, H, W]
        avg = x.mean(dim=(2, 3))                       # Shape: [B, C]
        mx = x.amax(dim=(2, 3))                        # Shape: [B, C]
        w = self.sigmoid(self.mlp(avg) + self.mlp(mx))  # Shape: [B, C]
        return x * w.view(b, c, 1, 1)                  # Shape: [B, C, H, W]


class SpatialAttention(nn.Module):
    """7x7 conv over channel-wise mean/max maps -> sigmoid mask over (freq, time)."""

    def __init__(self, kernel_size: int = 7):
        super().__init__()
        self.conv = nn.Conv2d(2, 1, kernel_size, padding=kernel_size // 2, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        avg = x.mean(dim=1, keepdim=True)              # Shape: [B, 1, H, W]
        mx = x.amax(dim=1, keepdim=True)               # Shape: [B, 1, H, W]
        mask = self.sigmoid(self.conv(torch.cat([avg, mx], dim=1)))  # Shape: [B, 1, H, W]
        return x * mask                                # Shape: [B, C, H, W]


class CBAM(nn.Module):
    """Convolutional Block Attention Module: channel attention -> spatial attention."""

    def __init__(self, channels: int, reduction: int = 8, kernel_size: int = 7):
        super().__init__()
        self.channel_att = ChannelAttention(channels, reduction)
        self.spatial_att = SpatialAttention(kernel_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.channel_att(x)                        # Shape: [B, C, H, W]
        return self.spatial_att(x)                     # Shape: [B, C, H, W]


class CSISignalExtractor(nn.Module):
    """
    in_channels = 2 * n_links. Stack every Tx/Rx link's (amplitude, phase) along the
    channel axis, e.g. 3 links -> in_channels=6. Multiple links are what make position
    (not just presence) observable from CSI.
    """

    def __init__(self, in_channels: int = 2, feature_dim: int = 128,
                 gru_hidden: int = 128, seq_len: int = 10):
        super().__init__()
        self.feature_dim = feature_dim
        self.seq_len = seq_len

        # Block 1: 64x50 -> 32x25
        self.block1 = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2),
        )

        self.cbam = CBAM(channels=32, reduction=8, kernel_size=7)

        # Block 2: 32x25 -> (8, seq_len)
        self.block2 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((8, seq_len)),
        )

        self.gru = nn.GRU(input_size=64 * 8, hidden_size=gru_hidden,
                          num_layers=1, batch_first=True)
        self.fc = nn.Linear(gru_hidden, feature_dim)
        self.out_norm = nn.LayerNorm(feature_dim)      # stable scale for FiLM / fusion

    def forward(self, csi_matrix: torch.Tensor) -> torch.Tensor:
        x = csi_matrix                                 # Shape: [B, C_in, 64, 50]

        x = self.block1(x)                             # Shape: [B, 32, 32, 25]
        x = self.cbam(x)                               # Shape: [B, 32, 32, 25]
        x = self.block2(x)                             # Shape: [B, 64, 8, 10]

        x = x.permute(0, 3, 1, 2)                      # Shape: [B, 10, 64, 8]
        x = x.reshape(x.size(0), self.seq_len, -1)     # Shape: [B, 10, 512]

        _, h_n = self.gru(x)                           # h_n Shape: [1, B, 128]
        h_last = h_n[-1]                               # Shape: [B, 128]

        return self.out_norm(self.fc(h_last))          # Shape: [B, feature_dim]


if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Single link
    model = CSISignalExtractor(in_channels=2).to(device).eval()
    x = normalize_csi(torch.randn(4, 2, 64, 50, device=device))
    with torch.no_grad():
        out = model(x)
    print(f"1 link  | input {tuple(x.shape)} -> output {tuple(out.shape)}")
    assert out.shape == (4, 128)

    # Three links stacked on the channel axis
    model3 = CSISignalExtractor(in_channels=6).to(device).eval()
    x3 = normalize_csi(torch.randn(4, 6, 64, 50, device=device))
    with torch.no_grad():
        out3 = model3(x3)
    print(f"3 links | input {tuple(x3.shape)} -> output {tuple(out3.shape)}")
    assert out3.shape == (4, 128)

    print(f"Parameters (1 link): {sum(p.numel() for p in model.parameters()):,}")
    print("Shape verification passed.")