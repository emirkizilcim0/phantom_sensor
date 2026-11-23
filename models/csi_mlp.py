"""Shared CSI network construction and float32 input conversion."""
import numpy as np
import torch
from torch import nn


def mlp(inputs, outputs):
    return nn.Sequential(nn.Linear(inputs, 128), nn.SiLU(), nn.Linear(128, 64),
                         nn.SiLU(), nn.Linear(64, outputs))


def tensor(array):
    return torch.as_tensor(np.asarray(array), dtype=torch.float32)
