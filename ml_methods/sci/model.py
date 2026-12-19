"""SCI: Self-Calibrated Illumination (Ma et al., CVPR 2022, "Toward Fast, Flexible, and
Robust Low-Light Image Enhancement").

Same architecture as the official code (github.com/vis-opt-group/SCI, CVPR/model.py):

- EnhanceNetwork = illumination estimation H_theta (paper Eq. 1): three 3x3 convolutions with
  3 channels: conv+ReLU, one residual conv+BN+ReLU block, conv+sigmoid. The output u is added
  to the stage input: illumination x = clamp(v + u, 1e-4, 1). Only this part is used at test
  time (258 parameters, paper Table 4: 0.0003M).
- CalibrateNetwork = self-calibrated module K (paper Eq. 2, training only): 16 channels,
  four distinct conv layers (the middle block is applied 3 times with shared weights).
  Next stage input v = y + K(y / x).
- Test time (paper Fig. 2): one illumination pass, enhanced image = clamp(y / x, 0, 1).
"""
import torch
import torch.nn as nn


def conv(i, o):
    return nn.Conv2d(i, o, 3, 1, 1)


class EnhanceNetwork(nn.Module):
    def __init__(self, layers=1, channels=3):
        super().__init__()
        self.in_conv = nn.Sequential(conv(3, channels), nn.ReLU())
        block = nn.Sequential(conv(channels, channels), nn.BatchNorm2d(channels), nn.ReLU())
        self.blocks = nn.ModuleList([block] * layers)   # same weights repeated, as in the official code
        self.out_conv = nn.Sequential(conv(channels, 3), nn.Sigmoid())

    def forward(self, v):
        f = self.in_conv(v)
        for b in self.blocks:
            f = f + b(f)
        return torch.clamp(self.out_conv(f) + v, 0.0001, 1)


class CalibrateNetwork(nn.Module):
    def __init__(self, layers=3, channels=16):
        super().__init__()
        self.in_conv = nn.Sequential(conv(3, channels), nn.BatchNorm2d(channels), nn.ReLU())
        block = nn.Sequential(conv(channels, channels), nn.BatchNorm2d(channels), nn.ReLU(),
                              conv(channels, channels), nn.BatchNorm2d(channels), nn.ReLU())
        self.blocks = nn.ModuleList([block] * layers)
        self.out_conv = nn.Sequential(conv(channels, 3), nn.Sigmoid())

    def forward(self, z):
        f = self.in_conv(z)
        for b in self.blocks:
            f = f + b(f)
        return z - self.out_conv(f)


class SCI(nn.Module):
    def __init__(self, stage=3):
        super().__init__()
        self.stage = stage
        self.enhance = EnhanceNetwork(layers=1, channels=3)
        self.calibrate = CalibrateNetwork(layers=3, channels=16)
        self.apply(self._init)

    @staticmethod
    def _init(m):
        # Official weights_init: conv ~ N(0, 0.02), bias 0; BN weight ~ N(1, 0.02)
        if isinstance(m, nn.Conv2d):
            nn.init.normal_(m.weight, 0.0, 0.02)
            nn.init.zeros_(m.bias)
        elif isinstance(m, nn.BatchNorm2d):
            nn.init.normal_(m.weight, 1.0, 0.02)

    def forward(self, y):
        """Training: T stages. Returns stage inputs v^t and illuminations x^t."""
        inputs, illus = [], []
        v = y
        for _ in range(self.stage):
            x = self.enhance(v)
            inputs.append(v)
            illus.append(x)
            v = y + self.calibrate(torch.clamp(y / x, 0, 1))
        return inputs, illus

    @torch.no_grad()
    def infer(self, y):
        """Test time: one illumination pass. Returns (enhanced, illumination)."""
        x = self.enhance(y)
        return torch.clamp(y / x, 0, 1), x


def count_params(m):
    return sum(p.numel() for p in m.parameters())
