"""Zero-DCE: DCE-Net + iterative light-enhancement curve (Guo et al., CVPR 2020).

Follows the official implementation (Li-Chongyi/Zero-DCE, model.py): 7 conv layers,
symmetric skip connections, no BatchNorm, no downsampling, 79,416 parameters.
"""
import torch
import torch.nn as nn


class DCENet(nn.Module):
    def __init__(self, nf=32, n_iter=8):
        super().__init__()
        self.n_iter = n_iter
        conv = lambda i, o: nn.Conv2d(i, o, 3, 1, 1, bias=True)
        self.conv1 = conv(3, nf)
        self.conv2 = conv(nf, nf)
        self.conv3 = conv(nf, nf)
        self.conv4 = conv(nf, nf)
        self.conv5 = conv(nf * 2, nf)
        self.conv6 = conv(nf * 2, nf)
        self.conv7 = conv(nf * 2, 3 * n_iter)
        self.relu = nn.ReLU(inplace=True)
        self.apply(self._init)

    @staticmethod
    def _init(m):
        # Official train.py: conv weights ~ N(0, 0.02), bias 0
        if isinstance(m, nn.Conv2d):
            nn.init.normal_(m.weight, 0.0, 0.02)
            nn.init.zeros_(m.bias)

    def forward(self, x):
        x1 = self.relu(self.conv1(x))
        x2 = self.relu(self.conv2(x1))
        x3 = self.relu(self.conv3(x2))
        x4 = self.relu(self.conv4(x3))
        x5 = self.relu(self.conv5(torch.cat([x3, x4], 1)))
        x6 = self.relu(self.conv6(torch.cat([x2, x5], 1)))
        r = torch.tanh(self.conv7(torch.cat([x1, x6], 1)))
        # Paper Eq. 3: LE_n = LE_{n-1} + A_n * LE_{n-1} * (1 - LE_{n-1}).
        # Official code writes x + r*(x^2 - x), i.e. the sign of A is flipped; tanh output is
        # symmetric so both are equivalent up to what the network learns. We use the paper's sign.
        for A in torch.split(r, 3, dim=1):
            x = x + A * (x - x * x)
        return x, r


def count_params(m):
    return sum(p.numel() for p in m.parameters() if p.requires_grad)
