"""RetinexNet (Wei et al., BMVC 2018): DecomNet + EnhanceNet (RelightNet).

Follows the paper and the official TF code (weichen582/RetinexNet).
All images are in [0, 1]. All convs use replicate padding like the official code.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


def conv(cin, cout, k, stride=1, pad=None):
    if pad is None:
        pad = k // 2
    return nn.Conv2d(cin, cout, k, stride=stride, padding=pad, padding_mode="replicate")


class DecomNet(nn.Module):
    """Image -> (reflectance R [3ch], illumination I [1ch])."""

    def __init__(self, channel=64, kernel_size=3, layers=5):
        super().__init__()
        # shallow feature extraction with a large kernel (kernel_size * 3 = 9)
        self.conv0 = conv(4, channel, kernel_size * 3)
        self.body = nn.Sequential(*[
            m for _ in range(layers) for m in (conv(channel, channel, kernel_size), nn.ReLU(inplace=True))
        ])
        self.recon = conv(channel, 4, kernel_size)

    def forward(self, x):
        x_max = x.max(dim=1, keepdim=True)[0]
        feat = self.conv0(torch.cat([x_max, x], dim=1))
        out = self.recon(self.body(feat))
        return torch.sigmoid(out[:, 0:3]), torch.sigmoid(out[:, 3:4])


class EnhanceNet(nn.Module):
    """(R, I) -> adjusted illumination I_delta [1ch]; encoder-decoder with skips and multi-scale concat."""

    def __init__(self, channel=64, kernel_size=3):
        super().__init__()
        c, k = channel, kernel_size
        self.conv0 = conv(4, c, k)
        self.down1 = conv(c, c, k, stride=2)
        self.down2 = conv(c, c, k, stride=2)
        self.down3 = conv(c, c, k, stride=2)
        self.deconv1 = conv(c, c, k)
        self.deconv2 = conv(c, c, k)
        self.deconv3 = conv(c, c, k)
        self.fusion = nn.Conv2d(3 * c, c, 1)
        self.output = conv(c, 1, k)

    @staticmethod
    def _up(x, ref):
        return F.interpolate(x, size=ref.shape[-2:], mode="nearest")

    def forward(self, R, I):
        c0 = self.conv0(torch.cat([R, I], dim=1))
        c1 = F.relu(self.down1(c0))
        c2 = F.relu(self.down2(c1))
        c3 = F.relu(self.down3(c2))
        up1 = F.relu(self.deconv1(self._up(c3, c2))) + c2
        up2 = F.relu(self.deconv2(self._up(up1, c1))) + c1
        up3 = F.relu(self.deconv3(self._up(up2, c0))) + c0
        fused = self.fusion(torch.cat([self._up(up1, up3), self._up(up2, up3), up3], dim=1))
        return self.output(fused)


class RetinexNet(nn.Module):
    def __init__(self, channel=64, kernel_size=3):
        super().__init__()
        self.decom = DecomNet(channel, kernel_size)
        self.enhance = EnhanceNet(channel, kernel_size)

    def forward(self, low):
        """Returns R_low, I_low, I_delta, output (unclamped). Clamp to [0,1] only when evaluating/saving."""
        R_low, I_low = self.decom(low)
        I_delta = self.enhance(R_low, I_low)
        return R_low, I_low, I_delta, R_low * I_delta  # 1ch I_delta broadcasts over RGB


def count_params(m):
    return sum(p.numel() for p in m.parameters() if p.requires_grad)
