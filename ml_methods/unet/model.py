"""Plain U-Net (Ronneberger et al., MICCAI 2015) adapted for image-to-image enhancement.

Differences from the original segmentation U-Net:
  * padding=1 convs (output size == input size)
  * BatchNorm-free, LeakyReLU (common in restoration networks)
  * 3-channel sigmoid output in [0, 1]

block="double": plain two-convolution block (baseline).
block="rca":    residual channel attention block; the U-Net layout stays the same.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class DoubleConv(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
        )

    def forward(self, x):
        return self.block(x)


class ChannelAttention(nn.Module):
    """Squeeze-and-excitation: one weight in (0, 1) per channel, from the channel's global mean."""

    def __init__(self, ch, reduction=16):
        super().__init__()
        hidden = max(ch // reduction, 8)
        self.fc = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),            # B,C,H,W -> B,C,1,1
            nn.Conv2d(ch, hidden, 1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(hidden, ch, 1),
            nn.Sigmoid(),
        )

    def forward(self, x):
        return x * self.fc(x)


class RCABlock(nn.Module):
    """Residual channel attention block: out = act(skip(x) + attention(conv(act(conv(x)))))."""

    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1),
            ChannelAttention(out_ch),
        )
        # 1x1 conv only where the channel count changes, so that the two paths can be added
        self.skip = nn.Conv2d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()
        self.act = nn.LeakyReLU(0.2, inplace=True)

    def forward(self, x):
        return self.act(self.skip(x) + self.body(x))


BLOCKS = {"double": DoubleConv, "rca": RCABlock}


class UNet(nn.Module):
    def __init__(self, in_ch=3, out_ch=3, base=32, depth=4, block="double"):
        super().__init__()
        Block = BLOCKS[block]
        chs = [base * 2 ** i for i in range(depth + 1)]  # 32,64,128,256,512
        self.downs = nn.ModuleList()
        prev = in_ch
        for c in chs[:-1]:
            self.downs.append(Block(prev, c))
            prev = c
        self.bottleneck = Block(chs[-2], chs[-1])
        self.ups = nn.ModuleList()
        self.up_convs = nn.ModuleList()
        for c in reversed(chs[:-1]):
            self.ups.append(nn.ConvTranspose2d(c * 2, c, 2, stride=2))
            self.up_convs.append(Block(c * 2, c))
        self.head = nn.Conv2d(chs[0], out_ch, 1)
        self.multiple = 2 ** depth

    def forward(self, x):
        # Pad so H, W are divisible by 2**depth; crop back at the end.
        h, w = x.shape[-2:]
        m = self.multiple
        ph, pw = (m - h % m) % m, (m - w % m) % m
        x = F.pad(x, (0, pw, 0, ph), mode="reflect")

        skips = []
        for down in self.downs:
            x = down(x)
            skips.append(x)
            x = F.max_pool2d(x, 2)
        x = self.bottleneck(x)
        for up, conv, skip in zip(self.ups, self.up_convs, reversed(skips)):
            x = up(x)
            x = conv(torch.cat([x, skip], dim=1))
        out = torch.sigmoid(self.head(x))
        return out[..., :h, :w]


def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
