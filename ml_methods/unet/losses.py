"""Training losses for the U-Net.

ssim_loss = 1 - SSIM, differentiable SSIM with an 11x11 Gaussian window (sigma 1.5),
computed per RGB channel and averaged (Wang et al., 2004). Images in [0, 1].
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

C1 = 0.01 ** 2
C2 = 0.03 ** 2


def _gaussian_window(size=11, sigma=1.5, channels=3, device=None, dtype=None):
    x = torch.arange(size, device=device, dtype=dtype) - size // 2
    g = torch.exp(-(x ** 2) / (2 * sigma ** 2))
    g = g / g.sum()
    w = (g[:, None] * g[None, :]).expand(channels, 1, size, size).contiguous()
    return w


def ssim(pred, target, size=11, sigma=1.5):
    """Mean SSIM over the batch (valid convolution, no padding)."""
    c = pred.shape[1]
    w = _gaussian_window(size, sigma, c, pred.device, pred.dtype)
    mu_x = F.conv2d(pred, w, groups=c)
    mu_y = F.conv2d(target, w, groups=c)
    sxx = F.conv2d(pred * pred, w, groups=c) - mu_x ** 2
    syy = F.conv2d(target * target, w, groups=c) - mu_y ** 2
    sxy = F.conv2d(pred * target, w, groups=c) - mu_x * mu_y
    s = ((2 * mu_x * mu_y + C1) * (2 * sxy + C2)) / ((mu_x ** 2 + mu_y ** 2 + C1) * (sxx + syy + C2))
    return s.mean()


class TrainLoss(nn.Module):
    """'l1'      : L1
    'l1_ssim' : L1 + ssim_weight * (1 - SSIM)

    forward returns (total, l1, ssim_loss). l1 and ssim_loss are the UNWEIGHTED terms,
    always computed so both can be logged for every run (ssim_loss has no effect on the
    gradient when loss == 'l1').
    """

    def __init__(self, kind="l1", ssim_weight=0.2):
        super().__init__()
        if kind not in ("l1", "l1_ssim"):
            raise ValueError(kind)
        self.kind, self.ssim_weight = kind, ssim_weight

    def forward(self, pred, target):
        l1 = F.l1_loss(pred, target)
        if self.kind == "l1_ssim":
            s_loss = 1 - ssim(pred, target)
            return l1 + self.ssim_weight * s_loss, l1, s_loss
        with torch.no_grad():
            s_loss = 1 - ssim(pred, target)
        return l1, l1, s_loss
