"""SCI unsupervised loss (paper Sec. 2.3): L = alpha * L_f + beta * L_s, summed over stages.

L_f (Eq. 4): squared difference between illumination x^t and the stage input y + s^(t-1).
L_s (Eq. 5): |x_i - x_j| to the 24 neighbours j in a 5x5 window, weighted by
             w_ij = exp(-sum_c (v_i,c - v_j,c)^2 / (2 sigma^2)), v = stage input in YCbCr.
alpha = 1.5, beta = 1, sigma = 10 and MSE as fidelity, as in the official code (CVPR/loss.py).
(The paper text gives sigma = 0.1; the released code, used to produce the results, has 10.)
No ground-truth image is used.
"""
import torch
import torch.nn.functional as F

SIGMA = 10.0
ALPHA, BETA = 1.5, 1.0
# ITU-R BT.601 RGB -> YCbCr for [0,1] images (the official code has 0.564 instead of 0.504 for G->Y
# and reshapes NCHW as if it were NHWC; with sigma = 10 the weights are ~1 either way)
_M = torch.tensor([[0.257, 0.504, 0.098], [-0.148, -0.291, 0.439], [0.439, -0.368, -0.071]])
_B = torch.tensor([16.0, 128.0, 128.0]) / 255.0
OFFSETS = [(dy, dx) for dy in range(-2, 3) for dx in range(-2, 3) if (dy, dx) != (0, 0)]


def rgb2ycbcr(x):
    return torch.einsum("ij,bjhw->bihw", _M.to(x), x) + _B.to(x).view(1, 3, 1, 1)


def _pair(t, dy, dx):
    """Pixel p and its neighbour p + (dy, dx), cropped to the overlapping area."""
    h, w = t.shape[-2:]
    a = t[..., max(0, -dy):h - max(0, dy), max(0, -dx):w - max(0, dx)]
    b = t[..., max(0, dy):h - max(0, -dy), max(0, dx):w - max(0, -dx)]
    return a, b


def smooth_loss(inp, illu):
    y = rgb2ycbcr(inp)
    total = 0.0
    for dy, dx in OFFSETS:
        ya, yb = _pair(y, dy, dx)
        la, lb = _pair(illu, dy, dx)
        w = torch.exp(-((ya - yb) ** 2).sum(1, keepdim=True) / (2 * SIGMA ** 2))
        total = total + (w * (la - lb).abs().sum(1, keepdim=True)).mean()
    return total


def sci_loss(inputs, illus):
    fid = sum(F.mse_loss(l, i) for i, l in zip(inputs, illus))
    smo = sum(smooth_loss(i, l) for i, l in zip(inputs, illus))
    return ALPHA * fid + BETA * smo, {"fidelity": fid.item(), "smooth": smo.item()}
