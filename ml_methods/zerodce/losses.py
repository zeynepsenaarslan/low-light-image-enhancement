"""Zero-DCE non-reference losses (formulations and weights from the official Myloss.py).

Zero-reference: these losses only use the LOW-light input and the enhanced output.
The ground-truth `high` image must never enter the training loss.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


def L_color(x):
    """Colour constancy: penalise differences between the mean R, G, B of the image."""
    mean_rgb = x.mean(dim=(2, 3), keepdim=True)
    mr, mg, mb = mean_rgb[:, 0:1], mean_rgb[:, 1:2], mean_rgb[:, 2:3]
    drg = (mr - mg) ** 2
    drb = (mr - mb) ** 2
    dgb = (mb - mg) ** 2
    k = torch.sqrt(drg ** 2 + drb ** 2 + dgb ** 2)
    return k.mean()


# Fixed difference kernels (official code): neighbour difference to left/right/up/down.
_K = {
    "left": [[0, 0, 0], [-1, 1, 0], [0, 0, 0]],
    "right": [[0, 0, 0], [0, 1, -1], [0, 0, 0]],
    "up": [[0, -1, 0], [0, 1, 0], [0, 0, 0]],
    "down": [[0, 0, 0], [0, 1, 0], [0, -1, 0]],
}


def L_spa(org, enh):
    """Spatial consistency: neighbour differences of the (pooled) input are preserved.

    Paper Eq.4 writes (|Yi-Yj| - |Ii-Ij|)^2; the official code uses signed differences
    (no abs). We follow the code.
    """
    org_p = F.avg_pool2d(org.mean(1, keepdim=True), 4)
    enh_p = F.avg_pool2d(enh.mean(1, keepdim=True), 4)
    E = 0.0
    for k in _K.values():
        w = torch.tensor(k, dtype=org.dtype, device=org.device).view(1, 1, 3, 3)
        d_org = F.conv2d(org_p, w, padding=1)
        d_enh = F.conv2d(enh_p, w, padding=1)
        E = E + (d_org - d_enh) ** 2
    return E.mean()


def L_exp(x, patch=16, E=0.6):
    """Exposure control: local mean intensity close to E.

    Paper Eq.5 writes |Y - E|; the official code uses the squared distance. We follow the code.
    """
    pool = F.avg_pool2d(x.mean(1, keepdim=True), patch)
    return ((pool - E) ** 2).mean()


def L_TV(A):
    """Illumination smoothness on the curve parameter maps (official normalisation)."""
    b, c, h, w = A.shape
    count_h = (h - 1) * w * c
    count_w = h * (w - 1) * c
    h_tv = ((A[:, :, 1:, :] - A[:, :, :-1, :]) ** 2).sum()
    w_tv = ((A[:, :, :, 1:] - A[:, :, :, :-1]) ** 2).sum()
    return 2 * (h_tv / count_h + w_tv / count_w) / b


def total_loss(low, enhanced, A):
    """Total loss with the official code's weights (200, 1, 5, 10).

    The paper text gives W_col=0.5, W_tvA=20 with a different normalisation; these are
    the official code's weights. Only `low`, `enhanced` and `A` are used (zero-reference).
    """
    l_tv = 200 * L_TV(A)
    l_spa = 1 * L_spa(low, enhanced)
    l_col = 5 * L_color(enhanced)
    l_exp = 10 * L_exp(enhanced, 16, 0.6)
    total = l_tv + l_spa + l_col + l_exp
    return total, {"tv": l_tv.item(), "spa": l_spa.item(), "col": l_col.item(), "exp": l_exp.item()}
