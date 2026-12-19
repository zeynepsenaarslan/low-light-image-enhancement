"""PSNR / SSIM / Delta E on [0,1] RGB images (numpy HWC)."""
import numpy as np
from skimage.color import deltaE_ciede2000, rgb2lab
from skimage.metrics import peak_signal_noise_ratio, structural_similarity


def tensor_to_np(t):
    """CHW tensor in [0,1] -> HWC float64 numpy."""
    return t.detach().clamp(0, 1).cpu().numpy().transpose(1, 2, 0).astype(np.float64)


def psnr(pred, gt):
    return peak_signal_noise_ratio(gt, pred, data_range=1.0)


def ssim(pred, gt):
    return structural_similarity(gt, pred, data_range=1.0, channel_axis=2)


def delta_e(pred, gt):
    """Mean CIEDE2000 color difference over all pixels (lower is better)."""
    return float(np.mean(deltaE_ciede2000(rgb2lab(gt), rgb2lab(pred))))
