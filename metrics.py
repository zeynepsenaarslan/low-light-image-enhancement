"""Shared evaluation metrics for classical and future model experiments.

All functions expect OpenCV-style BGR images with equal shape and 8-bit values
in ``[0, 255]`` unless noted otherwise. They return Python ``float`` values.
"""

from __future__ import annotations

import cv2
import numpy as np
from skimage.color import deltaE_ciede2000, rgb2lab
from skimage.metrics import peak_signal_noise_ratio, structural_similarity


def calculate_psnr(reference: np.ndarray, prediction: np.ndarray) -> float:
    """Return PSNR in dB using 8-bit images and ``data_range=255``."""
    return float(peak_signal_noise_ratio(reference, prediction, data_range=255))


def calculate_ssim(reference: np.ndarray, prediction: np.ndarray) -> float:
    """Return multichannel SSIM using the existing ``channel_axis=2`` method."""
    return float(
        structural_similarity(reference, prediction, channel_axis=2, data_range=255)
    )


def calculate_ciede2000(reference: np.ndarray, prediction: np.ndarray) -> float:
    """Return mean per-pixel CIEDE2000 for two BGR uint8 images.

    OpenCV BGR images are converted to RGB, normalized to ``[0, 1]``, converted
    to CIELAB with scikit-image, and compared with ``deltaE_ciede2000``. The
    returned score is the mean Delta E over all pixels; lower is closer to the
    reference in perceptual color difference.
    """
    reference_rgb = cv2.cvtColor(reference, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    prediction_rgb = cv2.cvtColor(prediction, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    reference_lab = rgb2lab(reference_rgb)
    prediction_lab = rgb2lab(prediction_rgb)
    return float(deltaE_ciede2000(reference_lab, prediction_lab).mean())
