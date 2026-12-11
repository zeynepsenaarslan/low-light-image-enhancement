"""Reusable Gamma Correction preprocessing.

The implementation intentionally matches ``classical_methods.gamma.gamma_correct``.
It performs ``I_out = I_in ** gamma`` on normalized pixel values and returns an
8-bit image with the same shape as the input. Importing this module has no side
effects and does not start an experiment.
"""

from __future__ import annotations

import numpy as np


def gamma_correction(image: np.ndarray, gamma: float = 0.3) -> np.ndarray:
    """Apply Gamma Correction to an image.

    Parameters
    ----------
    image:
        A NumPy image array, normally an OpenCV BGR ``uint8`` image with values
        in ``[0, 255]``. The spatial and channel dimensions are preserved.
    gamma:
        Positive Gamma Correction exponent. The default is ``0.3``.

    Returns
    -------
    numpy.ndarray
        A ``uint8`` image with values clipped to ``[0, 255]``.

    Notes
    -----
    The function normalizes by 255, applies ``I_out = I_in ** gamma``, scales
    back to 255, rounds, clips, and converts to ``uint8``. It does not read or
    write files and does not calculate evaluation metrics.
    """
    normalized = image.astype(np.float32) / 255.0
    corrected = np.power(normalized, gamma)
    return np.clip(corrected * 255.0, 0, 255).round().astype(np.uint8)
