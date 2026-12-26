"""Niblack local thresholding, implemented from scratch (optional comparison method).

Role #6: Niblack and other local methods.

Per-pixel threshold:  T(x, y) = m(x, y) + k * s(x, y)   (k is usually negative, e.g. -0.2)
"""
import numpy as np

from .sauvola import local_mean_std


def binarize(gray: np.ndarray, window: int = 25, k: float = -0.2) -> np.ndarray:
    """Binarize using Niblack's per-pixel threshold. Returns 0 = text, 255 = background.

    For every pixel, the threshold is computed from the window around it:

        T(x, y) = m(x, y) + k * s(x, y)

    where m is the local mean and s is the local standard deviation.
    A pixel darker than its threshold is text (0); every other pixel is
    background (255).

    Args:
        gray: 2D uint8 grayscale image.
        window: Side length of the square window. Must be an odd positive integer.
        k: Weight of the local standard deviation. Standard Niblack uses a
            negative value (default -0.2), which puts the threshold slightly
            below the local mean.

    Returns:
        A uint8 image of the same shape containing only 0 and 255.
    """
    if not np.isfinite(k):
        raise ValueError("k must be finite.")

    image = np.asarray(gray)
    # local_mean_std checks the image (2D, uint8) and the window (odd, positive).
    mean, std = local_mean_std(image, window)
    threshold = mean + k * std
    return np.where(image < threshold, 0, 255).astype(np.uint8)