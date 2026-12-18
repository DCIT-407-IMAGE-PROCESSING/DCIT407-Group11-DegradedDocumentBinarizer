"""Sauvola local thresholding, implemented from scratch.

Role #5: Sauvola and parameter study.

Per-pixel threshold:
    T(x, y) = m(x, y) * [ 1 + k * ( s(x, y) / R - 1 ) ]
where m and s are the local mean and standard deviation in a window,
k is typically 0.2-0.5 and R = 128 for 8-bit images.

Use integral images (cumulative sums) to compute m and s quickly.
"""
import numpy as np


def local_mean_std(gray: np.ndarray, window: int):
    """Return (mean, std) arrays of the same shape as `gray`, using integral images."""
    image = np.asarray(gray)
    if image.ndim != 2:
        raise ValueError("gray must be a 2D grayscale image.")
    if image.dtype != np.uint8:
        raise TypeError("gray must have dtype uint8.")
    if image.size == 0:
        raise ValueError("gray must not be empty.")
    if isinstance(window, (bool, np.bool_)) or not isinstance(window, (int, np.integer)):
        raise TypeError("window must be an odd positive integer.")
    if window <= 0 or window % 2 == 0:
        raise ValueError("window must be an odd positive integer.")

    radius = window // 2
    pixels = image.astype(np.float64)
    padded = np.pad(pixels, ((radius, radius), (radius, radius)), mode="reflect")

    def window_sums(values: np.ndarray) -> np.ndarray:
        """Return sums for all window-sized regions using a padded integral image."""
        integral = np.pad(values.cumsum(axis=0).cumsum(axis=1), ((1, 0), (1, 0)))
        return (
            integral[window:, window:]
            - integral[:-window, window:]
            - integral[window:, :-window]
            + integral[:-window, :-window]
        )

    area = float(window * window)
    mean = window_sums(padded) / area
    mean_square = window_sums(padded * padded) / area
    variance = np.maximum(mean_square - mean * mean, 0.0)
    return mean, np.sqrt(variance)


def binarize(gray: np.ndarray, window: int = 25, k: float = 0.2, R: float = 128.0) -> np.ndarray:
    """Binarize using Sauvola's per-pixel threshold. Returns 0 = text, 255 = background."""
    if not np.isfinite(k):
        raise ValueError("k must be finite.")
    if not np.isfinite(R) or R <= 0:
        raise ValueError("R must be finite and greater than zero.")

    image = np.asarray(gray)
    mean, std = local_mean_std(image, window)
    threshold = mean * (1.0 + k * (std / R - 1.0))
    return np.where(image > threshold, 255, 0).astype(np.uint8)
