"""Otsu's global thresholding, implemented from scratch.

Role #4: Global methods.

Idea: try every threshold t in 0..255 and pick the one that maximizes the
between-class variance  w0(t) * w1(t) * (mu0(t) - mu1(t))^2.
"""
import numpy as np


def otsu_threshold(gray: np.ndarray) -> int:
    """Return the Otsu threshold (0-255). Histogram built with NumPy, no cv2 calls.

    For every candidate threshold t, the pixels are split into two classes:
    class 0 holds gray levels <= t (dark, text) and class 1 holds levels > t
    (light, background). With p(i) the share of pixels at gray level i:

        w0(t)  = sum of p(i) for i <= t           (weight of class 0)
        w1(t)  = 1 - w0(t)                        (weight of class 1)
        mu0(t) = sum of i * p(i) for i <= t / w0  (mean of class 0)
        mu1(t) = sum of i * p(i) for i >  t / w1  (mean of class 1)

        between-class variance = w0 * w1 * (mu0 - mu1)^2

    The threshold with the largest between-class variance is returned. The
    search is vectorised over all 256 levels with cumulative sums, so there
    are no per-pixel or per-level Python loops. On ties the lowest t wins,
    which is also what OpenCV does.

    Edge case: if every pixel has the same gray level (completely white,
    completely black, or any single value) there is no valid split, since
    w0 or w1 is always zero. The function then returns 0 instead of
    dividing by zero, matching OpenCV's THRESH_OTSU on such images.

    Args:
        gray: 2D uint8 array (0-255), the grayscale image.

    Returns:
        The Otsu threshold as a Python int in the range 0-255.

    Raises:
        ValueError: if `gray` is not a 2D array.
    """
    gray = np.asarray(gray)
    if gray.ndim != 2:
        raise ValueError(f"gray must be a 2D array, got shape {gray.shape}")
    if gray.dtype != np.uint8:
        # Be forgiving with other dtypes: clamp to the valid range first.
        gray = np.clip(gray, 0, 255).astype(np.uint8)

    # 256-bin histogram and the probability of each gray level.
    hist = np.bincount(gray.ravel(), minlength=256).astype(np.float64)
    prob = hist / hist.sum()
    levels = np.arange(256, dtype=np.float64)

    # Cumulative class-0 weight w0(t) and cumulative mean sum_{i<=t} i*p(i).
    w0 = np.cumsum(prob)
    cum_mean = np.cumsum(prob * levels)
    mean_total = cum_mean[-1]  # global mean of the whole image

    # Between-class variance. Using w1 = 1 - w0 and mu1 from the global mean,
    #   w0*w1*(mu0-mu1)^2 = (mean_total*w0 - cum_mean)^2 / (w0*(1 - w0))
    # This form avoids computing mu0 and mu1 separately.
    numerator = (mean_total * w0 - cum_mean) ** 2
    denominator = w0 * (1.0 - w0)

    # Where w0 is 0 or 1 one class is empty: no valid split, variance = 0.
    valid = denominator > 1e-12
    sigma_b2 = np.zeros(256, dtype=np.float64)
    sigma_b2[valid] = numerator[valid] / denominator[valid]

    # argmax returns the first maximum; for a constant image all values are 0
    # so this returns 0 without crashing.
    return int(np.argmax(sigma_b2))


def binarize(gray: np.ndarray, **params) -> np.ndarray:
    """Binarize using the Otsu threshold. Returns 0 = text, 255 = background.

    The threshold is chosen automatically by `otsu_threshold`; any extra
    keyword arguments are accepted and ignored so that every method shares
    the same `binarize(gray, **params)` interface.

    Rule (same as cv2.threshold with THRESH_BINARY):
        gray >  t  ->  255 (background)
        gray <= t  ->    0 (text)

    Args:
        gray: 2D uint8 array (0-255), the grayscale image.
        **params: ignored, kept for interface compatibility.

    Returns:
        2D uint8 array with only the values 0 and 255.
    """
    gray = np.asarray(gray)
    t = otsu_threshold(gray)
    return np.where(gray > t, 255, 0).astype(np.uint8)