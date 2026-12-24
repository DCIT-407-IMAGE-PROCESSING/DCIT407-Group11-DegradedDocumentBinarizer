"""Fixed global threshold (baseline).

Role #4: Global methods.

A fixed global threshold applies one cut-off value to the whole image:
pixels above it become background (255), all others become text (0).
It is the simplest binarization method and the baseline that Otsu and the
local methods (Niblack, Sauvola) are compared against.
"""
import numpy as np


def binarize(gray: np.ndarray, threshold: int = 128) -> np.ndarray:
    """Binarize a grayscale image with one fixed threshold, using NumPy only.

    Rule (identical to cv2.threshold with THRESH_BINARY, so results can be
    compared exactly):
        gray >  threshold  ->  255 (background, white)
        gray <= threshold  ->    0 (text, black)

    Args:
        gray: 2D uint8 array (0-255), the grayscale image.
        threshold: cut-off value, 0-255. Defaults to 128.

    Returns:
        2D uint8 array with only the values 0 (text) and 255 (background).

    Raises:
        ValueError: if `gray` is not a 2D array.
    """
    gray = np.asarray(gray)
    if gray.ndim != 2:
        raise ValueError(f"gray must be a 2D array, got shape {gray.shape}")

    # Boolean mask of background pixels, then map True -> 255 and False -> 0.
    # No per-pixel Python loop: the comparison runs on the whole array at once.
    background = gray >= threshold
    return np.where(background, 255, 0).astype(np.uint8)