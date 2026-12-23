"""Preprocessing steps applied before thresholding.

Role #2: Preprocessing.
All functions take and return 2D uint8 grayscale arrays.
"""
import numpy as np


def to_gray(image: np.ndarray) -> np.ndarray:
    """Convert a BGR or BGRA image to uint8 grayscale, or validate/pass through 2D input.

    Grayscale conversion uses the project convention
    0.299 R + 0.587 G + 0.114 B, with OpenCV channel order accounted for.

    Args:
        image: NumPy image array with shape (H, W) or (H, W, C).

    Returns:
        A 2D uint8 array with values from 0 through 255.

    Raises:
        TypeError: if image is not a NumPy array.
        ValueError: if the array is not 2D or 3-channel enough.
    """
    if not isinstance(image, np.ndarray):
        raise TypeError("image must be a numpy array, got %s" % type(image).__name__)

    if image.ndim == 2:
        if image.dtype == np.uint8:
            return image
        values = image.astype(np.float64)
        if image.dtype == np.uint16:
            values = values * 255.0 / 65535.0
        elif np.issubdtype(image.dtype, np.floating) and float(image.max()) <= 1.0:
            values = values * 255.0
        return np.clip(np.rint(values), 0, 255).astype(np.uint8)

    if image.ndim != 3 or image.shape[2] < 3:
        raise ValueError("image must have shape (H, W) or (H, W, C), C >= 3")

    blue = image[..., 0].astype(np.float64)
    green = image[..., 1].astype(np.float64)
    red = image[..., 2].astype(np.float64)

    if image.dtype == np.uint16:
        blue = blue * 255.0 / 65535.0
        green = green * 255.0 / 65535.0
        red = red * 255.0 / 65535.0
    elif np.issubdtype(image.dtype, np.floating) and float(image.max()) <= 1.0:
        blue = blue * 255.0
        green = green * 255.0
        red = red * 255.0
    elif image.dtype not in (np.uint8, np.int16, np.float32, np.float64):
        blue = np.clip(blue, 0, 255)
        green = np.clip(green, 0, 255)
        red = np.clip(red, 0, 255)

    gray = 0.299 * red + 0.587 * green + 0.114 * blue
    return np.clip(np.rint(gray), 0, 255).astype(np.uint8)


def denoise(gray: np.ndarray, **params) -> np.ndarray:
    """Reduce image noise with a median or Gaussian filter.

    Args:
        gray: 2D uint8 grayscale image.
        **params:
            method: "gaussian" (default) or "median".
            kernel_size: odd filter size; default 3.
            sigma: Gaussian standard deviation; default 0.0 uses an automatic size.

    Returns:
        A 2D uint8 image with the same shape as the input.

    Raises:
        TypeError: if gray is not a NumPy array.
        ValueError: if gray is not 2D or has an unsupported method.
    """
    gray = _validate_gray(gray)
    method = str(params.get("method", params.get("filter", "gaussian"))).lower()
    kernel_size = int(params.get("kernel_size", params.get("ksize", 3)))
    if kernel_size < 1:
        raise ValueError("kernel_size must be at least 1")
    if kernel_size % 2 == 0:
        kernel_size += 1

    if method == "median":
        return _median_filter(gray, kernel_size)
    if method not in ("gaussian", "gauss"):
        raise ValueError("unsupported denoise method: %s" % method)

    sigma = float(params.get("sigma", 0.0))
    if sigma < 0:
        raise ValueError("sigma must be non-negative")
    filtered = _gaussian_filter(gray, kernel_size, sigma)
    return np.clip(np.rint(filtered), 0, 255).astype(np.uint8)


def normalize_background(gray: np.ndarray, **params) -> np.ndarray:
    """Flatten uneven page lighting by dividing by an estimated background.

    The estimate is a large Gaussian blur. The correction computes
    ``R(x, y) = I(x, y) / (B(x, y) + eps) * median(I)`` and percentile-rescales
    R to the uint8 range. This preserves document contrast while flattening
    illumination variation.

    Args:
        gray: 2D uint8 grayscale image.
        **params:
            blur_size/kernel_size: odd background blur size; default 51.
            sigma: background Gaussian standard deviation; default 15.0.
            eps: positive denominator guard; default 1.0.

    Returns:
        A 2D uint8 image with the same shape as the input.

    Raises:
        TypeError: if gray is not a NumPy array.
        ValueError: if gray is not 2D or parameters are invalid.
    """
    gray = _validate_gray(gray)
    blur_size = int(params.get(
        "blur_size",
        params.get("kernel_size", params.get("block_size", params.get("size", 51))),
    ))
    if blur_size < 1:
        raise ValueError("blur_size must be at least 1")
    if blur_size % 2 == 0:
        blur_size += 1

    sigma = float(params.get("sigma", 15.0))
    eps = float(params.get("eps", 1.0))
    if sigma < 0:
        raise ValueError("sigma must be non-negative")
    if eps <= 0:
        raise ValueError("eps must be positive")

    background = _gaussian_filter(gray, blur_size, sigma)
    ratio = gray.astype(np.float64) / np.maximum(background, eps)
    target = float(np.median(gray))
    ratio *= target

    if ratio.size == 0:
        return gray.copy()
    low = float(np.percentile(ratio, 1.0))
    high = float(np.percentile(ratio, 99.0))
    if high <= low:
        return np.clip(np.rint(ratio), 0, 255).astype(np.uint8)

    normalized = (ratio - low) * 255.0 / (high - low)
    return np.clip(np.rint(normalized), 0, 255).astype(np.uint8)


def _validate_gray(gray: np.ndarray) -> np.ndarray:
    """Validate and convert a grayscale input to uint8."""
    if not isinstance(gray, np.ndarray):
        raise TypeError("gray must be a numpy array, got %s" % type(gray).__name__)
    if gray.ndim != 2:
        raise ValueError("gray must be a 2D array")
    if gray.dtype == np.uint8:
        return gray
    return np.clip(gray, 0, 255).astype(np.uint8)


def _gaussian_kernel(kernel_size: int, sigma: float) -> np.ndarray:
    """Create a normalized one-dimensional Gaussian kernel."""
    if sigma <= 0:
        sigma = 0.3 * ((kernel_size - 1) * 0.5 - 1.0) + 0.8
        sigma = max(sigma, 0.1)
    coordinates = np.arange(kernel_size, dtype=np.float64)
    coordinates -= (kernel_size - 1) / 2.0
    kernel = np.exp(-(coordinates * coordinates) / (2.0 * sigma * sigma))
    kernel /= kernel.sum()
    return kernel


def _separable_convolve(image: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    """Apply a 1D kernel horizontally and vertically with reflection padding."""
    radius = kernel.size // 2
    source = image.astype(np.float64)
    padded_horizontal = np.pad(source, ((0, 0), (radius, radius)), mode="reflect")
    horizontal = np.zeros_like(source)
    for offset, weight in enumerate(kernel):
        horizontal += weight * padded_horizontal[:, offset:offset + image.shape[1]]

    padded_vertical = np.pad(horizontal, ((radius, radius), (0, 0)), mode="reflect")
    output = np.zeros_like(source)
    for offset, weight in enumerate(kernel):
        output += weight * padded_vertical[offset:offset + image.shape[0], :]
    return output


def _gaussian_filter(image: np.ndarray, kernel_size: int, sigma: float) -> np.ndarray:
    """Apply separable Gaussian filtering to a 2D NumPy image."""
    largest_odd = max(1, 2 * min(image.shape) - 1)
    kernel_size = min(kernel_size, largest_odd)
    if kernel_size % 2 == 0:
        kernel_size = max(1, kernel_size - 1)
    if kernel_size == 1:
        return image.astype(np.float64)
    kernel = _gaussian_kernel(kernel_size, sigma)
    return _separable_convolve(image, kernel)


def _median_filter(image: np.ndarray, kernel_size: int) -> np.ndarray:
    """Apply a border-reflecting median filter using NumPy neighborhoods."""
    largest_odd = max(1, 2 * min(image.shape) - 1)
    kernel_size = min(kernel_size, largest_odd)
    if kernel_size % 2 == 0:
        kernel_size = max(1, kernel_size - 1)
    if kernel_size == 1:
        return image.copy()
    radius = kernel_size // 2
    padded = np.pad(image, ((radius, radius), (radius, radius)), mode="reflect")
    windows = np.lib.stride_tricks.sliding_window_view(
        padded, (kernel_size, kernel_size)
    )
    return np.median(windows, axis=(-2, -1)).clip(0, 255).astype(np.uint8)
