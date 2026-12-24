"""Cleanup steps applied after thresholding.

Role #3: Postprocessing.
All functions take and return binary uint8 arrays (0 = text, 255 = background).
The input array is never modified.
"""

import numpy as np


def _check_binary(binary):
    """Raise ValueError unless binary is a 2D uint8 array of only 0 and 255."""
    if not isinstance(binary, np.ndarray) or binary.ndim != 2 or binary.dtype != np.uint8:
        raise ValueError("binary must be a 2D uint8 array")
    if not np.all((binary == 0) | (binary == 255)):
        raise ValueError("binary must contain only 0 and 255")


def remove_small_components(binary: np.ndarray, min_size: int = 10) -> np.ndarray:
    """Remove 8-connected groups of text pixels smaller than min_size pixels.

    Each group is found with a flood fill. Groups of exactly min_size stay.
    """
    _check_binary(binary)
    height, width = binary.shape
    out = binary.copy()
    unvisited = binary == 0  # True for text pixels not yet labelled

    for start_y, start_x in zip(*np.nonzero(unvisited)):
        if not unvisited[start_y, start_x]:
            continue
        unvisited[start_y, start_x] = False
        component = [(start_y, start_x)]
        # The list grows while we walk it, so it serves as the fill queue.
        for y, x in component:
            for ny in range(max(y - 1, 0), min(y + 2, height)):
                for nx in range(max(x - 1, 0), min(x + 2, width)):
                    if unvisited[ny, nx]:
                        unvisited[ny, nx] = False
                        component.append((ny, nx))
        if len(component) < min_size:
            rows, cols = zip(*component)
            out[rows, cols] = 255
    return out


def _filter(mask, size, combine, pad_value):
    """Combine each size x size neighbourhood of a boolean mask.

    combine=np.any dilates the mask; combine=np.all erodes it.
    """
    padded = np.pad(mask, size // 2, constant_values=pad_value)
    windows = np.lib.stride_tricks.sliding_window_view(padded, (size, size))
    return combine(windows, axis=(2, 3))


def _dilate(mask, size):
    """Grow the True (text) regions."""
    return _filter(mask, size, np.any, False)


def _erode(mask, size):
    """Shrink the True (text) regions; the image border does not erode them."""
    return _filter(mask, size, np.all, True)


def morphological_cleanup(binary: np.ndarray, **params) -> np.ndarray:
    """Apply opening and then closing to the text pixels.

    Optional parameters:
    open_size:  square kernel for opening (removes specks and thin lines).
    close_size: square kernel for closing (fills small gaps and holes).
    Sizes must be odd; 0 or 1 skips that step. Opening is off by default
    because it can erase thin strokes.
    """
    open_size = params.pop("open_size", 0)
    close_size = params.pop("close_size", 3)
    if params:
        raise TypeError("unknown parameters: " + ", ".join(params))
    _check_binary(binary)
    for size in (open_size, close_size):
        if size < 0 or (size > 1 and size % 2 == 0):
            raise ValueError("kernel sizes must be 0 or odd")

    text = binary == 0
    if open_size > 1:
        text = _dilate(_erode(text, open_size), open_size)
    if close_size > 1:
        text = _erode(_dilate(text, close_size), close_size)
    return np.where(text, 0, 255).astype(np.uint8)