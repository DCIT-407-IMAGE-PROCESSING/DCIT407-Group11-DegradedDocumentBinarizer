"""Image input/output helpers.

Role #1: Data and I/O.

Project-wide conventions
------------------------
- Grayscale image: 2D uint8 array (values 0-255).
- Binary image: 2D uint8 array with only two values,
  0 = text (black) and 255 = background (white).
- Ground truth uses the same binary convention.

Pairing rule (see data/README.md)
---------------------------------
Each image ``<name>.<ext>`` has its ground truth next to it, in the same folder,
named ``<name>_gt.<ext>``. The two files may use different formats
(for example ``H01.bmp`` and ``H01_gt.tiff``).

Implementation notes
--------------------
Files are read with ``np.fromfile`` + ``cv2.imdecode`` and written with
``cv2.imencode`` + ``ndarray.tofile`` rather than ``cv2.imread`` / ``cv2.imwrite``.
The result is the same, but this also works for Windows paths that contain
non-ASCII characters, which ``cv2.imread`` cannot open (it just returns None).
"""
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np

# File extensions treated as images when searching a folder (lower case).
IMAGE_EXTENSIONS = (".png", ".bmp", ".tif", ".tiff", ".jpg", ".jpeg")

# Suffix that marks a ground-truth file: "<name>_gt.<ext>".
GT_SUFFIX = "_gt"


def _check_file(path: Path) -> None:
    """Raise FileNotFoundError if ``path`` does not point to an existing file."""
    if not path.is_file():
        raise FileNotFoundError("Image file not found: %s" % path)


def load_gray(path) -> np.ndarray:
    """Load an image from disk and return it as a 2D uint8 grayscale array.

    Colour images (BGR or BGRA) are converted to grayscale and 16-bit images are
    scaled down to 8 bits, so the result always follows the project convention.

    Args:
        path: path to the image file (str or pathlib.Path).

    Returns:
        2D numpy array of dtype uint8 with values 0-255.

    Raises:
        FileNotFoundError: if the file does not exist.
        ValueError: if the file exists but cannot be decoded as an image.
    """
    path = Path(path)
    _check_file(path)

    # Read the raw bytes, then let OpenCV decode them. IMREAD_GRAYSCALE converts
    # colour to gray (0.299 R + 0.587 G + 0.114 B), drops any alpha channel and
    # reduces 16-bit data to 8-bit uint8.
    raw = np.fromfile(str(path), dtype=np.uint8)
    gray = cv2.imdecode(raw, cv2.IMREAD_GRAYSCALE)
    if gray is None:
        raise ValueError("Could not decode image (unsupported or corrupt file): %s" % path)
    return gray


def load_ground_truth(path, threshold: int = 127, invert: bool = False) -> np.ndarray:
    """Load a ground-truth image and return a binary uint8 array (0 = text, 255 = background).

    The image is loaded as grayscale and thresholded so that the output has
    exactly two values: pixels above ``threshold`` become 255 (background) and
    the rest become 0 (text). DIBCO ground truth stores text as black, so the
    default needs no inversion (the per-year check is recorded in data/README.md).

    Args:
        path: path to the ground-truth file (str or pathlib.Path).
        threshold: gray level that separates text from background (default 127).
        invert: set to True for a ground truth that stores text as white;
            the output is then flipped so that text is still 0.

    Returns:
        2D numpy array of dtype uint8 containing only 0 and 255.

    Raises:
        FileNotFoundError: if the file does not exist.
        ValueError: if the file cannot be decoded as an image.
    """
    gray = load_gray(path)
    is_background = gray > threshold
    if invert:
        is_background = ~is_background
    # True -> 255 (background), False -> 0 (text)
    return np.where(is_background, 255, 0).astype(np.uint8)


def load_pair(image_path, gt_path) -> Tuple[np.ndarray, np.ndarray]:
    """Load an image and its ground truth. Returns (gray, ground_truth).

    Args:
        image_path: path to the document image.
        gt_path: path to its ground-truth image.

    Returns:
        Tuple (gray, ground_truth): two 2D uint8 arrays of the same shape.
        ``gray`` has values 0-255; ``ground_truth`` only 0 (text) and 255 (background).

    Raises:
        FileNotFoundError: if either file does not exist.
        ValueError: if a file cannot be decoded, or the two shapes differ.
    """
    gray = load_gray(image_path)
    ground_truth = load_ground_truth(gt_path)
    if gray.shape != ground_truth.shape:
        raise ValueError(
            "Image and ground truth have different shapes: %s %s vs %s %s"
            % (Path(image_path).name, gray.shape, Path(gt_path).name, ground_truth.shape)
        )
    return gray, ground_truth


def _is_image_file(path: Path) -> bool:
    """Return True if ``path`` is a file with one of the supported image extensions."""
    return path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS


def _is_gt_file(path: Path) -> bool:
    """Return True if the file name follows the ground-truth rule "<name>_gt.<ext>"."""
    return path.stem.lower().endswith(GT_SUFFIX)


def _find_gt_for(image_path: Path) -> Optional[Path]:
    """Return the ground-truth file that belongs to ``image_path``, or None if missing.

    Looks in the same folder for "<name>_gt" with any supported extension.
    If there are several candidates, one with the same extension as the image
    is preferred; otherwise the first one in alphabetical order is used.
    """
    wanted_stem = (image_path.stem + GT_SUFFIX).lower()
    candidates = sorted(
        p for p in image_path.parent.iterdir()
        if _is_image_file(p) and p.stem.lower() == wanted_stem
    )
    if not candidates:
        return None
    for candidate in candidates:
        if candidate.suffix.lower() == image_path.suffix.lower():
            return candidate
    return candidates[0]


def list_image_pairs(data_dir) -> List[Tuple[Path, Path]]:
    """Find all (image_path, ground_truth_path) pairs inside data_dir.

    Searches ``data_dir`` and all its subfolders (so ``data/dibco`` with one
    folder per year works as well as the flat ``data/samples``). An image is
    paired with the file named "<name>_gt.<ext>" in the same folder; images
    without a ground truth are skipped.

    Args:
        data_dir: folder to search (str or pathlib.Path).

    Returns:
        List of (image_path, gt_path) tuples of pathlib.Path, sorted by image path.
        Empty if the folder contains no complete pairs.

    Raises:
        FileNotFoundError: if ``data_dir`` does not exist or is not a folder.
    """
    data_dir = Path(data_dir)
    if not data_dir.is_dir():
        raise FileNotFoundError("Data folder not found: %s" % data_dir)

    pairs = []
    for image_path in sorted(data_dir.rglob("*")):
        # Only consider image files that are not themselves ground truth.
        if not _is_image_file(image_path) or _is_gt_file(image_path):
            continue
        gt_path = _find_gt_for(image_path)
        if gt_path is not None:
            pairs.append((image_path, gt_path))
    return pairs


def save_image(path, image: np.ndarray) -> None:
    """Save an image array to disk, creating parent folders if needed.

    The file format is chosen from the extension (e.g. ".png"). Boolean arrays
    are saved as 0/255 so binary masks can be written directly.

    Args:
        path: output file path (str or pathlib.Path), including the extension.
        image: 2D (grayscale) or 3D (BGR colour) numpy array of dtype uint8 or bool.

    Raises:
        TypeError: if ``image`` is not a numpy array of dtype uint8 or bool.
        ValueError: if the path has no extension or OpenCV cannot encode the image.
    """
    path = Path(path)
    if not isinstance(image, np.ndarray):
        raise TypeError("image must be a numpy array, got %s" % type(image).__name__)
    if image.dtype == bool:
        image = np.where(image, 255, 0).astype(np.uint8)
    if image.dtype != np.uint8:
        raise TypeError("image must have dtype uint8 (or bool), got %s" % image.dtype)
    if not path.suffix:
        raise ValueError("Output path needs a file extension such as .png: %s" % path)

    path.parent.mkdir(parents=True, exist_ok=True)
    ok, encoded = cv2.imencode(path.suffix, image)
    if not ok:
        raise ValueError("OpenCV could not encode the image as %s: %s" % (path.suffix, path))
    encoded.tofile(str(path))
