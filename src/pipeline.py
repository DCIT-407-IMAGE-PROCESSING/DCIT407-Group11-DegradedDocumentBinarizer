"""Chains load -> preprocess -> binarize -> postprocess -> evaluate.

Role #9: Pipeline and experiments.
"""
from pathlib import Path
from typing import Callable, Dict, List, Optional

import numpy as np

from src import metrics
from src.io_utils import load_pair
from src.thresholding import get_method


def run_method(name: str, gray: np.ndarray, **params) -> np.ndarray:
    """Binarize `gray` with the registered method `name`."""
    return get_method(name)(gray, **params)


def evaluate(pred: np.ndarray, gt: np.ndarray) -> Dict[str, float]:
    """Score one prediction against its ground truth. Returns a dict of metric values."""
    precision, recall = metrics.precision_recall(pred, gt)
    return {
        "precision": precision,
        "recall": recall,
        "f_measure": metrics.f_measure(pred, gt),
        "psnr": metrics.psnr(pred, gt),
    }


def _check_output(name: str, pred: np.ndarray, gray: np.ndarray) -> None:
    """Raise ValueError naming the method if its output breaks the project contract."""
    if not isinstance(pred, np.ndarray) or pred.dtype != np.uint8:
        kind = getattr(pred, "dtype", type(pred).__name__)
        raise ValueError("Method '%s' must return a uint8 array, got %s" % (name, kind))
    if pred.shape != gray.shape:
        raise ValueError(
            "Method '%s' changed the image shape: %s -> %s" % (name, gray.shape, pred.shape)
        )
    if not np.all((pred == 0) | (pred == 255)):
        raise ValueError("Method '%s' must return only 0 (text) and 255 (background)" % name)


def run_on_image(
    image_path,
    gt_path,
    method_names: List[str],
    params: Optional[Dict[str, dict]] = None,
    preprocess: Optional[Callable] = None,
    postprocess: Optional[Callable] = None,
) -> List[dict]:
    """Run each method on one image, evaluate against the ground truth, time it.

    Methods that are still stubs (they raise NotImplementedError) are skipped.

    Args:
        image_path: path to the document image.
        gt_path: path to its ground truth.
        method_names: names from src.thresholding.METHODS.
        params: optional settings per method, e.g. {"sauvola": {"window": 25, "k": 0.2}}.
        preprocess: optional function applied to the gray image before thresholding.
        postprocess: optional function applied to the binary image after thresholding.

    Returns:
        One dict per method: image, method, params, metrics, seconds.
        `seconds` covers the thresholding step only, so methods are compared fairly.
    """
    params = params or {}
    gray, gt = load_pair(image_path, gt_path)
    if preprocess is not None:
        gray = preprocess(gray)

    results = []
    for name in method_names:
        method_params = params.get(name, {})
        try:
            pred, seconds = metrics.time_method(run_method, name, gray, **method_params)
        except NotImplementedError:
            continue  # this method has not been written yet
        _check_output(name, pred, gray)
        if postprocess is not None:
            pred = postprocess(pred)

        row = {"image": Path(image_path).stem, "method": name, "params": str(method_params)}
        row.update(evaluate(pred, gt))
        row["seconds"] = seconds
        results.append(row)
    return results