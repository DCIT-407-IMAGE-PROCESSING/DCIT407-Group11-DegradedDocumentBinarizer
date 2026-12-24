"""Evaluation metrics. Every method is scored by this same code.

Role #8: Metrics.

Inputs are binary uint8 arrays (0 = text, 255 = background). "Positive" means a TEXT pixel (value 0).
"""
import time
from typing import Callable, Tuple

import numpy as np


def _validate_binary_pair(pred: np.ndarray, gt: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Validate that pred and gt are 2D arrays of matching shape with values in {0, 255}."""
    pred_arr = np.asarray(pred)
    gt_arr = np.asarray(gt)
    if pred_arr.ndim != 2 or gt_arr.ndim != 2:
        raise ValueError(
            f"Expected 2D arrays, got pred.ndim={pred_arr.ndim}, gt.ndim={gt_arr.ndim}."
        )
    if pred_arr.shape != gt_arr.shape:
        raise ValueError(
            f"Shape mismatch: pred {pred_arr.shape} vs gt {gt_arr.shape}."
        )
    if not (
        np.all((pred_arr == 0) | (pred_arr == 255))
        and np.all((gt_arr == 0) | (gt_arr == 255))
    ):
        raise ValueError("Binary images must contain only 0 (text) and 255 (background).")
    return pred_arr, gt_arr


def precision_recall(pred: np.ndarray, gt: np.ndarray) -> Tuple[float, float]:
    """Return (precision, recall) for text pixels. Precision = TP/(TP+FP), Recall = TP/(TP+FN).

    Text pixels (value 0) are treated as the positive class.
    Division-by-zero handling:
        - If TP + FP == 0 (no predicted text): precision is 1.0 when TP + FN == 0
          (both images are blank/all-white), and 0.0 otherwise.
        - If TP + FN == 0 (no ground-truth text): recall is 1.0 when TP + FP == 0,
          and 0.0 otherwise.
    """
    pred_arr, gt_arr = _validate_binary_pair(pred, gt)

    # Text pixels (value 0) are the positive class per repo convention.
    pred_text = pred_arr == 0
    gt_text = gt_arr == 0

    tp = int(np.sum(pred_text & gt_text))
    fp = int(np.sum(pred_text & ~gt_text))
    fn = int(np.sum(~pred_text & gt_text))

    if tp + fp == 0:
        precision = 1.0 if tp + fn == 0 else 0.0
    else:
        precision = tp / (tp + fp)

    if tp + fn == 0:
        recall = 1.0 if tp + fp == 0 else 0.0
    else:
        recall = tp / (tp + fn)

    return float(precision), float(recall)


def f_measure(pred: np.ndarray, gt: np.ndarray) -> float:
    """Return F-measure = 2 * P * R / (P + R) for text pixels (value 0).

    Returns 0.0 when precision + recall == 0 to avoid division by zero.
    """
    precision, recall = precision_recall(pred, gt)
    if precision + recall == 0.0:
        return 0.0
    return float(2.0 * precision * recall / (precision + recall))


def psnr(pred: np.ndarray, gt: np.ndarray) -> float:
    """Return PSNR = 10 * log10(255^2 / MSE) computed on the {0, 255} arrays.

    Returns float('inf') when MSE == 0 (identical images).
    """
    pred_arr, gt_arr = _validate_binary_pair(pred, gt)

    # Cast to float64 before subtracting to avoid uint8 underflow/wraparound.
    diff = pred_arr.astype(np.float64) - gt_arr.astype(np.float64)
    mse = float(np.mean(diff ** 2))
    if mse == 0.0:
        return float("inf")
    return float(10.0 * np.log10((255.0 ** 2) / mse))


def iou(pred: np.ndarray, gt: np.ndarray) -> float:
    """Return Intersection over Union (IoU = TP / (TP + FP + FN)) for text pixels (value 0).

    Returns 1.0 when both pred and gt contain no text pixels (union == 0).
    """
    pred_arr, gt_arr = _validate_binary_pair(pred, gt)
    pred_text = pred_arr == 0
    gt_text = gt_arr == 0

    intersection = int(np.sum(pred_text & gt_text))
    union = int(np.sum(pred_text | gt_text))
    if union == 0:
        return 1.0
    return float(intersection / union)


def pixel_accuracy(pred: np.ndarray, gt: np.ndarray) -> float:
    """Return overall pixel accuracy: fraction of pixels where pred == gt."""
    pred_arr, gt_arr = _validate_binary_pair(pred, gt)
    return float(np.mean(pred_arr == gt_arr))


def time_method(func: Callable, *args, **kwargs):
    """Run func(*args, **kwargs) and return (result, elapsed_seconds)."""
    start = time.perf_counter()
    result = func(*args, **kwargs)
    return result, time.perf_counter() - start
