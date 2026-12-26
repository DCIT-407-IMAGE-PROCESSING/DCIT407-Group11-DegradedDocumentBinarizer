"""Tests for src/metrics.py (Role #8: Metrics).

Run from the repository root:  pytest tests/
"""
import math

import numpy as np
import pytest
from skimage.metrics import peak_signal_noise_ratio

from src.metrics import (
    f_measure,
    iou,
    pixel_accuracy,
    precision_recall,
    psnr,
    time_method,
)


def test_hand_checked_3x3_counts():
    """Verify TP, FP, FN, Precision, Recall, F-measure, IoU, accuracy, and PSNR on a 3x3 array."""
    # gt:   4 text pixels (0), 5 background pixels (255)
    # pred: 3 TP, 1 FP, 1 FN, 4 TN
    gt = np.array(
        [
            [0, 0, 255],
            [0, 255, 255],
            [0, 255, 255],
        ],
        dtype=np.uint8,
    )
    pred = np.array(
        [
            [0, 0, 0],
            [0, 255, 255],
            [255, 255, 255],
        ],
        dtype=np.uint8,
    )

    p, r = precision_recall(pred, gt)
    assert math.isclose(p, 0.75)
    assert math.isclose(r, 0.75)
    assert math.isclose(f_measure(pred, gt), 0.75)
    assert math.isclose(iou(pred, gt), 0.6)
    assert math.isclose(pixel_accuracy(pred, gt), 7.0 / 9.0)
    assert math.isclose(psnr(pred, gt), 10.0 * math.log10(4.5), rel_tol=1e-12)


def test_identical_images():
    img = np.array([[0, 255], [255, 0]], dtype=np.uint8)
    assert precision_recall(img, img) == (1.0, 1.0)
    assert f_measure(img, img) == 1.0
    assert iou(img, img) == 1.0
    assert pixel_accuracy(img, img) == 1.0
    assert math.isinf(psnr(img, img))


def test_inverted_images():
    gt = np.array([[0, 255], [255, 0]], dtype=np.uint8)
    pred = (255 - gt).astype(np.uint8)
    assert precision_recall(pred, gt) == (0.0, 0.0)
    assert f_measure(pred, gt) == 0.0
    assert iou(pred, gt) == 0.0
    assert pixel_accuracy(pred, gt) == 0.0
    assert math.isclose(psnr(pred, gt), 0.0, abs_tol=1e-12)


def test_division_by_zero_edge_cases():
    gt_with_text = np.array([[0, 255], [255, 255]], dtype=np.uint8)
    all_white = np.full((2, 2), 255, dtype=np.uint8)

    # Nothing predicted as text when ground truth has text.
    assert precision_recall(all_white, gt_with_text) == (0.0, 0.0)
    assert f_measure(all_white, gt_with_text) == 0.0
    assert iou(all_white, gt_with_text) == 0.0

    # Text predicted when ground truth is completely blank.
    assert precision_recall(gt_with_text, all_white) == (0.0, 0.0)
    assert f_measure(gt_with_text, all_white) == 0.0
    assert iou(gt_with_text, all_white) == 0.0

    # Both images completely blank (no text in pred or gt).
    assert precision_recall(all_white, all_white) == (1.0, 1.0)
    assert f_measure(all_white, all_white) == 1.0
    assert iou(all_white, all_white) == 1.0


@pytest.mark.parametrize(
    "pred,gt",
    [
        (np.zeros((2, 2), dtype=np.uint8), np.zeros((3, 3), dtype=np.uint8)),
        (np.array([[0, 128], [255, 0]], dtype=np.uint8), np.zeros((2, 2), dtype=np.uint8)),
        (np.zeros((2, 2, 1), dtype=np.uint8), np.zeros((2, 2, 1), dtype=np.uint8)),
    ],
)
def test_invalid_inputs_raise_value_error(pred, gt):
    with pytest.raises(ValueError):
        precision_recall(pred, gt)
    with pytest.raises(ValueError):
        psnr(pred, gt)


def test_psnr_matches_skimage():
    rng = np.random.default_rng(42)
    for _ in range(5):
        gt = rng.choice(np.array([0, 255], dtype=np.uint8), size=(64, 64))
        pred = rng.choice(np.array([0, 255], dtype=np.uint8), size=(64, 64))
        ours = psnr(pred, gt)
        ref = peak_signal_noise_ratio(gt, pred, data_range=255)
        assert math.isclose(ours, ref, rel_tol=1e-12)


def test_time_method_returns_result_and_elapsed():
    def add(a, b):
        return a + b

    result, elapsed = time_method(add, 2, 3)
    assert result == 5
    assert elapsed >= 0.0
