"""Tests for src/preprocessing.py (Role #2: Preprocessing).

Run from the repository root:  py -m pytest tests/
"""
import cv2
import numpy as np
import pytest

from src.preprocessing import denoise, normalize_background, to_gray


def random_gray(h=60, w=80):
    """A repeatable random 2D uint8 image."""
    return np.random.default_rng(0).integers(0, 256, (h, w), dtype=np.uint8)


def test_to_gray_matches_opencv():
    bgr = np.random.default_rng(0).integers(0, 256, (40, 50, 3), dtype=np.uint8)
    expected = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    difference = np.abs(to_gray(bgr).astype(int) - expected.astype(int))
    assert difference.max() <= 1


@pytest.mark.parametrize("value, dtype", [(32768, np.uint16), (0.5, np.float64)])
def test_to_gray_scales_2d_and_colour_the_same(value, dtype):
    flat = to_gray(np.full((4, 4), value, dtype=dtype))
    colour = to_gray(np.full((4, 4, 3), value, dtype=dtype))
    np.testing.assert_array_equal(flat, colour)
    assert flat[0, 0] == 128


def test_median_matches_opencv_away_from_border():
    gray = random_gray()
    result = denoise(gray, method="median", kernel_size=3)
    expected = cv2.medianBlur(gray, 3)
    np.testing.assert_array_equal(result[1:-1, 1:-1], expected[1:-1, 1:-1])


@pytest.mark.parametrize("step", [denoise, normalize_background])
def test_steps_keep_shape_dtype_and_input(step):
    gray = random_gray()
    original = gray.copy()
    result = step(gray)
    assert result.shape == gray.shape and result.dtype == np.uint8
    np.testing.assert_array_equal(gray, original)


def test_normalize_background_flattens_shading():
    page = np.tile(np.linspace(220, 80, 300), (200, 1)).astype(np.uint8)
    result = normalize_background(page)
    left, right = page[:, 60].mean(), page[:, 240].mean()
    new_left, new_right = result[:, 60].mean(), result[:, 240].mean()
    assert abs(new_left - new_right) < abs(left - right) / 2


def test_denoise_rejects_unknown_method():
    with pytest.raises(ValueError):
        denoise(random_gray(), method="unknown")