"""Tests for src/postprocessing.py (Role #3)."""
import numpy as np

from src.postprocessing import morphological_cleanup, remove_small_components


def blank():
    return np.full((12, 12), 255, np.uint8)


def test_removes_only_groups_below_min_size():
    image = blank()
    image[1, 1] = 0          # speck of 1 pixel
    image[5:7, 5:7] = 0      # block of 4 pixels
    before = image.copy()
    out = remove_small_components(image, min_size=4)
    assert out[1, 1] == 255 and np.all(out[5:7, 5:7] == 0)
    assert np.array_equal(image, before)


def test_diagonal_pixels_are_one_group():
    image = blank()
    for i in range(4):
        image[i + 2, i + 2] = 0
    assert np.array_equal(remove_small_components(image, min_size=4), image)


def test_closing_fills_gap_and_opening_removes_speck():
    gap = blank()
    gap[4:7, 1:5] = 0
    gap[4:7, 6:11] = 0
    assert morphological_cleanup(gap)[5, 5] == 0
    speck = blank()
    speck[5, 5] = 0
    assert np.all(morphological_cleanup(speck, open_size=3, close_size=0) == 255)


def test_output_stays_binary():
    image = np.where(np.random.default_rng(0).random((20, 30)) < 0.3, 0, 255).astype(np.uint8)
    for out in (remove_small_components(image), morphological_cleanup(image)):
        assert out.dtype == np.uint8 and out.shape == image.shape
        assert set(np.unique(out)) <= {0, 255}