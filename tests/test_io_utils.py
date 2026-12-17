"""Tests for src/io_utils.py (Role #1: Data and I/O).

Most tests build small synthetic images in a temporary folder, so they do not
depend on the dataset. The last test checks the real sample pairs in
data/samples/ and is skipped if that folder has no pairs.
Run from the repository root:  pytest tests/
"""
from pathlib import Path

import cv2
import numpy as np
import pytest

from src.io_utils import (
    list_image_pairs,
    load_gray,
    load_ground_truth,
    load_pair,
    save_image,
)

SAMPLES_DIR = Path(__file__).resolve().parents[1] / "data" / "samples"


def write(path: Path, image: np.ndarray) -> Path:
    """Write ``image`` to ``path`` with OpenCV (independent of save_image) and return the path."""
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, buf = cv2.imencode(path.suffix, image)
    assert ok
    buf.tofile(str(path))
    return path


def gradient(h: int = 20, w: int = 30) -> np.ndarray:
    """A deterministic 2D uint8 test image with many different gray levels."""
    return (np.arange(h * w).reshape(h, w) % 256).astype(np.uint8)


# ---------------------------------------------------------------- load_gray

def test_load_gray_returns_2d_uint8_unchanged(tmp_path):
    image = gradient()
    gray = load_gray(write(tmp_path / "g.png", image))
    assert gray.dtype == np.uint8 and gray.ndim == 2
    np.testing.assert_array_equal(gray, image)  # PNG is lossless


def test_load_gray_converts_colour_to_gray(tmp_path):
    bgr = np.zeros((10, 12, 3), dtype=np.uint8)
    bgr[..., 2] = 255  # pure red (OpenCV stores channels as B, G, R)
    gray = load_gray(write(tmp_path / "red.png", bgr))
    assert gray.shape == (10, 12) and gray.dtype == np.uint8
    # 0.299 * 255 = 76.2 -> 76
    assert abs(int(gray[0, 0]) - 76) <= 1


def test_load_gray_handles_16bit(tmp_path):
    image16 = np.full((5, 5), 65535, dtype=np.uint16)
    gray = load_gray(write(tmp_path / "deep.png", image16))
    assert gray.dtype == np.uint8 and gray.max() == 255


def test_load_gray_accepts_str_path(tmp_path):
    path = write(tmp_path / "g.bmp", gradient())
    assert load_gray(str(path)).shape == (20, 30)


def test_load_gray_missing_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_gray(tmp_path / "does_not_exist.png")


def test_load_gray_corrupt_file_raises(tmp_path):
    bad = tmp_path / "bad.png"
    bad.write_bytes(b"this is not an image")
    with pytest.raises(ValueError):
        load_gray(bad)


# -------------------------------------------------------- load_ground_truth

def test_load_ground_truth_is_strictly_binary(tmp_path):
    gt = load_ground_truth(write(tmp_path / "gt.png", gradient()))
    assert gt.dtype == np.uint8
    assert set(np.unique(gt)) <= {0, 255}


def test_load_ground_truth_threshold_rule(tmp_path):
    image = np.array([[0, 100, 127, 128, 200, 255]], dtype=np.uint8)
    gt = load_ground_truth(write(tmp_path / "gt.png", image))
    # <= 127 -> text (0), > 127 -> background (255)
    np.testing.assert_array_equal(gt, [[0, 0, 0, 255, 255, 255]])


def test_load_ground_truth_keeps_dark_text_as_zero(tmp_path):
    page = np.full((10, 10), 255, dtype=np.uint8)
    page[4:6, 2:8] = 0  # a black "stroke" on white
    gt = load_ground_truth(write(tmp_path / "gt.png", page))
    assert (gt[4:6, 2:8] == 0).all() and gt[0, 0] == 255


def test_load_ground_truth_three_channel_bmp(tmp_path):
    """DIBCO 2017 stores its ground truth as 3-channel BMP; it must still load as 2D 0/255."""
    page = np.full((10, 10, 3), 255, dtype=np.uint8)
    page[2:4, 1:9] = 0
    gt = load_ground_truth(write(tmp_path / "1_gt.bmp", page))
    assert gt.shape == (10, 10)
    assert (gt[2:4, 1:9] == 0).all() and (gt[5:] == 255).all()


def test_load_ground_truth_invert_option(tmp_path):
    page = np.zeros((10, 10), dtype=np.uint8)
    page[4:6, 2:8] = 255  # white text on black (inverted convention)
    gt = load_ground_truth(write(tmp_path / "gt.png", page), invert=True)
    assert (gt[4:6, 2:8] == 0).all() and gt[0, 0] == 255


# ---------------------------------------------------------------- load_pair

def test_load_pair_returns_matching_arrays(tmp_path):
    img = write(tmp_path / "a.png", gradient())
    gt = write(tmp_path / "a_gt.png", gradient())
    gray, truth = load_pair(img, gt)
    assert gray.shape == truth.shape == (20, 30)
    assert gray.dtype == truth.dtype == np.uint8
    assert set(np.unique(truth)) <= {0, 255}


def test_load_pair_shape_mismatch_raises(tmp_path):
    img = write(tmp_path / "a.png", gradient(20, 30))
    gt = write(tmp_path / "a_gt.png", gradient(21, 30))
    with pytest.raises(ValueError, match="different shapes"):
        load_pair(img, gt)


# --------------------------------------------------------- list_image_pairs

def test_list_image_pairs_finds_sorted_pairs(tmp_path):
    for name in ["b", "a", "c"]:
        write(tmp_path / ("%s.png" % name), gradient())
        write(tmp_path / ("%s_gt.png" % name), gradient())
    write(tmp_path / "lonely.png", gradient())          # no ground truth -> skipped
    (tmp_path / "notes.txt").write_text("not an image")  # not an image -> ignored

    pairs = list_image_pairs(tmp_path)
    assert [(i.name, g.name) for i, g in pairs] == [
        ("a.png", "a_gt.png"), ("b.png", "b_gt.png"), ("c.png", "c_gt.png"),
    ]
    assert all(isinstance(p, Path) for pair in pairs for p in pair)


def test_list_image_pairs_mixed_formats_and_subfolders(tmp_path):
    write(tmp_path / "2009" / "H01.bmp", gradient())
    write(tmp_path / "2009" / "H01_gt.tiff", gradient())
    write(tmp_path / "2017" / "1.bmp", gradient())
    write(tmp_path / "2017" / "1_gt.bmp", gradient())
    pairs = list_image_pairs(str(tmp_path))
    assert [(i.parent.name, i.name, g.name) for i, g in pairs] == [
        ("2009", "H01.bmp", "H01_gt.tiff"),
        ("2017", "1.bmp", "1_gt.bmp"),
    ]


def test_list_image_pairs_empty_and_missing(tmp_path):
    assert list_image_pairs(tmp_path) == []
    with pytest.raises(FileNotFoundError):
        list_image_pairs(tmp_path / "nope")


# --------------------------------------------------------------- save_image

def test_save_image_creates_folders_and_roundtrips(tmp_path):
    out = tmp_path / "new" / "deeper" / "out.png"
    image = gradient()
    save_image(out, image)
    assert out.is_file()
    np.testing.assert_array_equal(load_gray(out), image)


def test_save_image_bool_mask(tmp_path):
    mask = np.zeros((4, 4), dtype=bool)
    mask[0, 0] = True
    out = tmp_path / "mask.png"
    save_image(str(out), mask)
    saved = load_gray(out)
    assert saved[0, 0] == 255 and saved[1, 1] == 0


def test_save_image_rejects_bad_input(tmp_path):
    with pytest.raises(TypeError):
        save_image(tmp_path / "f.png", np.zeros((3, 3), dtype=np.float64))
    with pytest.raises(TypeError):
        save_image(tmp_path / "l.png", [[0, 255]])
    with pytest.raises(ValueError):
        save_image(tmp_path / "no_extension", np.zeros((3, 3), dtype=np.uint8))


# ------------------------------------------------------ real sample images

def test_sample_pairs_load_correctly():
    """Every pair in data/samples/ loads with matching shapes and a binary ground truth."""
    pairs = list_image_pairs(SAMPLES_DIR)
    if not pairs:
        pytest.skip("no sample pairs in data/samples/")
    for image_path, gt_path in pairs:
        gray, gt = load_pair(image_path, gt_path)
        assert gray.ndim == 2 and gray.dtype == np.uint8, image_path.name
        assert gt.shape == gray.shape, image_path.name
        assert set(np.unique(gt)) <= {0, 255}, gt_path.name
        # Text is the minority class on a document page: if most pixels are 0,
        # the ground truth was loaded with the wrong polarity.
        assert (gt == 0).mean() < 0.5, "%s looks inverted" % gt_path.name
