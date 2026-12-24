"""Tests for src/pipeline.py (Role #9: Pipeline and experiments).

They use small fake methods, so they pass even while the real methods are stubs.
Run from the repository root:  py -m pytest tests/
"""
import numpy as np
import pytest

from src.io_utils import save_image
from src.pipeline import evaluate, run_on_image
from src.thresholding import METHODS


def simple_threshold(gray, threshold=128):
    """A working method that follows the contract."""
    return np.where(gray < threshold, 0, 255).astype(np.uint8)


def unfinished(gray):
    """A method that is still a stub."""
    raise NotImplementedError


@pytest.fixture
def pair(tmp_path):
    """Save a small page (text = 50, paper = 200) and its ground truth."""
    gt = np.full((20, 30), 255, dtype=np.uint8)
    gt[5:8, 4:20] = 0
    page = np.where(gt == 0, 50, 200).astype(np.uint8)
    save_image(tmp_path / "page.png", page)
    save_image(tmp_path / "page_gt.png", gt)
    return tmp_path / "page.png", tmp_path / "page_gt.png"


def test_evaluate_perfect_prediction():
    gt = np.full((10, 10), 255, dtype=np.uint8)
    gt[2:4, 2:8] = 0
    scores = evaluate(gt, gt)
    assert scores["precision"] == scores["recall"] == scores["f_measure"] == 1.0
    assert scores["psnr"] == float("inf")


def test_run_on_image_returns_one_row_per_method(pair, monkeypatch):
    monkeypatch.setitem(METHODS, "simple", simple_threshold)
    rows = run_on_image(str(pair[0]), str(pair[1]), ["simple"])
    assert len(rows) == 1
    assert rows[0]["image"] == "page" and rows[0]["method"] == "simple"
    assert rows[0]["f_measure"] == 1.0 and rows[0]["seconds"] >= 0


def test_unfinished_methods_are_skipped(pair, monkeypatch):
    monkeypatch.setitem(METHODS, "simple", simple_threshold)
    monkeypatch.setitem(METHODS, "unfinished", unfinished)
    rows = run_on_image(*pair, ["unfinished", "simple"])
    assert [row["method"] for row in rows] == ["simple"]


def test_params_reach_the_method(pair, monkeypatch):
    monkeypatch.setitem(METHODS, "simple", simple_threshold)
    # Nothing is darker than 10, so no text is found and recall is 0.
    rows = run_on_image(*pair, ["simple"], params={"simple": {"threshold": 10}})
    assert rows[0]["recall"] == 0.0


def test_preprocess_and_postprocess_are_applied(pair, monkeypatch):
    monkeypatch.setitem(METHODS, "simple", simple_threshold)
    # Inverting the page before and the result after must cancel out.
    rows = run_on_image(
        *pair, ["simple"], preprocess=lambda g: 255 - g, postprocess=lambda b: 255 - b
    )
    assert rows[0]["f_measure"] == 1.0


@pytest.mark.parametrize("bad", [
    lambda gray: gray < 128,                             # bool instead of uint8
    lambda gray: (gray > 128).astype(np.uint8),          # 0/1 instead of 0/255
    lambda gray: np.zeros((3, 3), dtype=np.uint8),       # wrong shape
])
def test_contract_violation_names_the_method(pair, monkeypatch, bad):
    monkeypatch.setitem(METHODS, "broken", bad)
    with pytest.raises(ValueError, match="broken"):
        run_on_image(*pair, ["broken"])