"""Focused tests for Role 5's Sauvola implementation."""
import numpy as np
import pytest

from experiments import parameter_study
from src.thresholding.sauvola import binarize, local_mean_std


def slow_mean_std(gray: np.ndarray, window: int):
    """Calculate reflected local statistics directly for a small test image."""
    radius = window // 2
    padded = np.pad(
        gray.astype(np.float64),
        ((radius, radius), (radius, radius)),
        mode="reflect",
    )
    mean = np.empty(gray.shape, dtype=np.float64)
    std = np.empty(gray.shape, dtype=np.float64)
    for row in range(gray.shape[0]):
        for column in range(gray.shape[1]):
            region = padded[row:row + window, column:column + window]
            mean[row, column] = np.mean(region)
            std[row, column] = np.std(region)
    return mean, std


@pytest.mark.parametrize("window", [1, 3, 7])
def test_local_statistics_match_nested_loop_reference(window):
    """Integral-image statistics should match direct reflected-window calculations."""
    gray = np.array([[0, 40, 200], [15, 90, 255]], dtype=np.uint8)
    actual_mean, actual_std = local_mean_std(gray, window)
    expected_mean, expected_std = slow_mean_std(gray, window)

    np.testing.assert_allclose(actual_mean, expected_mean, rtol=0, atol=1e-10)
    np.testing.assert_allclose(actual_std, expected_std, rtol=0, atol=1e-10)


@pytest.mark.parametrize("window", [0, 2, -3])
def test_local_statistics_reject_non_positive_or_even_windows(window):
    """Window sizes must be positive odd integers."""
    with pytest.raises(ValueError, match="odd positive integer"):
        local_mean_std(np.zeros((3, 3), dtype=np.uint8), window)


def test_binarize_returns_binary_uint8_without_mutating_input():
    """Binarization should respect the contract and leave its grayscale input unchanged."""
    gray = np.array([[0, 40, 200], [15, 90, 255]], dtype=np.uint8)
    original = gray.copy()
    result = binarize(gray, window=3, k=0.2)
    mean, std = slow_mean_std(gray, 3)
    expected_threshold = mean * (1.0 + 0.2 * (std / 128.0 - 1.0))

    assert result.dtype == np.uint8
    assert result.shape == gray.shape
    assert set(np.unique(result)).issubset({0, 255})
    np.testing.assert_array_equal(result, np.where(gray > expected_threshold, 255, 0))
    np.testing.assert_array_equal(gray, original)


@pytest.mark.parametrize("R", [0, -1, float("inf"), float("nan")])
def test_binarize_rejects_invalid_dynamic_range(R):
    """The Sauvola dynamic range must be finite and positive."""
    with pytest.raises(ValueError, match="R must be finite"):
        binarize(np.zeros((3, 3), dtype=np.uint8), window=3, R=R)


def test_parameter_study_saves_scores_chart_and_benchmark(tmp_path, monkeypatch):
    """A supplied image pair should produce the documented study artifacts."""
    gray = np.full((8, 9), 220, dtype=np.uint8)
    gray[2:6, 3:5] = 30
    ground_truth = np.where(gray < 100, 0, 255).astype(np.uint8)
    pair = (tmp_path / "sample.png", tmp_path / "sample_gt.png")
    monkeypatch.setattr(parameter_study.io_utils, "list_image_pairs", lambda _path: [pair])
    monkeypatch.setattr(
        parameter_study.io_utils,
        "load_pair",
        lambda _image_path, _gt_path: (gray.copy(), ground_truth.copy()),
    )

    scores = parameter_study.run_study(
        window_sizes=(3,), k_values=(0.2,), output_root=tmp_path / "results"
    )

    assert len(scores) == 1
    assert (tmp_path / "results" / "tables" / "sauvola_parameter_study.csv").is_file()
    assert (tmp_path / "results" / "tables" / "sauvola_speed_benchmark.csv").is_file()
    assert (tmp_path / "results" / "figures" / "sauvola_parameter_study.png").is_file()
