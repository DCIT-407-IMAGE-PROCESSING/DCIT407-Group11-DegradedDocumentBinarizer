"""Tests for src/visualization.py (Role #10: Visualization and demo).

Run from the repository root:  py -m pytest tests/
"""
import matplotlib

matplotlib.use("Agg")  # draw without opening a window

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pytest  # noqa: E402

from src.visualization import comparison_chart, side_by_side  # noqa: E402

PAGE = np.full((20, 30), 255, dtype=np.uint8)
TABLE = pd.DataFrame({
    "image": ["a", "b", "a", "b"],
    "method": ["otsu", "otsu", "sauvola", "sauvola"],
    "f_measure": [0.6, 0.8, 0.9, 0.7],
    "seconds": [0.1, 0.1, 0.5, 0.5],
})


def bar_names(figure):
    """Return the method labels from bottom to top."""
    return [label.get_text() for label in figure.axes[0].get_yticklabels()]


def test_side_by_side_titles_and_file(tmp_path):
    path = tmp_path / "new_folder" / "page.png"
    figure = side_by_side(PAGE, {"otsu": PAGE, "sauvola": PAGE}, PAGE, path)
    titles = [axis.get_title() for axis in figure.axes if axis.get_title()]
    assert titles == ["Original", "Otsu (ours)", "Sauvola (ours)", "Ground truth"]
    assert path.is_file()


def test_white_page_is_drawn_white():
    figure = side_by_side(PAGE, {})
    assert figure.axes[0].images[0].get_clim() == (0, 255)


def test_chart_shows_means_with_best_on_top(tmp_path):
    path = tmp_path / "chart.png"
    figure = comparison_chart(TABLE, save_path=path)
    widths = [bar.get_width() for bar in figure.axes[0].patches]
    np.testing.assert_allclose(widths, [0.7, 0.8])
    assert bar_names(figure)[-1] == "Sauvola (ours)"
    assert path.is_file()


def test_fastest_method_is_on_top_for_time():
    assert bar_names(comparison_chart(TABLE, "seconds"))[-1] == "Otsu (ours)"


def test_unknown_metric_raises():
    with pytest.raises(ValueError, match="unknown"):
        comparison_chart(TABLE, "unknown")