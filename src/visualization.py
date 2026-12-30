"""Figures for the report and demo.

Role #10: Visualization and demo.

Both functions return the Matplotlib figure and never call plt.show(), so they
work in scripts, tests and notebooks (a notebook displays the returned figure).
"""
import math
from pathlib import Path
from typing import Dict

import matplotlib.pyplot as plt
import numpy as np

# Readable names for the labels: "cv2_otsu" -> "OpenCV Otsu".
LABELS = {
    "fixed": "Fixed",
    "otsu": "Otsu (ours)",
    "sauvola": "Sauvola (ours)",
    "niblack": "Niblack (ours)",
    "cv2_otsu": "OpenCV Otsu",
    "cv2_adaptive_mean": "OpenCV adaptive mean",
    "cv2_adaptive_gaussian": "OpenCV adaptive Gaussian",
    "f_measure": "F-measure",
    "psnr": "PSNR (dB)",
    "seconds": "Time (seconds)",
}

PANELS_PER_ROW = 3


def _label(name: str) -> str:
    """Return a readable label for a method or metric name."""
    return LABELS.get(name, name.replace("_", " ").capitalize())


def _save(figure, save_path) -> None:
    """Save the figure if a path is given, creating the folder when needed."""
    if save_path is not None:
        path = Path(save_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        figure.savefig(path, dpi=150, bbox_inches="tight")


def side_by_side(original: np.ndarray, results: Dict[str, np.ndarray], ground_truth=None, save_path=None):
    """Show the original, each method's output (and optionally the ground truth) side by side.

    Args:
        original: 2D uint8 grayscale page.
        results: method name -> binary output, e.g. {"otsu": image1, "sauvola": image2}.
        ground_truth: optional binary ground truth, shown as the last panel.
        save_path: optional file to save the figure to.

    Returns:
        The Matplotlib figure.
    """
    panels = [("Original", original)]
    panels += [(_label(name), image) for name, image in results.items()]
    if ground_truth is not None:
        panels.append(("Ground truth", ground_truth))

    columns = min(PANELS_PER_ROW, len(panels))
    rows = math.ceil(len(panels) / columns)
    height, width = original.shape[:2]
    panel_width = 4.0
    figure, axes = plt.subplots(
        rows, columns, squeeze=False,
        figsize=(panel_width * columns, (panel_width * height / width + 0.4) * rows),
    )
    for axis in axes.flat:
        axis.axis("off")  # also hides the unused cells of the grid
    for axis, (title, image) in zip(axes.flat, panels):
        # Fixed limits: otherwise Matplotlib stretches the contrast of each image.
        axis.imshow(image, cmap="gray", vmin=0, vmax=255)
        axis.set_title(title)
    figure.tight_layout()
    _save(figure, save_path)
    plt.close(figure)  # the returned figure still works; this stops a double display
    return figure


def comparison_chart(table, metric: str = "f_measure", save_path=None):
    """Bar chart comparing methods on one metric, from a results table (e.g. a pandas DataFrame).

    Args:
        table: DataFrame with a "method" column and one row per image and method.
        metric: column to compare; the bars show its mean for each method.
        save_path: optional file to save the figure to.

    Returns:
        The Matplotlib figure, best method at the top.

    Raises:
        ValueError: if the table has no "method" column or no such metric.
    """
    for column in ("method", metric):
        if column not in table.columns:
            raise ValueError("The table has no '%s' column" % column)

    # barh draws from the bottom up, so the best value must come last.
    lower_is_better = metric == "seconds"
    means = table.groupby("method")[metric].mean().sort_values(ascending=not lower_is_better)

    figure, axis = plt.subplots(figsize=(8, 0.55 * len(means) + 1.4))
    bars = axis.barh([_label(name) for name in means.index], means.to_numpy(), color="#1F3A5F")
    axis.bar_label(bars, fmt="%.3f", padding=4)
    axis.margins(x=0.12)  # room for the value labels
    axis.set_xlabel("Mean " + _label(metric))
    title = "Mean %s by method" % _label(metric)
    if "image" in table.columns:
        title += " (%d pages)" % table["image"].nunique()
    axis.set_title(title)
    axis.spines[["top", "right"]].set_visible(False)
    figure.tight_layout()
    _save(figure, save_path)
    plt.close(figure)
    return figure