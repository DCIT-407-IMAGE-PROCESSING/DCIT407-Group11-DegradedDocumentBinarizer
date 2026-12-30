"""Study Sauvola parameters and benchmark integral-image local statistics.

Run from the repository root with sample image/ground-truth pairs in data/samples:
    python experiments/parameter_study.py                     six sample pairs
    python experiments/parameter_study.py --data data/dibco   full dataset
"""
import argparse
import sys
from pathlib import Path
from timeit import repeat, timeit
from typing import Iterable, Optional, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # make `src` importable

from src import io_utils, metrics
from src.pipeline import run_method
from src.thresholding.sauvola import binarize

WINDOW_SIZES = (11, 25, 51, 101)
K_VALUES = (0.1, 0.2, 0.3, 0.4, 0.5)
R_VALUE = 128.0
BENCHMARK_WINDOW = 25
ROOT = Path(__file__).resolve().parents[1]


def _slow_binarize(gray: np.ndarray, window: int, k: float, R: float) -> np.ndarray:
    """Compute Sauvola using nested pixel loops as a timing reference."""
    radius = window // 2
    pixels = np.asarray(gray, dtype=np.float64)
    padded = np.pad(pixels, ((radius, radius), (radius, radius)), mode="reflect")
    threshold = np.empty(pixels.shape, dtype=np.float64)

    for row in range(pixels.shape[0]):
        for column in range(pixels.shape[1]):
            region = padded[row:row + window, column:column + window]
            mean = float(np.mean(region))
            std = float(np.std(region))
            threshold[row, column] = mean * (1.0 + k * (std / R - 1.0))

    return np.where(pixels > threshold, 255, 0).astype(np.uint8)


def _save_parameter_chart(
    table: pd.DataFrame,
    output_path: Path,
    window_sizes: Sequence[int],
    k_values: Sequence[float],
) -> None:
    """Plot mean F-measure for each window-size and k combination."""
    means = table.pivot_table(
        index="window", columns="k", values="f_measure", aggfunc="mean"
    ).reindex(index=window_sizes, columns=k_values)
    figure, axis = plt.subplots(figsize=(8, 5))
    image = axis.imshow(means.to_numpy(), aspect="auto", origin="lower", cmap="viridis")
    axis.set_xticks(np.arange(len(k_values)), labels=[str(value) for value in k_values])
    axis.set_yticks(
        np.arange(len(window_sizes)), labels=[str(value) for value in window_sizes]
    )
    axis.set_xlabel("Sauvola k")
    axis.set_ylabel("Window size (pixels)")
    axis.set_title("Mean F-measure by Sauvola parameters")
    figure.colorbar(image, ax=axis, label="Mean F-measure")
    figure.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=150)
    plt.close(figure)


def _benchmark(gray: np.ndarray, image_name: str, output_path: Path) -> None:
    """Compare vectorized and nested-loop Sauvola on one complete sample image."""
    params = {"window": BENCHMARK_WINDOW, "k": 0.2, "R": R_VALUE}

    fast_times = repeat(lambda: binarize(gray, **params), repeat=3, number=1)
    slow_seconds = timeit(lambda: _slow_binarize(gray, **params), number=1)
    fast_seconds = min(fast_times)
    row = {
        "image": image_name,
        "benchmark_shape": "%d x %d" % gray.shape,
        "window": BENCHMARK_WINDOW,
        "vectorized_seconds": fast_seconds,
        "nested_loop_seconds": slow_seconds,
        "speedup": slow_seconds / fast_seconds if fast_seconds > 0 else float("inf"),
        "timing_note": "Full image; vectorized time is best of 3.",
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([row]).to_csv(output_path, index=False)


def run_study(
    image_pairs: Optional[Iterable[Tuple[Path, Path]]] = None,
    window_sizes: Sequence[int] = WINDOW_SIZES,
    k_values: Sequence[float] = K_VALUES,
    output_root: Optional[Path] = None,
) -> pd.DataFrame:
    """Run the parameter grid on each image pair and save tables and a heatmap."""
    pairs = list(image_pairs) if image_pairs is not None else io_utils.list_image_pairs(
        ROOT / "data" / "samples"
    )
    if not pairs:
        raise FileNotFoundError(
            "No image/ground-truth pairs found. Add samples under data/samples "
            "using the documented _gt naming convention."
        )
    if not window_sizes or not k_values:
        raise ValueError("window_sizes and k_values must not be empty.")

    results_root = output_root or ROOT / "results"
    rows = []
    first_gray = None
    first_name = None
    for image_path, gt_path in pairs:
        gray, ground_truth = io_utils.load_pair(image_path, gt_path)
        if first_gray is None:
            first_gray = gray
            first_name = Path(image_path).name
        for window in window_sizes:
            for k in k_values:
                prediction, seconds = metrics.time_method(
                    run_method, "sauvola", gray, window=window, k=k, R=R_VALUE
                )
                precision, recall = metrics.precision_recall(prediction, ground_truth)
                rows.append(
                    {
                        "image": Path(image_path).name,
                        "window": window,
                        "k": k,
                        "R": R_VALUE,
                        "precision": precision,
                        "recall": recall,
                        "f_measure": metrics.f_measure(prediction, ground_truth),
                        "psnr": metrics.psnr(prediction, ground_truth),
                        "seconds": seconds,
                    }
                )

    table = pd.DataFrame(rows)
    table_path = results_root / "tables" / "sauvola_parameter_study.csv"
    table_path.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(table_path, index=False)
    _save_parameter_chart(
        table,
        results_root / "figures" / "sauvola_parameter_study.png",
        window_sizes,
        k_values,
    )
    _benchmark(
        first_gray,
        first_name,
        results_root / "tables" / "sauvola_speed_benchmark.csv",
    )

    summary = (
        table.groupby(["window", "k"], as_index=False)["f_measure"]
        .mean()
        .sort_values("f_measure", ascending=False)
    )
    print("Parameter scores saved to %s" % table_path)
    print("Heatmap saved to %s" % (results_root / "figures" / "sauvola_parameter_study.png"))
    print("Speed benchmark saved to %s" % (results_root / "tables" / "sauvola_speed_benchmark.csv"))
    print("Mean F-measure by parameter combination:")
    print(summary.to_string(index=False))
    return table


def main() -> None:
    """Run the default Sauvola parameter study."""
    parser = argparse.ArgumentParser(description="Sauvola parameter study.")
    parser.add_argument("--data", default=str(ROOT / "data" / "samples"), help="folder of image pairs")
    args = parser.parse_args()

    try:
        run_study(io_utils.list_image_pairs(args.data))
    except NotImplementedError as error:
        raise RuntimeError(
            "The parameter study depends on the Role 1 image I/O functions; "
            "implement and merge them before running this study."
        ) from error


if __name__ == "__main__":
    main()