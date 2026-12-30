"""Create the report figures from the saved results.

Role #10: Visualization and demo.

Usage (from the repository root, after run_comparison.py):
    py experiments/make_figures.py

Charts come from results/tables/comparison.csv, so they always match the last
comparison run. Everything is saved to results/figures/.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))  # make `src` importable

import pandas as pd  # noqa: E402

from src.io_utils import load_pair  # noqa: E402
from src.pipeline import run_method  # noqa: E402
from src.visualization import comparison_chart, side_by_side  # noqa: E402

SAMPLES = ROOT / "data" / "samples"
TABLE = ROOT / "results" / "tables" / "comparison.csv"
FIGURES = ROOT / "results" / "figures"

METHODS_SHOWN = ["fixed", "otsu", "niblack", "sauvola"]
PAGES = [
    "dibco2011_HW1",  # uneven lighting
    "dibco2009_H04",  # heavy stain
    "dibco2011_PR7",  # mostly empty page, where Otsu beats Sauvola
]


def main() -> None:
    """Save the comparison charts and the side-by-side pages."""
    if not TABLE.is_file():
        print("No results yet. Run this first: py experiments/run_comparison.py")
        return

    table = pd.read_csv(TABLE)
    for metric in ("f_measure", "psnr"):
        comparison_chart(table, metric, FIGURES / ("comparison_%s.png" % metric))

    for page in PAGES:
        gray, truth = load_pair(SAMPLES / (page + ".png"), SAMPLES / (page + "_gt.png"))
        results = {name: run_method(name, gray) for name in METHODS_SHOWN}
        side_by_side(gray, results, truth, FIGURES / ("page_%s.png" % page))
    print("Saved %d figures to %s" % (len(PAGES) + 2, FIGURES))


if __name__ == "__main__":
    main()