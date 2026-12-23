"""Run every method on every image and save a results table.

Role #9: Pipeline and experiments.

Usage (from the repository root):
    py experiments/run_comparison.py                     six sample pairs
    py experiments/run_comparison.py --data data/dibco   full dataset
    py experiments/run_comparison.py --normalize         flatten the background first

Results are saved to results/tables/comparison.csv
(or comparison_normalized.csv with --normalize).
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))  # make `src` importable

import pandas as pd  # noqa: E402

from src.io_utils import list_image_pairs  # noqa: E402
from src.pipeline import run_on_image  # noqa: E402
from src.preprocessing import normalize_background  # noqa: E402
from src.thresholding import METHODS  # noqa: E402


def main() -> None:
    """Compare all finished methods, save the scores and print a summary."""
    parser = argparse.ArgumentParser(description="Compare all binarization methods.")
    parser.add_argument("--data", default=str(ROOT / "data" / "samples"), help="folder of image pairs")
    parser.add_argument("--normalize", action="store_true", help="flatten the background first")
    args = parser.parse_args()

    pairs = list_image_pairs(args.data)
    if not pairs:
        print("No image pairs found in %s" % args.data)
        return

    # 1. Run every method on every image.
    preprocess = normalize_background if args.normalize else None
    rows = []
    for number, (image_path, gt_path) in enumerate(pairs, start=1):
        print("[%d/%d] %s" % (number, len(pairs), image_path.name))
        rows.extend(run_on_image(image_path, gt_path, list(METHODS), preprocess=preprocess))

    # 2. Say which methods are not written yet.
    finished = {row["method"] for row in rows}
    waiting = [name for name in METHODS if name not in finished]
    if waiting:
        print("\nNot implemented yet (skipped): %s" % ", ".join(waiting))
    if not rows:
        print("No finished methods to compare yet.")
        return

    # 3. Save one row per image and method.
    table = pd.DataFrame(rows)
    filename = "comparison_normalized.csv" if args.normalize else "comparison.csv"
    output = ROOT / "results" / "tables" / filename
    output.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(output, index=False)

    # 4. Print the average scores, best F-measure first.
    columns = ["precision", "recall", "f_measure", "psnr", "seconds"]
    summary = table.groupby("method")[columns].mean().sort_values("f_measure", ascending=False)
    print("\nAverage over %d images:" % len(pairs))
    print(summary.round(3).to_string())
    print("\nSaved to %s" % output)


if __name__ == "__main__":
    main()