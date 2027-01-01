# Degraded Document Binarizer

**DCIT 407 Image Processing | Semester Project 2026/27 | Group 11**

A Python project that cleans old, stained and faded document images by separating text (black) from background (white), and compares several thresholding methods against ground-truth images.

The central algorithms (Otsu and Sauvola thresholding) are implemented **from scratch using NumPy**, then compared with their OpenCV equivalents.

## Table of Contents

1. [Overview](#overview)
2. [Methods](#methods)
3. [Project Structure](#project-structure)
4. [Installation](#installation)
5. [Usage](#usage)
6. [Dataset](#dataset)
7. [Evaluation](#evaluation)
8. [Results](#results)
9. [Team](#team)
10. [References](#references)

## Overview

Binarization converts a grayscale image into a two-value image: black for text and white for background. A single global threshold works on clean scans but fails on degraded documents (stains, faded ink, uneven lighting, bleed-through). This project shows where global methods break and how local (adaptive) methods handle those cases, using measurable results.

Real-world uses include digitizing archives and historical records, and preparing scans for OCR.

## Methods

| Method                           | Type            | Implementation                                      |
| -------------------------------- | --------------- | --------------------------------------------------- |
| Fixed threshold                  | Global baseline | From scratch (NumPy)                                |
| Otsu                             | Global          | From scratch (NumPy), compared with `cv2.threshold` |
| Sauvola                          | Local           | From scratch (NumPy, integral images)               |
| Niblack                          | Local           | From scratch (NumPy)                                |
| OpenCV adaptive (mean, Gaussian) | Local           | `cv2.adaptiveThreshold` (reference)                 |

**Otsu** chooses the threshold `t` that maximizes the between-class variance of the dark and light pixel groups.

**Sauvola** computes a threshold per pixel from the local mean `m` and local standard deviation `s`:

```
T(x, y) = m(x, y) * [ 1 + k * ( s(x, y) / R - 1 ) ]
```

with typical values `k` in [0.2, 0.5] and `R = 128` for 8-bit images. Local statistics are computed with integral images for speed.

**Niblack** uses the same local statistics with a simpler rule, `T(x, y) = m(x, y) + k * s(x, y)`, where `k` is negative (we use -0.2).

Every method follows the same convention: **0 = text (black), 255 = background (white)**.

## Project Structure

```
DCIT407-Group11-DegradedDocumentBinarizer/
├── README.md
├── CONTRIBUTING.md
├── conftest.py
├── requirements.txt
├── .gitignore
├── data/
│   ├── README.md              # dataset source, licence, download link
│   └── samples/               # a few images + ground truth only
├── src/
│   ├── io_utils.py            # load/save images, pair image with ground truth
│   ├── preprocessing.py       # grayscale, denoising, background normalization
│   ├── thresholding/
│   │   ├── global_threshold.py
│   │   ├── otsu.py
│   │   ├── niblack.py
│   │   ├── sauvola.py
│   │   └── opencv_baselines.py
│   ├── postprocessing.py      # small-blob removal, morphological cleanup
│   ├── metrics.py             # F-measure, precision, recall, PSNR, runtime
│   ├── pipeline.py            # load -> preprocess -> binarize -> evaluate
│   └── visualization.py       # side-by-side figures, comparison charts
├── experiments/
│   ├── run_comparison.py      # all methods on all images, saves a CSV
│   ├── make_figures.py        # report figures from the saved CSV
│   └── parameter_study.py     # window size / k sweeps for Sauvola
├── notebooks/
│   └── demo.ipynb             # live demo
├── tests/
│   ├── test_thresholding.py   # from-scratch vs OpenCV checks
│   └── test_*.py              # one test file for each other module
├── results/
│   ├── figures/               # charts and side-by-side pages
│   └── tables/                # scores for every image and method
├── report/                    # project report and section notes
└── slides/                    # presentation
```

## Installation

Requires Python 3.9 or newer.

```bash
# 1. Clone the repository
git clone https://github.com/DCIT-407-IMAGE-PROCESSING/DCIT407-Group11-DegradedDocumentBinarizer.git
cd DCIT407-Group11-DegradedDocumentBinarizer

# 2. Create and activate a virtual environment
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt
```

## Usage

Run every command from the project root. On Windows, use `py` in place of `python` if `python` is not recognised.

**1. Run the tests** (includes checks of our implementations against OpenCV):

```bash
python -m pytest tests/
```

**2. Compare all methods** on the six sample pages:

```bash
python experiments/run_comparison.py
```

This prints the average scores and saves the score of every image and method to `results/tables/comparison.csv`. Two options are available:

- `--data data/dibco` runs on the full dataset instead of the samples.
- `--normalize` flattens uneven background lighting first, and saves to `comparison_normalized.csv`.

**3. Create the figures** from the saved scores (run step 2 first):

```bash
python experiments/make_figures.py
```

This saves two comparison charts and three side-by-side pages to `results/figures/`.

**4. Run the Sauvola parameter study** (window size and `k`):

```bash
python experiments/parameter_study.py
```

This saves the scores and a speed benchmark to `results/tables/`, and a heatmap to `results/figures/`. It also accepts `--data data/dibco`. The findings are in [`report/role5_sauvola.md`](report/role5_sauvola.md).

**Live demo:** open `notebooks/demo.ipynb` in Jupyter or VS Code and run all cells.

## Dataset

We use the **DIBCO** (Document Image Binarization Contest) datasets: degraded document images paired with manually produced ground-truth binary images.

- Six sample pages with ground truth are included in `data/samples/`, so everything above runs without a download.
- The full dataset, its source and its terms of use are documented in [`data/README.md`](data/README.md).
- The full set has 62 pages (DIBCO 2009, 2011, 2013 and 2017). To use it, follow the steps in that file and place it in `data/dibco/`.

## Evaluation

Every method is scored against the ground truth using the same code in `src/metrics.py`:

- **F-measure** (with precision and recall)
- **PSNR**
- **Processing time** per image

At least two methods and several parameter settings are compared in tables and charts, alongside side-by-side original and processed images.

## Results

All results are averages over **62 pages** (31 handwritten, 31 printed) from DIBCO 2009, 2011, 2013 and 2017, with default settings. Higher is better.

| Method                   | Precision | Recall | F-measure | PSNR (dB) | F-measure with `--normalize` |
| ------------------------ | --------- | ------ | --------- | --------- | ---------------------------- |
| **Sauvola (ours)**       | 0.875     | 0.805  | **0.820** | 15.91     | 0.802                        |
| Otsu (ours)              | 0.770     | 0.896  | 0.796     | 15.28     | **0.836**                    |
| OpenCV Otsu              | 0.770     | 0.896  | 0.796     | 15.28     | **0.836**                    |
| Fixed threshold          | 0.808     | 0.763  | 0.722     | 14.32     | **0.836**                    |
| OpenCV adaptive Gaussian | 0.656     | 0.834  | 0.709     | 12.84     | 0.607                        |
| OpenCV adaptive mean     | 0.603     | 0.910  | 0.703     | 12.37     | 0.582                        |
| Niblack (ours)           | 0.288     | 0.925  | 0.417     | 6.45      | 0.382                        |

![Mean F-measure by method](results/figures/comparison_f_measure.png)

**Main findings**

- **Our Otsu matches OpenCV's exactly** on every page, which supports the from-scratch version.
- **Sauvola has the best average without preprocessing, but it does not win on every page.** It scores higher than Otsu on 30 pages and lower on 32. Its strength is that it rarely fails badly: it scores below 0.6 on 3 pages, and Otsu on 10.
- **Sauvola helps most on handwritten pages** (0.800 against 0.738 for Otsu). On printed pages Otsu is slightly ahead (0.853 against 0.840).
- **Flattening the background first gives the best average overall.** With `--normalize`, Otsu and the fixed threshold both reach 0.836. It lowers the scores of all the local methods, which already adapt to the lighting.
- **Best Sauvola settings:** window 51 and `k = 0.2`, with a mean F-measure of 0.829. See [`report/role5_sauvola.md`](report/role5_sauvola.md).

**A stained page (`dibco2009_H04`).** The global methods turn the stain into a black patch over the text. Otsu scores 0.41 and Sauvola 0.87.

![Results on a stained page](results/figures/page_dibco2009_H04.png)

**Where methods fail**

- **Global thresholds** fail on stains and uneven lighting. Otsu's lowest score is 0.28.
- **Niblack** marks paper texture as text on empty areas of the page.
- **Sauvola** loses faint text on low-contrast pages. Its lowest score is 0.56, on a page where it finds only 39% of the text.
- **Background flattening** can amplify noise. On `dibco2011_PR7`, a mostly empty page, it drops Otsu from 0.87 to 0.13.

## Team

| #   | Name                    | Student ID | GitHub          | Area                                   |
| --- | ----------------------- | ---------- | --------------- | -------------------------------------- |
| 1   | Jedidiah N. S. D. Annan | 22037871   | @bigj15         | Data and I/O                           |
| 2   | Addo Michael Obiri      | 22182561   | @obirimike      | Preprocessing                          |
| 3   | Firdaus Maltiti Musah   | 22021182   | @Fir-daus6      | Postprocessing                         |
| 4   | Jessica Zunuo Puozaa    | 22120404   | @jessy0017      | Global methods (fixed threshold, Otsu) |
| 5   | Michael Chandi Thomas   | 22241883   | @OMEGA8-CREATOR | Sauvola and parameter study            |
| 6   | Usman Etaaf Sutura      | 22039979   | @Jordaneta      | Niblack and other local methods        |
| 7   | Zonyra Hubert           | 22167843   | @zonyra-hubert  | OpenCV baselines and tests             |
| 8   | Anneta D. Dzibolosu     | 22130388   | @annetadd       | Metrics                                |
| 9   | Immanuel Oheneba Debe   | 22243130   | @Khojoe         | Pipeline and experiments               |
| 10  | Tetteh J. O. Nathan     | 22182128   | @jayrollie69    | Visualization and demo                 |
| 11  | Alidu Radiyatu          | 22020289   |                 | Report and slides                      |

## References

- DIBCO 2009, 2011, 2013 and 2017 competition papers: full citations and download pages are in [`data/README.md`](data/README.md).
- Otsu, N. (1979). A threshold selection method from gray-level histograms. _IEEE Transactions on Systems, Man, and Cybernetics_.
- Sauvola, J., and Pietikainen, M. (2000). Adaptive document image binarization. _Pattern Recognition_.
- Niblack, W. (1986). _An Introduction to Digital Image Processing_.
- OpenCV documentation: https://docs.opencv.org/
