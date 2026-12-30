# Role 5: Sauvola thresholding and parameter study

## Method

Sauvola thresholding adapts its decision to the local brightness and contrast of a
document. For each pixel, the threshold is

$$
T(x,y)=m(x,y)\left[1+k\left(\frac{s(x,y)}{R}-1\right)\right],
$$

where $m(x,y)$ and $s(x,y)$ are the local mean and standard deviation in a
square window, $k$ controls the influence of local contrast, and $R=128$ is
the default dynamic range for an 8-bit grayscale image. Pixels greater than the
threshold are assigned 255 (background); the rest are assigned 0 (text), matching
the project-wide ground-truth convention.

The implementation computes the local statistics with integral images. For an
image $I$, it builds cumulative sums of $I$ and $I^2$. The sum of either
quantity over a rectangular window is obtained from its four integral-image
corners, so the work per window is independent of the window area. With window
area $A$, the mean and standard deviation are

$$
m=\frac{\sum I}{A}, \qquad
s=\sqrt{\max\left(0,\frac{\sum I^2}{A}-m^2\right)}.
$$

The image is reflect-padded so each output pixel has a full window, including at
the edges. Squared values and cumulative sums use float64 to avoid uint8
overflow; small negative variances from rounding are clipped to zero.

## Parameter-study procedure

Run `python experiments/parameter_study.py` from the repository root after
Role 1's image-pair loader and sample image/ground-truth pairs are available.
The default grid is window sizes 11, 25, 51, and 101 pixels, with $k$ values
0.1 through 0.5 in steps of 0.1. The script records per-image precision, recall,
F-measure, PSNR, and elapsed time in
`results/tables/sauvola_parameter_study.csv`; the chart of mean F-measure is
written to `results/figures/sauvola_parameter_study.png`. Compare mean F-measure
across all available pairs to select settings, and inspect individual images as
well so one unusually easy page does not determine the choice.

The script also compares vectorized Sauvola with a deliberately slow
nested-pixel-loop reference on the complete first sample image, using a
25-pixel window and $k=0.2$. The timings and speed-up are saved to
`results/tables/sauvola_speed_benchmark.csv`. Report the image dimensions and
measured speed-up alongside any performance claim.

## Findings

These results come from the **six sample pages** in `data/samples/`. They will be
checked again on the full 62-page dataset, so the best settings may change.

### Best settings

Mean F-measure for each combination:

| Window | k = 0.1 | k = 0.2 | k = 0.3   | k = 0.4 | k = 0.5 |
| ------ | ------- | ------- | --------- | ------- | ------- |
| 11     | 0.719   | 0.814   | 0.778     | 0.706   | 0.638   |
| 25     | 0.713   | 0.839   | 0.835     | 0.787   | 0.717   |
| 51     | 0.704   | 0.833   | **0.847** | 0.817   | 0.748   |
| 101    | 0.681   | 0.808   | 0.834     | 0.816   | 0.750   |

Window 51 with $k=0.3$ scored highest (0.847). The default, window 25 with
$k=0.2$, was only 0.008 behind, which is too small a gap to call a clear win on
six pages. We therefore keep the default until the full run.

### Effect of k

With window 51, raising $k$ from 0.1 to 0.5 lifted precision from 0.581 to 0.938
but cut recall from 0.947 to 0.682. For 8-bit images the local standard deviation
$s$ is always below $R=128$, so $s/R-1$ is negative and a larger $k$ lowers the
threshold. Fewer background pixels are then mistaken for text, but faint ink is
lost. Values of 0.2 to 0.3 gave the best balance.

### Effect of the window size

Small windows did worst when $k$ was high. At $k=0.5$, mean recall rose from 0.530
with window 11 to 0.700 with window 101. A small window centred on a letter is
filled mostly by ink, so the local mean drops, the threshold drops with it, and
part of the letter is missed. A larger window includes more paper.

### No single setting suits every page

- `dibco2011_HW1` (uneven lighting) did best with window 51, $k=0.5$ (0.899).
- `dibco2011_PR7` (mostly empty, faint text) did best with window 101, $k=0.2$ (0.885).

### Failure case

`dibco2011_PR7` fell to an F-measure of 0.069 with window 11 and $k=0.5$. Precision
was 1.000 but recall only 0.036, so almost all of the text disappeared. The page has
low contrast: the median ink level is 88 and the median paper level is 139. With so
little contrast $s$ is small, and at $k=0.5$ the threshold falls to roughly half of the
local mean, which is darker than most of the ink.

### Speed

The integral-image version was several hundred times faster than nested pixel loops
on a 581 x 1091 page with window 25, with identical settings. The exact times depend
on the computer and are recorded in `results/tables/sauvola_speed_benchmark.csv`.
