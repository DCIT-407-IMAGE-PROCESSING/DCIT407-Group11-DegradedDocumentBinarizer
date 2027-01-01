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

These results come from all **62 pages** of the full dataset (20 settings, 1,240 runs).

### Best settings

Mean F-measure for each combination:

| Window | k = 0.1 | k = 0.2   | k = 0.3 | k = 0.4 | k = 0.5 |
| ------ | ------- | --------- | ------- | ------- | ------- |
| 11     | 0.774   | 0.745     | 0.657   | 0.571   | 0.487   |
| 25     | 0.787   | 0.820     | 0.777   | 0.704   | 0.630   |
| 51     | 0.770   | **0.829** | 0.810   | 0.752   | 0.676   |
| 101    | 0.744   | 0.816     | 0.813   | 0.767   | 0.693   |

Window 51 with $k=0.2$ scored highest (0.829). The default, window 25 with $k=0.2$,
was only 0.008 behind. We keep the default in the main comparison because the gain
is small, and because choosing settings on the same pages used for scoring would
favour Sauvola over the other methods.

On our six sample pages the best value was $k=0.3$. The change shows why settings
should not be chosen from a few pages.

### Effect of k

With window 51, raising $k$ from 0.1 to 0.5 lifted precision from 0.683 to 0.962
but cut recall from 0.942 to 0.585. For 8-bit images the local standard deviation
$s$ is always below $R=128$, so $s/R-1$ is negative and a larger $k$ lowers the
threshold. Fewer background pixels are then mistaken for text, but faint ink is
lost. A value of 0.2 gave the best balance for windows of 25 pixels and above.

### Effect of the window size

Small windows did worst when $k$ was high. At $k=0.5$, mean recall rose from 0.378
with window 11 to 0.613 with window 101. A small window centred on a letter is
filled mostly by ink, so the local mean drops, the threshold drops with it, and
part of the letter is missed. A larger window includes more paper.

### No single setting suits every page

If the best of the 20 settings could be chosen separately for each page, the mean
F-measure would be 0.890 instead of 0.829. A method that picks its own settings for
each page is a possible improvement.

### Failure cases

With window 11 and $k=0.5$, three pages from DIBCO 2017 (`3`, `4` and `5`) scored 0
because no text was detected correctly. Even with the default settings, page `17`
from DIBCO 2017 scored only 0.556. Its precision was 0.987 but its recall was 0.387,
so most of the text was missed. Low contrast causes this: when $s$ is small, the
threshold falls well below the local mean and faint ink is treated as background.

### Speed

On the 581 x 1091 sample page `dibco2009_H04` with window 25, the integral-image
version was about 216 times faster than nested pixel loops with identical settings
(0.07 s against 15.6 s on our test laptop). Times from the latest run are in
`results/tables/sauvola_speed_benchmark.csv`.
