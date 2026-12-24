# Role 8: Evaluation metrics

## Binary convention

Every binarization method in this project produces a 2D `uint8` image where
foreground text pixels have value `0` (black) and background pixels have value
`255` (white), matching the ground-truth convention. Because the goal of
document binarization is to recover ink strokes, **text pixels (`0`) are treated
as the positive class**.

Let \(TP\), \(FP\), and \(FN\) denote:

- **True Positives (\(TP\))**: pixels where both prediction and ground truth are `0` (text).
- **False Positives (\(FP\))**: pixels predicted as `0` (text) where ground truth is `255` (background).
- **False Negatives (\(FN\))**: pixels predicted as `255` (background) where ground truth is `0` (text).

## Precision, Recall, and F-measure

**Precision** measures how much of the predicted text is actual text, while
**Recall** measures how much of the ground-truth text is recovered:

\[
\text{Precision} = \frac{TP}{TP + FP}, \qquad
\text{Recall} = \frac{TP}{TP + FN}.
\]

**F-measure** is the harmonic mean of precision and recall, giving a single
balanced score for text stroke accuracy:

\[
\text{F-measure} = \frac{2 \cdot \text{Precision} \cdot \text{Recall}}{\text{Precision} + \text{Recall}}.
\]

To avoid division by zero on edge-case inputs:
- When \(TP + FP = 0\) (no text predicted), precision is `1.0` if \(TP + FN = 0\)
  (both images are blank) and `0.0` otherwise; recall is handled symmetrically.
- When \(\text{Precision} + \text{Recall} = 0\), F-measure returns `0.0`.

## Peak Signal-to-Noise Ratio (PSNR)

**PSNR** measures pixel-level visual fidelity between the predicted image
\(\hat{I}\) and ground truth \(I\) of dimensions \(M \times N\) via the Mean
Squared Error (MSE):

\[
\text{MSE} = \frac{1}{MN} \sum_{x=1}^{M} \sum_{y=1}^{N} \bigl(\hat{I}(x,y) - I(x,y)\bigr)^2, \qquad
\text{PSNR} = 10 \log_{10}\!\left(\frac{255^2}{\text{MSE}}\right).
\]

Differences are computed in `float64` to prevent `uint8` underflow. When
\(\text{MSE} = 0\) (identical images), PSNR returns `inf`. Together, F-measure
and PSNR evaluate both stroke preservation and overall visual cleanliness.

## Additional metrics and timing

`src/metrics.py` also provides `time_method` (using `time.perf_counter()`) to
measure per-image runtime, as well as optional `iou` (Intersection over Union
for text pixels) and `pixel_accuracy` helpers.
