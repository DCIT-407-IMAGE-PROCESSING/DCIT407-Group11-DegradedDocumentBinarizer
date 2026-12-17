# Data

## Dataset

**Name:** DIBCO (Document Image Binarization Contest), organised with ICDAR by
B. Gatos, I. Pratikakis, K. Ntirogiannis, K. Zagoris and colleagues
(NCSR "Demokritos" and Democritus University of Thrace).

| Item | Detail |
|---|---|
| Years used | DIBCO 2009, DIBCO 2011, DIBCO 2013, DIBCO 2017 (main set). DIBCO 2019 (papyri, much harder) is an optional later addition and is not used yet. |
| Source (URL) | Official benchmark pages, one per year (see [How to get the full dataset](#how-to-get-the-full-dataset)). Index of all years: <https://vc.ee.duth.gr/dibco2019/> |
| Licence / terms of use | **No explicit licence is published** for any of the four years (checked on the official pages, December 2026). The organisers state that the testing dataset "will become publicly available" / "available to the research community" after each contest. We use it only for non-commercial academic coursework, cite the competition papers (see [References](#references)), and keep just six sample pairs in this repository. |
| Number of images | **62** images, each with ground truth: 2009: 10, 2011: 16, 2013: 16, 2017: 20. Half handwritten, half machine-printed (31 + 31). |
| Ground truth | Manually produced binary images supplied with each image ("ideal B/W images"), same size as the image. After loading with `load_ground_truth`, text = 0 and background = 255. |

### Per-year details

Checked by opening every ground-truth file (all 62 pairs load with matching shapes,
only the values 0 and 255, and text = 0 is the minority class).

| Year | Images | Handwritten / printed | Image format | Ground-truth format (original name) | Text value in GT |
|---|---|---|---|---|---|
| 2009 | 10 | 5 / 5 (`H01`-`H05`, `P01`-`P05`) | 3-channel BMP | 1-channel TIFF, same name in a separate folder (`H01.tiff`) | 0 (black) |
| 2011 | 16 | 8 / 8 (`HW1`-`HW8`, `PR1`-`PR8`) | 3-channel PNG | 1-channel TIFF, same folder (`HW1_GT.tiff`) | 0 (black) |
| 2013 | 16 | 8 / 8 (`HW01`-`HW08`, `PR01`-`PR08`) | 3-channel BMP (2 are TIFF) | 1-channel TIFF in `GTimages/` (`HW01_estGT.tiff`) | 0 (black) |
| 2017 | 20 | 10 / 10 (`1`-`10` handwritten, `11`-`20` printed) | 3-channel BMP | **3-channel** BMP in `GT/` (`1_gt.bmp`) | 0 (black) |

All years already store text as black, so `load_ground_truth` needs no inversion
(its `invert=True` option exists for any future dataset that stores text as white).
The 2017 ground truth is saved as 3-channel BMP; `load_gray` converts it to 2D.

## What is in this repository

Only six sample pairs are kept in `data/samples/` (about 3 MB), so everyone can
test without the full dataset. The full dataset is **not** pushed (`.gitignore`
blocks everything in `data/` except this README and `data/samples/`).

| Sample | Source | Type | Why it was chosen |
|---|---|---|---|
| `dibco2009_H04` | DIBCO 2009 `H04` | handwritten | heavy stain in one corner |
| `dibco2011_HW1` | DIBCO 2011 `HW1` | handwritten | strong uneven illumination (dark right edge), where global thresholds fail |
| `dibco2011_HW4` | DIBCO 2011 `HW4` | handwritten | colour page with a large water stain |
| `dibco2011_PR7` | DIBCO 2011 `PR7` | printed | mostly empty background, a typical Niblack failure case |
| `dibco2013_PR07` | DIBCO 2013 `PR07` | printed | small and fairly clean, quick for tests |
| `dibco2017_20` | DIBCO 2017 `20` | printed | bleed-through from the reverse side |

Images keep their original colour (convert with `load_gray`); the `_gt` files
are 1-channel PNG with only 0 and 255. All are lossless PNG copies of the originals.

## How to get the full dataset

1. Download the archives from the official benchmark pages:

   | Year | Benchmark page | Files to download |
   |---|---|---|
   | 2009 | <https://users.iit.demokritos.gr/~bgat/DIBCO2009/benchmark/> | `DIBC02009_Test_images-handwritten.rar`, `DIBCO2009_Test_images-printed.rar`, `DIBCO2009-GT-Test-images_handwritten.rar`, `DIBCO2009-GT-Test-images_printed.rar` |
   | 2011 | <https://utopia.duth.gr/~ipratika/DIBCO2011/benchmark/dataset/> | `DIBCO11-handwritten.rar`, `DIBCO11-machine_printed.rar` (images and GT together) |
   | 2013 | <https://utopia.duth.gr/~ipratika/DIBCO2013/benchmark/dataset/> | `DIBCO2013-dataset.rar` (images and GT together) |
   | 2017 | <https://vc.ee.duth.gr/dibco2017/benchmark/> | `DIBCO2017_Dataset.7z`, `DIBCO2017_GT.7z` |

   The servers are slow and sometimes cut a download short while still reporting
   success, which gives a "truncated archive" error when extracting. Resume
   with `curl -L -C - -O <url>` until the file size matches the size shown on the
   page. Expected sizes: 2011 handwritten 9,513,655 bytes, 2013 32,236,463 bytes,
   2017 dataset 43,868,529 bytes.

2. Extract the archives. On Windows 11 the built-in `tar -xf <file>` handles both
   `.rar` and `.7z`; 7-Zip also works.

3. Put the files in `data/dibco/<year>/`, with each ground truth **in the same
   folder as its image** and renamed to `<name>_gt.<ext>`:

   | Year | Original ground-truth name | Rename to |
   |---|---|---|
   | 2009 | `DIBCO2009-GT-Test-images_handwritten/H01.tiff` | `data/dibco/2009/H01_gt.tiff` |
   | 2011 | `HW1_GT.tiff` | `data/dibco/2011/HW1_gt.tiff` (the suffix check ignores case, so `_GT` also works) |
   | 2013 | `GTimages/HW01_estGT.tiff` | `data/dibco/2013/HW01_gt.tiff` |
   | 2017 | `GT/1_gt.bmp` | `data/dibco/2017/1_gt.bmp` |

   Result:

   ```
   data/dibco/2009/H01.bmp     data/dibco/2009/H01_gt.tiff
   data/dibco/2011/HW1.png     data/dibco/2011/HW1_gt.tiff
   data/dibco/2013/HW01.bmp    data/dibco/2013/HW01_gt.tiff
   data/dibco/2017/1.bmp       data/dibco/2017/1_gt.bmp
   ```

4. Check: `list_image_pairs("data/dibco")` should return 62 pairs.

## Naming convention

For each image, the ground truth has the same name with a `_gt` suffix, in the
same folder. The two files may use different formats. Examples:

```
data/samples/dibco2011_HW1.png
data/samples/dibco2011_HW1_gt.png
data/dibco/2009/H01.bmp
data/dibco/2009/H01_gt.tiff
```

`src/io_utils.list_image_pairs(data_dir)` applies this rule. It searches
subfolders too, accepts `.png .bmp .tif .tiff .jpg .jpeg`, and skips images
that have no `_gt` partner.

## References

Cite these papers whenever DIBCO results or images are used (also listed for the report):

- B. Gatos, K. Ntirogiannis and I. Pratikakis, "ICDAR 2009 Document Image Binarization Contest (DIBCO 2009)", *Proc. ICDAR*, 2009.
- I. Pratikakis, B. Gatos and K. Ntirogiannis, "ICDAR 2011 Document Image Binarization Contest (DIBCO 2011)", *Proc. ICDAR*, 2011.
- I. Pratikakis, B. Gatos and K. Ntirogiannis, "ICDAR 2013 Document Image Binarization Contest (DIBCO 2013)", *Proc. ICDAR*, 2013.
- I. Pratikakis, K. Zagoris, G. Barlas and B. Gatos, "ICDAR2017 Competition on Document Image Binarization (DIBCO 2017)", *Proc. ICDAR*, 2017.
