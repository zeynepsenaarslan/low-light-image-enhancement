# CLAHE Report

## Method and experiment

CLAHE was applied with OpenCV in LAB colour space. Each BGR image was converted to LAB, CLAHE was applied only to the L channel, and the result was converted back to BGR. No independent colour-channel CLAHE was used.

The existing Gamma/HE `validation_split.csv` was reused without creating a new split: **97 `our485` validation images**. `eval15` was not used. Image I/O and metric calculation were excluded from processing time; BGR↔LAB conversions were included.

## Parameter search

All **18 combinations** were evaluated: clipLimit values `1.0, 2.0, 3.0, 4.0, 5.0, 8.0` × tileGridSize values `4x4, 8x8, 16x16`. This equals **1,746 image evaluations**. No additional parameter values were tried.

- Best mean PSNR: **clipLimit=8.0, tileGridSize=4x4**, mean PSNR **12.4691 dB**, mean SSIM **0.4901**.
- Best mean SSIM: **clipLimit=8.0, tileGridSize=4x4**, mean SSIM **0.4901**, mean PSNR **12.4691 dB**.
- PSNR optimum at search boundary: clipLimit=True, tileGridSize=True.
- SSIM optimum at search boundary: clipLimit=True, tileGridSize=True.

The search was not extended beyond the requested ranges.

## Comparison on the validation split

| Method | Mean PSNR (dB) | Mean SSIM | Mean processing time (ms/image) |
|---|---:|---:|---:|
| Baseline | 7.7593 | 0.1655 | N/A |
| Gamma 0.3 | 16.1704 | 0.5933 | 8.11931 |
| HE | 15.3686 | 0.4361 | 1.33826 |
| CLAHE | 12.4691 | 0.4901 | 1.24440 |

## Error analysis

- CLAHE best PSNR images: 102.png, 769.png, 731.png, 732.png, 779.png.
- CLAHE worst PSNR images: 114.png, 195.png, 113.png, 117.png, 140.png.
- Gamma-selected best images also inspected with CLAHE: 751.png, 198.png, 230.png, 709.png, 185.png.
- Gamma-selected worst images also inspected with CLAHE: 114.png, 113.png, 195.png, 82.png, 639.png.
- HE-selected best images also inspected with CLAHE: 633.png, 620.png, 162.png, 611.png, 704.png.
- HE-selected worst images also inspected with CLAHE: 769.png, 779.png, 789.png, 787.png, 476.png.
- Input brightness vs. CLAHE PSNR Pearson correlation: **0.4050**.
- Laplacian high-frequency energy increased for **100.0%** of images. This is a noise/detail proxy, not proof of noise amplification or detail preservation.
- Mean high-intensity clipping changed from **0.0000** to **0.0001**; mean dark-pixel fraction changed from **0.6539** to **0.0625**. These are exposure proxies only.
- Contrast and chromaticity proxy measurements are in `clahe_error_analysis.csv`. They do not by themselves prove excessive contrast, colour distortion, or detail loss.

CLAHE advantages include local contrast adaptation and better handling of spatially varying illumination than global HE. Limitations include sensitivity to clipLimit/tileGridSize, parameter-dependent processing cost, possible noise/detail amplification, and possible unnatural local contrast. In this run, the selected CLAHE combination averaged 1.24440 ms/image versus HE's 1.33826 ms/image. All conclusions are restricted to this validation split.
