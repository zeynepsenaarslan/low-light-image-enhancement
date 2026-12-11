# Extended CLAHE Search Report

## Search and reuse policy

The same 97 `our485` validation images and the existing LAB-L CLAHE implementation principle were used. The first scan's 18 combinations were read from the existing CSV files. Only missing combinations in the second search space were computed; no existing CLAHE, Gamma, HE, EDA, or dataset file was overwritten.

- New search space: clipLimit `8.0, 10.0, 12.0, 15.0, 20.0, 30.0, 40.0` × tileGridSize `2x2, 4x4, 8x8`.
- Extended search rows: **21** (including reused rows).
- Combined unique rows: **37**.
- Combined image evaluations represented: **3589**.
- Missing cells in heatmaps are intentionally blank; no values were estimated.

## Optimum comparison

| Search | clipLimit | tileGridSize | Mean PSNR (dB) | Mean SSIM |
|---|---:|---|---:|---:|
| First search best | 8.0 | 4x4 | 12.4691 | 0.4901 |
| Combined search best PSNR | 30.0 | 2x2 | 15.5585 | 0.4320 |
| Combined search best SSIM | 8.0 | 2x2 | 13.3937 | 0.5160 |

The best PSNR combination changed: **True**. The combined-search PSNR optimum is at the extended search boundary: **True**. The best SSIM result is at an overall combined-search boundary: **True**. No automatic third search was started.

## Reference-method context

Existing validation means were read from the prior CSV files: baseline **7.7593 dB / 0.1655 SSIM**, Gamma 0.3 **16.1704 dB / 0.5933**, and HE **15.3686 dB / 0.4361**.

## Error analysis for the new optimum

- New-best CLAHE images by PSNR: 789.png, 787.png, 696.png, 242.png, 260.png.
- New-worst CLAHE images by PSNR: 114.png, 195.png, 772.png, 113.png, 249.png.
- Input brightness vs. new-best CLAHE PSNR correlation: **-0.0874**.
- High-frequency, clipping, dark-pixel, contrast, and chromaticity proxies are in `error_analysis/extended_error_analysis.csv`. A high-frequency increase is not proof of noise amplification or detail preservation; proxy measurements do not establish color distortion, overexposure, underexposure, or detail loss without perceptual/reference-specific evidence.

Only the new optimum's images were exported because the optimum changed. The processing remains limited to CLAHE; no eval15, adaptive gamma, or machine-learning method was used.
