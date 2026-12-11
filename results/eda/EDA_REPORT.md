# EDA Report

## Scope

- Dataset split: `LOLdataset/our485`
- Matched image pairs in the existing statistics CSV: **485**
- CSV inputs were read only; no dataset image or CSV was modified.
- New figures were rendered with Matplotlib's `Agg` backend at **300 DPI**.

## Validation

- `dataset_statistics.csv` contains 485 image rows and the required brightness, contrast, PSNR, and SSIM columns.
- `summary_statistics.csv` reports `count = 485` for each metric column.
- The five visual comparison pairs are: 10.png, 100.png, 101.png, 102.png, 103.png.

## Observations

- Mean brightness: low-light **15.48**, normal-light **116.92**.
- Mean contrast (grayscale standard deviation): low-light **10.40**, normal-light **45.96**.
- Mean baseline PSNR: **7.74 dB**; mean SSIM: **0.178**.

The aggregate statistics show that the low-light images are substantially darker and have lower average grayscale contrast than their normal-light counterparts. This report is limited to EDA; no enhancement method or machine-learning model was applied.

## Generated outputs

- `results/eda/brightness_distribution.png`
- `results/eda/contrast_distribution.png`
- `results/eda/five_image_pairs_comparison.png`
- `results/eda/five_pair_pixel_intensity_histograms.png`
