# Gamma Correction Report

## Evaluation scope

- Dataset: `LOLdataset/our485`
- Validation split: 97 of 485 matched pairs (20%), `random seed = 42`.
- The split is persisted in `metrics/validation_split.csv` for reuse by later methods.
- `eval15` was not used.
- Processing time includes only normalized gamma transformation and excludes image I/O and PSNR/SSIM calculation.

## Algorithm

For every pixel, the normalized value was transformed with:

`I_out = I_in ** gamma`

and converted back to an 8-bit image. No HE, CLAHE, or machine-learning method was applied.

## Selection

The selected parameter is **gamma = 0.3**, because it produced the highest validation mean PSNR: **16.1704 dB**. Its mean SSIM was **0.5933** and mean processing time was **0.00811931 seconds/image**.

## Outputs

Per-gamma results are in `metrics/gamma_results.csv`; per-image metrics are in `metrics/per_image_metrics_gamma_*.csv`. Clean original, ground-truth, and enhanced images are stored separately, while comparisons contain only annotated visualizations.
