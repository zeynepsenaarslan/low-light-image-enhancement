# Research Log

## Repository preparation

This log records reproducibility and resource-management issues encountered while preparing the traditional machine-learning track. No new experiment is launched by the GitHub packaging step.

### Data and protocol

- The `ml-models` branch supplied a fixed `ml_validation_split.csv` with 450 training and 35 validation pairs from `our485`; the split was copied unchanged to `traditional_ml/data/`.
- The classical track uses a separate 388/97 split. The two validation protocols are not merged.
- `eval15` was not read for traditional ML fitting, model selection, or validation reporting.
- Local image checks confirmed the paired images are 400×600 RGB/BGR images.

### Resource-management decisions

- Pixel regressors do not load every training pixel into memory. They use deterministic, controlled sampling capped at 100,000 pixels.
- Random Forest uses a bounded tree configuration, leaf regularization, subsampling, and CPU parallelism.
- Fitted `.pkl` files and bulk image outputs are excluded from GitHub. Per-image CSV metrics, reports, and aggregate plots are retained.
- Only scientific aggregate plots are shareable in the repository preparation; generated image collections remain local because dataset redistribution permission is not assumed.

### Problems and corrections

1. The first adaptive-Gamma implementation spent unnecessary time calculating full image metrics while generating training labels. Since PSNR is monotonic in MSE for a fixed data range, training labels were regenerated using the equivalent MSE selection criterion, with PSNR retained for final evaluation.
2. The adaptive predictor initially received only image pixels, while its lookup used image names. The predictor interface was corrected so the image name is passed explicitly; the validation run then completed successfully.
3. Final report generation depended on the optional `tabulate` package. This was removed from the workflow by replacing it with an internal Markdown-table writer; no additional dependency was installed.
4. Comparison-image output was reduced to best/worst representative validation examples per method. Clean per-image outputs and all CSV metrics remain available locally, while the GitHub package excludes bulk images.

### Interpretation limitations

- Processing times are CPU measurements from this environment and are not GPU-equivalent.
- PSNR, SSIM, CIEDE2000, and regression metrics measure different properties; a single ranking is not scientifically sufficient.
- Visual observations about noise, detail loss, or color distortion are not treated as measured findings without a corresponding quantitative proxy.
- The deep-learning branch contains training/evaluation code and README-level `eval15` summaries, but no raw checkpoints or per-image outputs suitable for a matched validation comparison. Those values are therefore not included in the traditional ML validation table.
