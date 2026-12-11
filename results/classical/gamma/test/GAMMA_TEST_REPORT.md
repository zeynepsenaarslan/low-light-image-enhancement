# Gamma Correction eval15 Test Report

## Scope

- Dataset: `LOLdataset/eval15`
- Test pairs: **15**
- Fixed parameter: **gamma = 0.3**
- The existing Gamma Correction implementation was reused without modification.
- No validation split, parameter optimization, training, or evaluation-set tuning was performed.
- Existing validation outputs were not changed.

## Metrics

| Metric | Mean |
|---|---:|
| PSNR (dB) | 16.6598 |
| SSIM | 0.6416 |
| CIEDE2000 | 15.8029 |
| Processing time (ms/image) | 7.39048 |

Processing time contains only the Gamma Correction transformation. Image reading/writing and metric calculations are outside the timed region. CIEDE2000 was calculated after BGR-to-RGB conversion, normalization to [0, 1], RGB-to-CIELAB conversion, and per-pixel comparison with the ground truth.

Clean images are stored separately from annotated three-way comparisons. All saved clean images preserve their original dimensions.
