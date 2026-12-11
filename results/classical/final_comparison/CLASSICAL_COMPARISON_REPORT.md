# Classical Methods Comparison

## Scope and methodology

This analysis uses the same 97-image validation split recorded in `results/classical/gamma/metrics/validation_split.csv`. The eval15 test set was not used. Saved Original, Gamma, HE, and CLAHE images and existing PSNR/SSIM/processing-time CSV values were read; the enhancement algorithms were not rerun.

For each method, BGR images were converted to RGB, normalized to [0, 1], transformed with `skimage.color.rgb2lab`, and compared with the ground truth using per-pixel `deltaE_ciede2000`. The image score is the mean pixel Delta E. Lower Delta E indicates smaller perceptual color difference from the reference.

## Results

| Method | PSNR (dB) | SSIM | CIEDE2000 | Processing time (ms) |
|---|---:|---:|---:|---:|
| Original Low-Light | 7.7593 | 0.1655 | 35.1337 | N/A |
| Gamma Correction (0.3) | 16.1704 | 0.5933 | 16.1025 | 8.11931 |
| Histogram Equalization | 15.3686 | 0.4361 | 14.3139 | 1.33826 |
| CLAHE (8.0, 4x4) | 12.4691 | 0.4901 | 22.9423 | 1.24440 |
| CLAHE (30.0, 2x2) | 15.5585 | 0.4320 | 14.4053 | 1.26076 |

In this validation comparison, the highest PSNR is achieved by **Gamma Correction (0.3)**, the highest SSIM by **Gamma Correction (0.3)**, the lowest mean CIEDE2000 by **Histogram Equalization**, and the lowest measured enhancement processing time by **CLAHE (8.0, 4x4)**.

## Interpretation

- The baseline is the unenhanced low-light input and provides the reference point for enhancement gains.
- Gamma Correction changes intensity through a global nonlinear mapping; it can improve structural metrics while potentially changing color/lightness relationships.
- Histogram Equalization and CLAHE operate on luminance-related information in LAB in the existing experiments, which can improve local visibility but may increase contrast or amplify artifacts in difficult regions.
- CIEDE2000 measures perceptual color difference, whereas PSNR emphasizes pixel-wise error and SSIM emphasizes structural similarity. Therefore, the method ranking can differ across these metrics; no single metric alone describes all enhancement behavior.
- Processing time values are the existing algorithm timings and exclude image I/O and metric calculation according to the prior experiments. Baseline has no enhancement processing time and is reported as N/A.

## Delta E maps

Maps were generated for the first five validation images in split order: 102.png, 113.png, 114.png, 116.png, 117.png. All 25 maps use the shared color scale [0, 92.4902] for fair visual comparison.

Delta E is a color-difference proxy, not a direct proof of noise amplification, detail loss, overexposure, or underexposure. Such claims require additional targeted measurements and visual inspection.

## Limitations

The comparison is restricted to this fixed validation split and the saved outputs. It does not evaluate generalization to eval15 or introduce additional perceptual/no-reference metrics.
