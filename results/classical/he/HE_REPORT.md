# Histogram Equalization (HE) Report

## Method and scope

Histogram Equalization was applied with OpenCV after converting each BGR image to LAB. Only the L (Lightness) channel was equalized with `cv2.equalizeHist`; the a/b colour channels were not independently equalized. The result was converted back to BGR.

The fixed Gamma validation split was reused: **97 images from `our485`**, with no new split and no `eval15`. Existing EDA and Gamma outputs were read only.

## Mean validation results

| Method | PSNR (dB) | SSIM | Processing time (ms/image) |
|---|---:|---:|---:|
| Baseline | 7.7593 | 0.1655 | N/A |
| Gamma 0.3 | 16.1704 | 0.5933 | 8.11931 |
| Histogram Equalization | 15.3686 | 0.4361 | 1.33826 |

HE changes relative to baseline: **7.6092 dB PSNR** and **0.2705 SSIM**. Relative to Gamma 0.3, HE changes PSNR by **-0.8018 dB** and SSIM by **-0.1573**.

## Error analysis

- HE's five highest-PSNR images: 633.png, 620.png, 162.png, 611.png, 704.png.
- HE's five lowest-PSNR images: 769.png, 779.png, 789.png, 787.png, 476.png.
- Gamma's previously selected best images were also evaluated with HE: 751.png, 198.png, 230.png, 709.png, 185.png.
- Gamma's previously selected worst images were also evaluated with HE: 114.png, 113.png, 195.png, 82.png, 639.png.
- Input brightness vs. HE PSNR Pearson correlation: **0.2454**.
- High-frequency energy increased for **100.0%** of images (`Laplacian variance HE / original > 1`). This is a noise/detail proxy and does not prove noise amplification.
- Mean global contrast ratio (HE/original): **9.7026**. This supports a contrast-change observation, but not necessarily excessive contrast.
- Mean high-intensity clipping fraction changed from **0.0000** to **0.0202**; mean dark-pixel fraction changed from **0.6539** to **0.0521**. These are exposure proxies, not definitive perceptual overexposure/underexposure labels.
- Mean chromaticity shift (original to HE): **0.098776**. This quantifies colour change; it does not alone establish visible colour distortion.

Detail-loss and noise conclusions remain limited because no independent noise-free or detail mask is available. All unsupported possibilities are therefore reported as proxies rather than definitive findings.

## Advantages and limitations

HE is simple, fast, and can increase global contrast without independently equalizing RGB channels. Applying it only to LAB-L helps preserve chromatic relationships better than per-channel RGB equalization. However, global HE is not illumination-aware: it can over-amplify local noise, produce unnatural contrast, alter colour indirectly through luminance/chroma interactions, and does not adapt to spatially varying lighting. The reported values are validation-set results only.
