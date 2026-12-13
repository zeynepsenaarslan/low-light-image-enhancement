# Low-Light Image Enhancement

## Project Overview

This repository studies low-light image enhancement on the LOL dataset. The completed classical track contains exploratory data analysis (EDA), Gamma Correction, LAB-luminance Histogram Equalization (HE), CLAHE parameter searches, error analysis, and a CIEDE2000-based final comparison. The repository is organized so a second contributor can add Zero-DCE, SCI, and RetinexNet experiments without changing the established validation split or evaluation conventions.

Classical results use the fixed 97-image validation split. Traditional ML results use the separate shared `ml-models` split of 450 training and 35 validation pairs. These validation protocols are intentionally documented separately. No result below should be interpreted as a test-set result unless explicitly marked `eval15`.

## Dataset

The project uses the LOL low-light image dataset with paired `low` and `high` images. The dataset itself is intentionally excluded from version control by `.gitignore`; place it locally at:

```text
LOLdataset/
├── our485/
│   ├── low/
│   └── high/
└── eval15/
    ├── low/
    └── high/
```

## Train/Validation/Test Split

The shared split is fixed and must not be regenerated:

| Split | Images | Source |
|---|---:|---|
| Classical training | 388 | `LOLdataset/our485` |
| Classical validation | 97 | `LOLdataset/our485` |
| Traditional ML training | 450 | `LOLdataset/our485` |
| Traditional ML validation | 35 | `LOLdataset/our485` |
| Test | 15 | `LOLdataset/eval15` |

The classical membership is recorded in [`validation_split.csv`](./results/classical/gamma/metrics/validation_split.csv). The traditional ML membership is recorded in [`ml_validation_split.csv`](./traditional_ml/data/ml_validation_split.csv). The two validation sets are not interchangeable. The `eval15` set is reserved for final testing and is not used for model fitting or parameter optimization.

## Project Structure

```text
.
├── classical_methods/
│   ├── gamma.py
│   ├── gamma_preprocessing.py
│   ├── gamma_test.py
│   ├── he.py
│   ├── clahe.py
│   ├── clahe_extended_search.py
│   └── classical_evaluation.py
├── dataset_analysis.py
├── eda.py
├── plot_eda.py
├── metrics.py
├── traditional_ml/
│   ├── data/ml_validation_split.csv
│   ├── linear_regression.py
│   ├── polynomial_regression.py
│   ├── random_forest_regression.py
│   ├── adaptive_gamma.py
│   ├── classical_baselines.py
│   └── final_comparison.py
├── results/
│   ├── eda/
│   ├── classical/
│   └── traditional_ml/
├── requirements.txt
└── README.md
```

Bulk datasets, environments, model weights, and large image collections are ignored. Research CSV files, Markdown reports, plots, and selected compact visual outputs remain eligible for version control.

## Installation

Use an isolated environment and install the direct dependencies used by the current classical experiments:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

PyTorch and deep-learning dependencies are intentionally not listed in the root requirements. The traditional ML track uses scikit-learn and runs on CPU.

## Classical Image Enhancement Methods

- **Gamma Correction:** applies `I_out = I_in ** gamma` to normalized pixel values. The selected validation parameter is `gamma=0.3`.
- **Histogram Equalization:** converts BGR to LAB, equalizes only the L channel, and converts back to BGR.
- **CLAHE:** applies OpenCV CLAHE only to LAB-L. The initial search selected `(clipLimit=8.0, tileGridSize=(4,4))`; the extended search selected `(30.0, (2,2))` by validation PSNR.

Existing experiment scripts use Matplotlib's `Agg` backend and save figures at 300 DPI.

## Experimental Results

The following table is read from [`classical_methods_comparison.csv`](./results/classical/final_comparison/classical_methods_comparison.csv). It summarizes the fixed 97-image validation comparison; lower CIEDE2000 is better.

| Method | PSNR (dB) | SSIM | CIEDE2000 | Processing time (ms) |
|---|---:|---:|---:|---:|
| Original Low-Light | 7.7593 | 0.1655 | 35.1337 | N/A |
| Gamma Correction (0.3) | **16.1704** | **0.5933** | 16.1025 | 8.11931 |
| Histogram Equalization | 15.3686 | 0.4361 | **14.3139** | 1.33826 |
| CLAHE (8.0, 4x4) | 12.4691 | 0.4901 | 22.9423 | 1.24440 |
| CLAHE (30.0, 2x2) | 15.5585 | 0.4320 | 14.4053 | 1.26076 |

Gamma Correction is the strongest classical method by validation PSNR and SSIM. HE has the lowest mean CIEDE2000, showing that structural/pixel metrics and perceptual color difference can rank methods differently. These are validation findings, not claims about unseen data.

### Traditional ML validation results

The table below is generated from [`final_comparison_metrics.csv`](./results/traditional_ml/final_comparison_metrics.csv) and uses the 35-image traditional ML validation set. Lower CIEDE2000 is better.

| Method | PSNR (dB) | SSIM | CIEDE2000 | Processing time (ms) |
|---|---:|---:|---:|---:|
| Gamma Correction (0.3) | 16.7132 | 0.6145 | 15.2856 | 6.8654 |
| Histogram Equalization | 15.3970 | 0.4327 | 14.1931 | 1.7086 |
| CLAHE (30.0, 2x2) | 15.6006 | 0.4286 | 14.7824 | 1.4907 |
| Linear Regression | 16.9569 | 0.6570 | 13.0778 | 5.9709 |
| Polynomial Regression (degree 2) | 18.1248 | 0.6709 | 12.2424 | 33.9621 |
| Polynomial Regression (degree 3) | 18.2702 | 0.6749 | 12.1617 | 89.2498 |
| Random Forest Regression | **18.3966** | 0.4820 | **11.5840** | 194.2190 |
| Adaptive Gamma + Linear Regression | 17.7448 | 0.6190 | 13.0156 | 16.8535 |
| Adaptive Gamma + Polynomial Regression | 17.3707 | 0.6162 | 13.4578 | 14.1960 |
| Adaptive Gamma + Random Forest | 17.7691 | 0.6197 | 13.0766 | 35.8439 |

Random Forest achieved the highest PSNR and lowest CIEDE2000, but its SSIM and CPU cost were less favorable. Polynomial regression gave the most balanced PSNR/SSIM among the direct pixel regressors. These are validation results only.

The separate `eval15` Gamma test with the fixed `gamma=0.3` setting is reported in [`GAMMA_TEST_REPORT.md`](./results/classical/gamma/test/GAMMA_TEST_REPORT.md).

## Evaluation Metrics

Shared implementations are provided in [`metrics.py`](./metrics.py):

- `calculate_psnr(reference, prediction)`: scikit-image PSNR with `data_range=255`.
- `calculate_ssim(reference, prediction)`: multichannel SSIM with `channel_axis=2` and `data_range=255`.
- `calculate_ciede2000(reference, prediction)`: converts OpenCV BGR `uint8` images to RGB, normalizes to `[0,1]`, converts to CIELAB with scikit-image, and returns the mean per-pixel CIEDE2000 value.

For fair comparisons, model outputs should be converted to the same OpenCV-style BGR `uint8` representation with values in `[0,255]` before calling these functions. CIEDE2000 is a color-difference measure, while PSNR emphasizes pixel error and SSIM emphasizes structural similarity.

Processing time should measure only the enhancement/model transformation. Image reading, image writing, and metric calculation must be outside the timed region. Color-space conversions that are part of the enhancement method belong inside the timed region.

## Gamma Preprocessing Usage

The reusable function in [`gamma_preprocessing.py`](./classical_methods/gamma_preprocessing.py) has no import-time side effects:

```python
import cv2
from classical_methods.gamma_preprocessing import gamma_correction

low_bgr = cv2.imread("low.png", cv2.IMREAD_COLOR)  # uint8, BGR, [0, 255]
enhanced_bgr = gamma_correction(low_bgr, gamma=0.3)
```

The output preserves the input shape and is `uint8` in `[0,255]`. The implementation preserves the normalization, exponentiation, rounding, clipping, and dtype conversion of the existing Gamma experiment.

## Machine Learning Integration

The project partner can import `gamma_correction` as an optional preprocessing step before a model, after converting model tensors to the documented image format. A model experiment should use the existing validation split, keep `eval15` isolated until final testing, and report the same PSNR, SSIM, CIEDE2000, and transformation-time conventions. Hybrid Gamma-plus-model experiments should state whether Gamma is applied before the model, after the model, or in a learned pipeline.

Traditional ML implementations are in [`traditional_ml/`](./traditional_ml/). Pixel regressors use normalized RGB plus Gaussian local brightness, with deterministic training-pixel sampling to control RAM. Adaptive Gamma models predict image-level Gamma values from brightness, dispersion, entropy, dark-pixel ratio, median, and first-percentile features. Pixel-regression metrics (MAE, MSE, RMSE, R²) and Gamma-label regression metrics are reported separately.

Zero-DCE, SCI, and RetinexNet implementations are intentionally not included in the current classical-only requirements or workflow.

## Reproducibility

1. Put the dataset in the local `LOLdataset/` path described above.
2. Use the existing [`validation_split.csv`](./results/classical/gamma/metrics/validation_split.csv) for classical methods and [`ml_validation_split.csv`](./traditional_ml/data/ml_validation_split.csv) for traditional ML; do not create a new random split.
3. Use the selected validation parameters documented in the relevant reports.
4. Run scripts with the project `.venv` and verify that outputs are written only to the relevant `results/` subdirectory.
5. Keep generated bulk images, fitted model files, caches, and datasets out of Git using [`.gitignore`](./.gitignore).
6. Record new metrics and reports under `results/` without overwriting earlier experiments.

The current repository preparation does not create a commit, push to GitHub, or create a remote repository.

The 60 traditional ML plots are aggregate scientific figures generated from project experiments and do not embed the LOL source images; they are eligible for repository sharing. Bulk original/enhanced/ground-truth images and fitted model binaries remain local.
