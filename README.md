# Low-Light Image Enhancement

## Project Overview

This repository studies low-light image enhancement on the LOL dataset. The completed classical track contains exploratory data analysis (EDA), Gamma Correction, LAB-luminance Histogram Equalization (HE), CLAHE parameter searches, error analysis, and a CIEDE2000-based final comparison. The repository is organized so a second contributor can add Zero-DCE, SCI, and RetinexNet experiments without changing the established validation split or evaluation conventions.

All reported classical results below are from the fixed `our485` validation set of 97 image pairs unless explicitly marked as `eval15`. No machine-learning model is included yet.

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
| Training | 388 | `LOLdataset/our485` |
| Validation | 97 | `LOLdataset/our485` |
| Test | 15 | `LOLdataset/eval15` |

The validation membership is recorded in [`validation_split.csv`](./results/classical/gamma/metrics/validation_split.csv). The `eval15` set is reserved for final testing and is not used for parameter optimization.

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
├── results/
│   ├── eda/
│   └── classical/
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

PyTorch and other machine-learning dependencies are intentionally not listed yet.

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

Zero-DCE, SCI, and RetinexNet implementations are intentionally not included in the current classical-only requirements or workflow.

## Reproducibility

1. Put the dataset in the local `LOLdataset/` path described above.
2. Use the existing [`validation_split.csv`](./results/classical/gamma/metrics/validation_split.csv); do not create a new random split.
3. Use the selected validation parameters documented in the relevant reports.
4. Run scripts with the project `.venv` and verify that outputs are written only to the relevant `results/` subdirectory.
5. Keep generated bulk images and datasets out of Git using [`.gitignore`](./.gitignore).
6. Record new metrics and reports under `results/` without overwriting earlier experiments.

The current repository preparation does not create a commit, push to GitHub, or create a remote repository.
