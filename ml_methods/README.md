# Machine Learning Methods

Deep learning models for low-light enhancement on LOL-v1, trained on Google Colab (T4 GPU).
Each folder is self-contained (`data.py`, `metrics.py`, `model.py`, `train.py`, `evaluate.py`)
and has a Colab notebook that writes the code files, trains, evaluates and saves results to Drive.

| Folder | Method | Learning type | Parameters |
|---|---|---|---|
| `unet/` | U-Net (Ronneberger et al., 2015), adapted for restoration | supervised, end-to-end | 7.76M |
| `retinexnet/` | RetinexNet (Wei et al., BMVC 2018) — DecomNet + EnhanceNet, two-stage training | supervised, Retinex decomposition | 0.445M |
| `zerodce/` | Zero-DCE (Guo et al., CVPR 2020) — DCE-Net + 8 iterative LE-curves | zero-reference (GT not used in training) | 0.079M |
| `sci/` | SCI (Ma et al., CVPR 2022) — self-calibrated illumination, model and loss from the official code | unsupervised (GT not used in training) | 258 at test time (5,877 in training) |
| `classification/` | Confusion matrix, accuracy, precision, recall, F1 for all methods (see below) | – | – |

## Data split

- **Test:** `eval15` (15 pairs) — never used for training or model selection. Same test set as the classical track.
- **Train / validation:** `our485` → **450 / 35**, listed explicitly in [`ml_validation_split.csv`](./ml_validation_split.csv)
  (identical to `random.Random(42).shuffle` of the sorted file names; first 35 = validation).
- This differs from the classical track's 388 / 97 split, which is used to select classical parameters.
  The two validation sets do not overlap (same seed: `sample` takes the end of the shuffled order, this split takes the start).
  No model is trained on `eval15`, so **all final comparisons are made on `eval15`**.
- U-Net: `train.py --split_csv ml_validation_split.csv` reads the split from the CSV (same result as the default seed split).

## Common settings

- Same augmentation for all models: random crop + horizontal/vertical flip + rot90. No denoising.
- Best checkpoint = highest validation PSNR.
- Metrics on full-resolution `eval15` outputs: PSNR, SSIM (`channel_axis=2`), CIEDE2000 (skimage).
  Computed on float images in [0, 1] (`data_range=1`); outputs are also saved as 8-bit PNG.

| | U-Net | RetinexNet | Zero-DCE | SCI |
|---|---|---|---|---|
| Crop | 128 | 96 | 256 | 256 |
| Batch | 16 | 16 | 8 | 8 |
| Epochs | 3000 | 300 (Decom) + 300 (Enhance) | 300 | 1000 |
| LR | 2e-4 → 1e-6 cosine | 1e-3 → 1e-5 cosine | 1e-4 fixed | 3e-4 fixed, weight decay 3e-4 |
| Loss | L1 | Retinex losses (official code weights) | 4 non-reference losses (official code weights) | fidelity + smoothness (official code) |

SCI: the official code trains on full-size images with batch 1 (about 450,000 updates). Here it uses the same
data pipeline as the other models (256 crops, batch 8, about 56,000 updates). The full official setting is
available with `--batch_size 1 --crop 0 --no_augment`.

## U-Net improvement experiments

The table above is the baseline setting. The experiments below change the U-Net pipeline step by step.
Experiments 0–5 keep the architecture (7.76M parameters); experiment 6 changes the convolution blocks.

| # | Experiment | Flags | Crop / batch / epochs |
|---|---|---|---|
| 0 | U-Net baseline | – | 128 / 16 / 3000 |
| 1 | + adaptive gamma | `--gamma` | 128 / 16 / 3000 |
| 2 | + SSIM loss | `--gamma --loss l1_ssim` | 128 / 16 / 3000 |
| 3 | learned gamma target (not kept) | `--gamma_rf --loss l1_ssim` | 128 / 16 / 3000 |
| 5 | + crop 256 + EMA | `--gamma --loss l1_ssim --ema` | 256 / 8 / 1500 |
| 6 | **+ residual channel-attention blocks (final model)** | `--gamma --loss l1_ssim --ema --block rca` | 256 / 8 / 1500 |

Experiments 4 (EMA) and 5 (crop 256) were planned separately and run as one training.
Experiments 2, 5 and 6 use the same number of weight updates (84,000). Experiment 6 changes only the block type.

Final model:

```bash
python train.py --data_root <LOL> --out runs/unet_rca_crop256_ema --block rca \
    --gamma --loss l1_ssim --ssim_weight 0.2 --ema --ema_decay 0.999 --crop 256 --batch_size 8 --epochs 1500 --val_every 25
python evaluate.py --data_root <LOL> --ckpt runs/unet_rca_crop256_ema/best.pt --out results/unet_rca_crop256_ema
```

- **Adaptive gamma** (`--gamma`): before the network, every low image is gamma-corrected **at full resolution** with
  `gamma = log(target) / log(mean(low))`, clipped to [0.15, 1.0].
  `target` = mean brightness of the **training** GT images (0.454, one fixed number, stored in `config.json`);
  validation/test GT are never used. `evaluate.py` applies the same gamma automatically.
  `evaluate.py --gamma_only` evaluates the gamma step alone (no network).
- **SSIM loss** (`losses.py`): `L1 + 0.2 * (1 - SSIM)`.
- **Learned gamma target** (`gamma_rf.py`): a Random Forest predicts the target brightness per image from the low
  image only. It is fit on the 450 training images; training images get out-of-fold targets.
  `gamma_regression.py` is the preceding feasibility study (linear, ridge, Random Forest, XGBoost; 5-fold CV on `our485`).
- **EMA** (`--ema`): exponential moving average of the weights (decay 0.999).
  `best.pt` / `last.pt` are the EMA weights, `best_raw.pt` / `last_raw.pt` the ordinary weights of the same training.
- **Residual channel attention** (`--block rca`, `model.py`): every double-conv block of the U-Net becomes
  conv-LeakyReLU-conv + squeeze-and-excitation channel attention (reduction 16, at least 8 hidden units)
  + a residual connection (1x1 conv when the channel count changes). 8.17M parameters (+5%).
  Old checkpoints without `block` in `config.json` load as the plain U-Net.

## Results (eval15, mean)

| Method | PSNR (dB) | SSIM | CIEDE2000 |
|---|---:|---:|---:|
| Zero-DCE | 12.28 | 0.4315 | 24.18 |
| SCI | 14.94 | 0.5361 | 21.62 |
| RetinexNet (without BM3D denoising) | 17.87 | 0.5465 | 13.44 |
| U-Net (L1), baseline | 19.22 | 0.7783 | 10.54 |
| 1: + adaptive gamma | 20.31 | 0.7919 | 10.06 |
| 2: + SSIM loss | 20.65 | 0.8247 | 9.70 |
| 3: learned gamma target (not kept) | 20.14 | 0.8195 | 10.29 |
| 5: + crop 256 + EMA | 21.21 | 0.8260 | 9.45 |
| **6: + residual channel attention (final model)** | **22.02** | **0.8269** | **9.12** |

All U-Net rows use the checkpoint with the best validation PSNR (`best.pt`).

Checkpoints of the experiment 5 training (eval15):

| Checkpoint | PSNR (dB) | SSIM | CIEDE2000 |
|---|---:|---:|---:|
| **EMA, best (reported)** | **21.21** | **0.8260** | **9.45** |
| EMA, last | 21.29 | 0.8265 | 9.39 |
| Ordinary, best | 20.95 | 0.8243 | 9.67 |
| Ordinary, last | 21.30 | 0.8264 | 9.38 |

- The final model is +2.80 dB PSNR over the baseline (experiment 5: +1.99 dB; experiment 6 adds +0.81 dB). Each setting was trained once and `eval15` has only
  15 images, so differences of a few tenths of a dB should be read with care.
- EMA does not raise the final score; it makes checkpoint selection more stable (mean change between consecutive
  validation PSNR values: 0.199 dB without EMA, 0.040 dB with EMA).
- Adaptive gamma does not help every image: on `179.png` (dark wooden wall) PSNR drops from 20.27 to 13.33 dB in
  experiment 1, because gamma pulls every scene to the same mean brightness and over-brightens naturally dark scenes.
- The learned target gave +0.41 dB for gamma alone (cross-validation on `our485`) but -0.51 dB with the U-Net on `eval15`.
  Its predictions stay close to the mean (0.04 away from the fixed target on average), so they add little information.

## Visual comparison (eval15)

Input | Zero-DCE | SCI | RetinexNet | U-Net (L1) | final model (experiment 6) | ground truth.
Numbers under each output: PSNR / SSIM of that image.

![22.png](results/visual_comparison/22.png)

![778.png](results/visual_comparison/778.png)

- Zero-DCE over-brightens and amplifies noise into coloured speckles; the image looks washed out.
- SCI stays too dark and has a green tint.
- RetinexNet restores bright colours but leaves strong noise and blotchy textures.
- U-Net (L1) is clean but dull and greyish.
- The final model is closest to the ground truth in brightness and colour (22.png: 29.05 dB, 778.png: 23.63 dB).

Made with the comparison cell that saves every `eval15` image to `ML_Proje/gorsel_karsilastirma/tek_tek/` on Drive.

## Classification metrics (`classification/`)

Enhancement is a regression task, so every pixel is turned into a brightness class (dark / medium / bright,
8-bit luma). The GT class is the true label and the class of the same pixel in the output is the prediction.
The two thresholds are the 1/3 and 2/3 quantiles of the luma of the 450 **training** GT images
(dark ≤ 89 < medium ≤ 142 < bright); test images are not used to choose them. All pixels of the 15 test
images are pooled; precision, recall and F1 are macro averages. These metrics only check the brightness
level, not colour, noise or detail, so PSNR / SSIM / CIEDE2000 stay the main metrics.
`Siniflandirma_Metrikleri_Colab.ipynb` reads the saved output images (no GPU) and also computes the
classical methods on `eval15`.

| Method | Accuracy | Precision | Recall | F1 | PSNR | SSIM | CIEDE2000 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Input (no enhancement) | 0.379 | 0.460 | 0.334 | 0.184 | 7.77 | 0.1914 | 37.08 |
| Gamma (0.3) | 0.545 | 0.725 | 0.552 | 0.497 | 16.66 | 0.6416 | 15.80 |
| HE | 0.591 | 0.558 | 0.571 | 0.560 | 14.26 | 0.4247 | 17.34 |
| CLAHE (clip 30, 2x2) | 0.595 | 0.562 | 0.573 | 0.566 | 14.28 | 0.4019 | 16.90 |
| Zero-DCE | 0.454 | 0.548 | 0.448 | 0.385 | 12.28 | 0.4313 | 24.18 |
| SCI | 0.548 | 0.609 | 0.520 | 0.511 | 14.94 | 0.5358 | 21.62 |
| RetinexNet | 0.673 | 0.698 | 0.673 | 0.675 | 17.87 | 0.5463 | 13.44 |
| U-Net (L1), baseline | 0.694 | 0.711 | 0.687 | 0.691 | 19.22 | 0.7778 | 10.54 |
| 1: + adaptive gamma | 0.722 | 0.723 | 0.717 | 0.717 | 20.31 | 0.7914 | 10.06 |
| 2: + SSIM loss | 0.732 | 0.737 | 0.729 | 0.728 | 20.65 | 0.8240 | 9.71 |
| 3: learned gamma target | 0.726 | 0.736 | 0.722 | 0.724 | 20.14 | 0.8189 | 10.29 |
| 5: + crop 256 + EMA | 0.736 | 0.737 | 0.731 | 0.730 | 21.21 | 0.8254 | 9.45 |
| **6: + residual channel attention** | **0.743** | **0.739** | **0.736** | **0.733** | **22.02** | **0.8262** | **9.13** |

PSNR / SSIM / CIEDE2000 in this table are computed from the saved 8-bit PNG outputs, so SSIM can differ from the
results table above by about 0.0005.

- The ranking mostly follows PSNR; every U-Net improvement except experiment 3 also raises F1.
- Zero-DCE over-brightens (41.8% of dark GT pixels become bright), SCI under-brightens
  (69.4% of medium GT pixels stay dark).
- Fixed gamma moves only 12.2% of bright GT pixels to the bright class.
- In the supervised models, dark and bright are almost never confused (< 5%); errors are between neighbouring classes.

Per-class precision (P), recall (R) and F1 (all pixels of `eval15`):

| Method | Dark P | Dark R | Dark F1 | Medium P | Medium R | Medium F1 | Bright P | Bright R | Bright F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Input (no enhancement) | 0.380 | 1.000 | 0.550 | 0.000 | 0.000 | 0.000 | 1.000 | 0.000 | 0.001 |
| Gamma (0.3) | 0.821 | 0.721 | 0.768 | 0.369 | 0.814 | 0.507 | 0.985 | 0.122 | 0.217 |
| HE | 0.710 | 0.662 | 0.685 | 0.338 | 0.268 | 0.299 | 0.625 | 0.783 | 0.695 |
| CLAHE (clip 30, 2x2) | 0.689 | 0.730 | 0.709 | 0.350 | 0.291 | 0.318 | 0.648 | 0.697 | 0.672 |
| Zero-DCE | 0.962 | 0.215 | 0.352 | 0.226 | 0.152 | 0.182 | 0.454 | 0.976 | 0.620 |
| SCI | 0.566 | 0.889 | 0.691 | 0.302 | 0.286 | 0.294 | 0.958 | 0.385 | 0.549 |
| RetinexNet | 0.853 | 0.662 | 0.745 | 0.457 | 0.647 | 0.536 | 0.785 | 0.709 | 0.745 |
| U-Net (L1), baseline | 0.814 | 0.777 | 0.795 | 0.474 | 0.632 | 0.542 | 0.844 | 0.652 | 0.736 |
| 1: + adaptive gamma | 0.861 | 0.717 | 0.783 | 0.535 | 0.624 | 0.576 | 0.773 | 0.810 | 0.791 |
| 2: + SSIM loss | 0.884 | 0.717 | 0.792 | 0.547 | 0.663 | 0.600 | 0.779 | 0.805 | 0.792 |
| 3: learned gamma target | 0.869 | 0.736 | 0.797 | 0.515 | 0.659 | 0.578 | 0.824 | 0.772 | 0.797 |
| 5: + crop 256 + EMA | 0.883 | 0.726 | 0.797 | 0.554 | 0.637 | 0.593 | 0.774 | 0.831 | 0.801 |
| **6: + residual channel attention** | 0.889 | 0.727 | 0.800 | 0.546 | 0.589 | 0.567 | 0.782 | 0.891 | 0.833 |

The medium class is the hardest for every method, because it borders both other classes.

Confusion matrices (rows = GT class, each row sums to 100%; columns = class in the output):

![Confusion matrices](classification/results/confusion_matrix_tum_modeller.png)

Files in [`classification/results/`](classification/results/): `siniflandirma_metrikleri.csv` (summary table),
`sinif_bazinda_ve_matrisler.csv` (per-class scores and raw pixel counts of every confusion matrix),
`confusion_matrix_tum_modeller.png`.
