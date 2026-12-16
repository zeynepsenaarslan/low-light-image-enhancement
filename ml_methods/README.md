# Machine Learning Methods

Deep learning models for low-light enhancement on LOL-v1, trained on Google Colab (T4 GPU).
Each folder is self-contained (`data.py`, `metrics.py`, `model.py`, `train.py`, `evaluate.py`)
and has a Colab notebook that writes the code files, trains, evaluates and saves results to Drive.

| Folder | Method | Learning type | Parameters |
|---|---|---|---|
| `unet/` | U-Net (Ronneberger et al., 2015), adapted for restoration | supervised, end-to-end | 7.76M |
| `retinexnet/` | RetinexNet (Wei et al., BMVC 2018) — DecomNet + EnhanceNet, two-stage training | supervised, Retinex decomposition | 0.445M |
| `zerodce/` | Zero-DCE (Guo et al., CVPR 2020) — DCE-Net + 8 iterative LE-curves | zero-reference (GT not used in training) | 0.079M |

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

| | U-Net | RetinexNet | Zero-DCE |
|---|---|---|---|
| Crop | 128 | 96 | 256 |
| Batch | 16 | 16 | 8 |
| Epochs | 3000 | 300 (Decom) + 300 (Enhance) | 300 |
| LR | 2e-4 → 1e-6 cosine | 1e-3 → 1e-5 cosine | 1e-4 fixed |
| Loss | L1 | Retinex losses (official code weights) | 4 non-reference losses (official code weights) |

## U-Net improvement experiments

The table above is the baseline setting. The experiments below change the U-Net pipeline step by step;
the architecture (7.76M parameters) stays the same.

| # | Experiment | Flags | Crop / batch / epochs |
|---|---|---|---|
| 0 | U-Net baseline | – | 128 / 16 / 3000 |
| 1 | + adaptive gamma | `--gamma` | 128 / 16 / 3000 |
| 2 | + SSIM loss | `--gamma --loss l1_ssim` | 128 / 16 / 3000 |
| 3 | learned gamma target (not kept) | `--gamma_rf --loss l1_ssim` | 128 / 16 / 3000 |
| 5 | **+ crop 256 + EMA (final model)** | `--gamma --loss l1_ssim --ema` | 256 / 8 / 1500 |

Experiments 4 (EMA) and 5 (crop 256) were planned separately and run as one training.
Experiments 2 and 5 use the same number of weight updates (84,000).

Final model:

```bash
python train.py --data_root <LOL> --out runs/unet_gamma_ssim_crop256_ema \
    --gamma --loss l1_ssim --ema --crop 256 --batch_size 8 --epochs 1500 --val_every 25
python evaluate.py --data_root <LOL> --ckpt runs/unet_gamma_ssim_crop256_ema/best.pt --out results/unet_final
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

## Results (eval15, mean)

| Method | PSNR (dB) | SSIM | CIEDE2000 |
|---|---:|---:|---:|
| Zero-DCE | 12.28 | 0.4315 | 24.18 |
| RetinexNet (without BM3D denoising) | 17.87 | 0.5465 | 13.44 |
| U-Net (L1), baseline | 19.22 | 0.7783 | 10.54 |
| 1: + adaptive gamma | 20.31 | 0.7919 | 10.06 |
| 2: + SSIM loss | 20.65 | 0.8247 | 9.70 |
| 3: learned gamma target (not kept) | 20.14 | 0.8195 | 10.29 |
| **5: + crop 256 + EMA (final model)** | **21.21** | **0.8260** | **9.45** |

All U-Net rows use the checkpoint with the best validation PSNR (`best.pt`).

Checkpoints of the final training (eval15):

| Checkpoint | PSNR (dB) | SSIM | CIEDE2000 |
|---|---:|---:|---:|
| **EMA, best (reported)** | **21.21** | **0.8260** | **9.45** |
| EMA, last | 21.29 | 0.8265 | 9.39 |
| Ordinary, best | 20.95 | 0.8243 | 9.67 |
| Ordinary, last | 21.30 | 0.8264 | 9.38 |

- The final model is +1.99 dB PSNR over the baseline. Each setting was trained once and `eval15` has only
  15 images, so differences of a few tenths of a dB should be read with care.
- EMA does not raise the final score; it makes checkpoint selection more stable (mean change between consecutive
  validation PSNR values: 0.199 dB without EMA, 0.040 dB with EMA).
- Adaptive gamma does not help every image: on `179.png` (dark wooden wall) PSNR drops from 20.27 to 13.33 dB in
  experiment 1, because gamma pulls every scene to the same mean brightness and over-brightens naturally dark scenes.
- The learned target gave +0.41 dB for gamma alone (cross-validation on `our485`) but -0.51 dB with the U-Net on `eval15`.
  Its predictions stay close to the mean (0.04 away from the fixed target on average), so they add little information.
