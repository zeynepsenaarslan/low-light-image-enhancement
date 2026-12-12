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

## Improvement experiment: adaptive gamma + U-Net

`train.py --gamma`: before the network, every low image is gamma-corrected **at full resolution** with
`gamma = log(target) / log(mean(low))`, clipped to [0.15, 1.0].
`target` = mean brightness of the **training** GT images (one fixed number, stored in `config.json`);
validation/test GT are never used. `evaluate.py` applies the same gamma automatically.
`evaluate.py --gamma_only` evaluates the gamma step alone (no network).

## Results (eval15, mean)

| Method | PSNR (dB) | SSIM | CIEDE2000 |
|---|---:|---:|---:|
| Zero-DCE | 12.28 | 0.4315 | 24.18 |
| RetinexNet | — | — | — |
| U-Net (L1) | 19.22 | 0.7783 | 10.54 |
| **Adaptive gamma + U-Net (L1)** | **20.31** | **0.7919** | **10.06** |

Adaptive gamma improves the mean on all three metrics (+1.09 dB PSNR), but not on every image:
on `179.png` (dark wooden wall) PSNR drops from 20.27 to 13.33 dB, because gamma pulls every scene to the
same mean brightness and desaturates colours — naturally dark scenes are over-brightened.
