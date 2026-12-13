# Traditional Machine-Learning Comparison

All traditional ML and classical baseline results below use the shared `our485` split with 450 training and 35 validation images. The `eval15` test set was not read or used for training, selection, or reporting.

The pixel-regression models use normalized RGB values and a Gaussian local-brightness feature. Training pixels are sampled deterministically to control RAM. Adaptive Gamma labels are generated from the new training images only by selecting the gamma with the highest training-pair PSNR; validation labels are used only for post-hoc analysis.

## Results

| method | mean_psnr | mean_ssim | mean_ciede2000 | mean_processing_time_ms | model | gamma_mae | gamma_mse | gamma_rmse | gamma_r2 | pixel_mae | pixel_mse | pixel_rmse | pixel_r2 | degree | validation_images |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Gamma Correction (0.3) | 16.71323604165383 | 0.6145181034257039 | 15.285560417175294 | 6.865385716914067 | Gamma Correction (0.3) |  |  |  |  |  |  |  |  |  | 35 |
| Histogram Equalization | 15.396971704614794 | 0.43267968171803345 | 14.193125970023019 | 1.7085622031507748 | Histogram Equalization |  |  |  |  |  |  |  |  |  | 35 |
| CLAHE (30.0, 2x2) | 15.600590034109457 | 0.42863639794422903 | 14.78243225642613 | 1.4906882657669485 | CLAHE (30.0, 2x2) |  |  |  |  |  |  |  |  |  | 35 |
|  | 17.74475708134323 | 0.6190073125443596 | 13.015632016318184 | 16.85345770924219 | adaptive_gamma_linear | 0.04817143186342911 | 0.0034590161471348135 | 0.05881340108457267 | 0.26179533445293646 |  |  |  |  |  | 35 |
|  | 17.370658538036597 | 0.6161894374081042 | 13.457806886945452 | 14.196033684337246 | adaptive_gamma_polynomial_degree_2 | 0.053656968612951585 | 0.004761746114006474 | 0.06900540641142891 | -0.01622630481845455 |  |  |  |  |  | 35 |
|  | 17.76912507042721 | 0.6197327921494991 | 13.076575197492327 | 35.84390914433503 | adaptive_gamma_random_forest | 0.04759333338642387 | 0.0032885644565297753 | 0.05734600645668166 | 0.2981722196430361 |  |  |  |  |  | 35 |
|  | 16.71323604165383 | 0.6145181034257039 | 15.285560417175294 | 5.110946199524084 | Fixed Gamma (0.3) |  |  |  |  |  |  |  |  |  | 35 |
|  | 16.956882252424993 | 0.6569691457102718 | 13.077818066733224 | 5.97089885434668 | Linear Regression |  |  |  |  | 0.12762591242790222 | 0.02556312084197998 | 0.15988471109515126 | 0.42940205335617065 |  | 35 |
|  | 18.396568302502175 | 0.4820070340564324 | 11.583976105281286 | 194.2190303117968 | Random Forest Regression |  |  |  |  | 0.10902910267966123 | 0.019149401742624424 | 0.13838136342233526 | 0.5725635428439282 |  | 35 |
|  | 18.12482719039978 | 0.6708982757751625 | 12.242380278451103 | 33.96209499499361 | Polynomial Regression degree 2 |  |  |  |  | 0.115911103785038 | 0.021784164011478424 | 0.14759459343579773 | 0.5137526392936707 | 2.0 | 35 |
|  | 18.270226007227112 | 0.6748543758095239 | 12.16169195175171 | 89.24978400214708 | Polynomial Regression degree 3 |  |  |  |  | 0.11540155112743378 | 0.022311624139547348 | 0.14937076065799273 | 0.5019791126251221 | 3.0 | 35 |

## Interpretation protocol

PSNR, SSIM, and CIEDE2000 are computed on full-resolution BGR uint8 outputs through the shared project metric functions. MAE, MSE, RMSE, and R² are reported separately for pixel regression or Gamma-label regression. Processing time contains feature extraction, model inference, and enhancement transformation, but excludes image I/O and metric calculation. All timings are CPU timings from this environment and should not be treated as GPU-equivalent.

No claim about noise, detail loss, or color distortion is treated as a measurement unless supported by the saved quantitative proxies and visual inspection. The deep-learning branch contains code and README-level eval15 summaries, but no raw checkpoints/per-image outputs in the branch; therefore those values are not merged into this validation table.
