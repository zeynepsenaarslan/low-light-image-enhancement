# Adaptive Gamma Linear Regression Report

Six image-level features predict gamma: mean brightness, standard deviation, entropy, dark-pixel ratio, median intensity, and the first-percentile intensity. Training gamma labels were generated only from the 450 training pairs by selecting the best gamma from 0.1--0.9 using training-pair PSNR.

Validation summary: PSNR 17.7448 dB, SSIM 0.6190, CIEDE2000 13.0156, CPU processing time 16.8535 ms/image. Gamma-label MAE 0.0482, MSE 0.0035, RMSE 0.0588, and R² 0.2618.

This model improved over fixed gamma 0.3, but the label-prediction task remains limited by the coarse gamma grid and image-level feature representation.
