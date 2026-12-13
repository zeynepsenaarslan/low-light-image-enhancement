# Adaptive Gamma Random Forest Report

The Random Forest predicts the best gamma from six image-level brightness and intensity-distribution features. Gamma labels were generated only from the 450 training pairs, and the 35-image validation set was held out for evaluation.

Validation summary: PSNR 17.7691 dB, SSIM 0.6197, CIEDE2000 13.0766, CPU processing time 35.8439 ms/image. Gamma-label MAE 0.0476, MSE 0.0033, RMSE 0.0573, and R² 0.2982.

It produced the strongest adaptive-gamma validation result and the best gamma-label R², but remained slower than adaptive linear regression and below direct pixel-regression models in PSNR.
