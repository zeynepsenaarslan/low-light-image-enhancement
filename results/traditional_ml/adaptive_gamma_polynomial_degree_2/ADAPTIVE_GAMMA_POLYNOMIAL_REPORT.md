# Adaptive Gamma Polynomial Regression Report

This degree-2 model predicts the training-derived best gamma from six image-level brightness and distribution features, then applies that gamma to the validation image.

Validation summary: PSNR 17.3707 dB, SSIM 0.6162, CIEDE2000 13.4578, CPU processing time 14.1960 ms/image. Gamma-label MAE 0.0537, MSE 0.0048, RMSE 0.0690, and R² -0.0162.

The polynomial model did not improve on adaptive linear or adaptive Random Forest regression in this split, indicating that this feature set did not support a stable quadratic mapping.
