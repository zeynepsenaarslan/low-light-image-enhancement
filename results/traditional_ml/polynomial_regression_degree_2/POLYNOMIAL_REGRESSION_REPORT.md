# Polynomial Regression Report

This degree-2 model expands the normalized RGB and local-brightness features before linear regression. Training used 100,000 deterministic pixels from the 450 training pairs; evaluation used 35 independent validation images.

Validation summary: PSNR 18.1248 dB, SSIM 0.6709, CIEDE2000 12.2424, CPU processing time 33.9621 ms/image. Pixel regression MAE 0.1159, MSE 0.0218, RMSE 0.1476, and R² 0.5138.

The nonlinear expansion improved validation quality over linear regression at a higher computational cost and with increased feature complexity.
