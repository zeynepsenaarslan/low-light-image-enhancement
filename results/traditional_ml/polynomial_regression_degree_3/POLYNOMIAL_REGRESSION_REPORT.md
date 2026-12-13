# Polynomial Regression Report

This degree-3 model uses cubic feature expansion followed by linear regression. Training used 100,000 deterministic pixels from the 450 training pairs; evaluation used 35 independent validation images.

Validation summary: PSNR 18.2702 dB, SSIM 0.6749, CIEDE2000 12.1617, CPU processing time 89.2498 ms/image. Pixel regression MAE 0.1154, MSE 0.0223, RMSE 0.1494, and R² 0.5020.

The degree-3 model produced a small PSNR/SSIM gain over degree 2, but required substantially more CPU time and did not improve pixel MSE or R².
