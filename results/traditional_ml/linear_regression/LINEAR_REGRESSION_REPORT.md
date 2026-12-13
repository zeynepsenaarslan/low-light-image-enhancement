# Linear Regression Report

Linear regression predicts normalized RGB ground-truth pixels from normalized input RGB and Gaussian local brightness. Training used 100,000 deterministic pixels sampled from the 450 training pairs; evaluation used the separate 35-image validation split.

Validation summary: PSNR 16.9569 dB, SSIM 0.6570, CIEDE2000 13.0778, CPU processing time 5.9709 ms/image. Pixel regression MAE 0.1276, MSE 0.0256, RMSE 0.1599, and R² 0.4294.

The model is fast and interpretable, but its linear hypothesis limits nonlinear tone and color correction.
