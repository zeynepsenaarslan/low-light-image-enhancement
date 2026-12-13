# Random Forest Regression Report

The Random Forest predicts normalized RGB ground-truth pixels from normalized RGB and local-brightness features. It used 50 trees, depth 18, minimum leaf size 4, deterministic 100,000-pixel training sampling, and CPU parallelism.

Validation summary: PSNR 18.3966 dB, SSIM 0.4820, CIEDE2000 11.5840, CPU processing time 194.2190 ms/image. Pixel regression MAE 0.1090, MSE 0.0191, RMSE 0.1384, and R² 0.5726.

The model achieved the highest PSNR and lowest CIEDE2000 among the evaluated traditional methods, while its lower SSIM and much higher processing time show that pixelwise error reduction does not guarantee structural similarity or efficiency.
