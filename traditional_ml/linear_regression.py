"""Pixel-wise Linear Regression baseline for paired low-light enhancement."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

from .common import (
    FEATURE_NAMES, OUTPUT, image_features, image_targets, load_pairs, load_split,
    regression_metrics, save_distributions, save_error_analysis, save_model_outputs,
    save_pickle, save_pixel_histogram, save_regression_diagnostics, sample_training_pixels,
)


MODEL_NAME = "linear_regression"


def _predict_image(model: LinearRegression, image_bgr: np.ndarray) -> np.ndarray:
    height, width = image_bgr.shape[:2]
    prediction_rgb = model.predict(image_features(image_bgr)).reshape(height, width, 3)
    prediction_rgb = np.clip(prediction_rgb, 0.0, 1.0)
    return cv2.cvtColor((prediction_rgb * 255.0).round().astype(np.uint8), cv2.COLOR_RGB2BGR)


def run() -> pd.DataFrame:
    train_names, validation_names = load_split()
    train_pairs, validation_pairs = load_pairs(train_names), load_pairs(validation_names)
    features, targets = sample_training_pixels(train_pairs)
    model = LinearRegression()
    model.fit(features, targets)
    model_dir = OUTPUT / MODEL_NAME
    (model_dir / "models").mkdir(parents=True, exist_ok=True)
    save_pickle({"model": model, "feature_names": FEATURE_NAMES, "sampled_pixels": len(features)}, model_dir / "models" / "linear_regression.pkl")

    details = save_model_outputs(MODEL_NAME, validation_names, validation_pairs, lambda image: _predict_image(model, image), "Linear Regression")
    actual, predicted = [], []
    for name in validation_names:
        low, high = validation_pairs[name]
        actual.append(image_targets(high))
        predicted.append(model.predict(image_features(low)))
    actual_array, predicted_array = np.concatenate(actual), np.concatenate(predicted)
    pixel_metrics = regression_metrics(actual_array, predicted_array)
    pd.DataFrame([pixel_metrics | {"sampled_training_pixels": len(features)}]).to_csv(model_dir / "metrics" / "pixel_regression_metrics.csv", index=False)
    pd.DataFrame([{
        "model": "Linear Regression", "mean_psnr": details.psnr.mean(), "mean_ssim": details.ssim.mean(),
        "mean_ciede2000": details.ciede2000.mean(), "mean_processing_time_ms": details.processing_time_ms.mean(),
        **{f"pixel_{key}": value for key, value in pixel_metrics.items()},
    }]).to_csv(model_dir / "metrics" / "summary.csv", index=False)
    save_regression_diagnostics(model_dir, actual_array, predicted_array, FEATURE_NAMES)
    save_distributions(MODEL_NAME, details)
    save_pixel_histogram(MODEL_NAME, validation_pairs, details)
    save_error_analysis(MODEL_NAME, details, validation_pairs)
    return details


if __name__ == "__main__":
    run()
