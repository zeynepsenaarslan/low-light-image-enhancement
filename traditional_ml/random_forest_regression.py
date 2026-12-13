"""CPU-controlled Random Forest pixel regression for low-light enhancement."""

from __future__ import annotations

import cv2
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor

from .common import (
    FEATURE_NAMES, OUTPUT, image_features, image_targets, load_pairs, load_split,
    regression_metrics, save_distributions, save_error_analysis, save_model_outputs,
    save_pickle, save_pixel_histogram, save_regression_diagnostics, sample_training_pixels,
)


MODEL_NAME = "random_forest_regression"


def _predict_image(model: RandomForestRegressor, image_bgr: np.ndarray) -> np.ndarray:
    height, width = image_bgr.shape[:2]
    prediction_rgb = np.clip(model.predict(image_features(image_bgr)), 0.0, 1.0).reshape(height, width, 3)
    return cv2.cvtColor((prediction_rgb * 255.0).round().astype(np.uint8), cv2.COLOR_RGB2BGR)


def run() -> pd.DataFrame:
    train_names, validation_names = load_split()
    train_pairs, validation_pairs = load_pairs(train_names), load_pairs(validation_names)
    features, targets = sample_training_pixels(train_pairs, max_pixels=100_000)
    model = RandomForestRegressor(
        n_estimators=50, max_depth=18, min_samples_leaf=4, max_features=1.0,
        max_samples=0.8, n_jobs=-1, random_state=42,
    )
    model.fit(features, targets)
    model_dir = OUTPUT / MODEL_NAME
    (model_dir / "models").mkdir(parents=True, exist_ok=True)
    save_pickle({
        "model": model, "feature_names": FEATURE_NAMES, "sampled_pixels": len(features),
        "hyperparameters": model.get_params(),
    }, model_dir / "models" / "random_forest.pkl")
    details = save_model_outputs(MODEL_NAME, validation_names, validation_pairs, lambda image: _predict_image(model, image), "Random Forest Regression")
    actual, predicted = [], []
    for name in validation_names:
        low, high = validation_pairs[name]
        actual.append(image_targets(high))
        predicted.append(model.predict(image_features(low)))
    actual_array, predicted_array = np.concatenate(actual), np.concatenate(predicted)
    pixel_metrics = regression_metrics(actual_array, predicted_array)
    pd.DataFrame([pixel_metrics | {"sampled_training_pixels": len(features), "n_estimators": 50, "max_depth": 18}]).to_csv(model_dir / "metrics" / "pixel_regression_metrics.csv", index=False)
    pd.DataFrame([{
        "model": "Random Forest Regression", "mean_psnr": details.psnr.mean(), "mean_ssim": details.ssim.mean(),
        "mean_ciede2000": details.ciede2000.mean(), "mean_processing_time_ms": details.processing_time_ms.mean(),
        **{f"pixel_{key}": value for key, value in pixel_metrics.items()},
    }]).to_csv(model_dir / "metrics" / "summary.csv", index=False)
    save_regression_diagnostics(model_dir, actual_array, predicted_array, FEATURE_NAMES, model)
    save_distributions(MODEL_NAME, details)
    save_pixel_histogram(MODEL_NAME, validation_pairs, details)
    save_error_analysis(MODEL_NAME, details, validation_pairs)
    return details


if __name__ == "__main__":
    run()
