"""Polynomial pixel regression with degree-2 and degree-3 validation comparison."""

from __future__ import annotations

import cv2
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

from .common import (
    FEATURE_NAMES, OUTPUT, image_features, image_targets, load_pairs, load_split,
    regression_metrics, save_distributions, save_error_analysis, save_model_outputs,
    save_pickle, save_pixel_histogram, save_regression_diagnostics, sample_training_pixels,
)


def _predict_image(model, image_bgr: np.ndarray) -> np.ndarray:
    height, width = image_bgr.shape[:2]
    prediction_rgb = np.clip(model.predict(image_features(image_bgr)), 0.0, 1.0).reshape(height, width, 3)
    return cv2.cvtColor((prediction_rgb * 255.0).round().astype(np.uint8), cv2.COLOR_RGB2BGR)


def run_degree(degree: int) -> pd.DataFrame:
    train_names, validation_names = load_split()
    train_pairs, validation_pairs = load_pairs(train_names), load_pairs(validation_names)
    features, targets = sample_training_pixels(train_pairs)
    model = Pipeline([
        ("polynomial_features", PolynomialFeatures(degree=degree, include_bias=True)),
        ("scaler", StandardScaler()),
        ("regressor", LinearRegression()),
    ])
    model.fit(features, targets)
    model_name = f"polynomial_regression_degree_{degree}"
    model_dir = OUTPUT / model_name
    (model_dir / "models").mkdir(parents=True, exist_ok=True)
    save_pickle({"model": model, "feature_names": FEATURE_NAMES, "degree": degree, "sampled_pixels": len(features)}, model_dir / "models" / "model.pkl")
    details = save_model_outputs(model_name, validation_names, validation_pairs, lambda image: _predict_image(model, image), f"Polynomial Regression (degree {degree})")
    actual, predicted = [], []
    for name in validation_names:
        low, high = validation_pairs[name]
        actual.append(image_targets(high))
        predicted.append(model.predict(image_features(low)))
    actual_array, predicted_array = np.concatenate(actual), np.concatenate(predicted)
    pixel_metrics = regression_metrics(actual_array, predicted_array)
    pd.DataFrame([pixel_metrics | {"degree": degree, "sampled_training_pixels": len(features)}]).to_csv(model_dir / "metrics" / "pixel_regression_metrics.csv", index=False)
    pd.DataFrame([{
        "model": f"Polynomial Regression degree {degree}", "degree": degree,
        "mean_psnr": details.psnr.mean(), "mean_ssim": details.ssim.mean(), "mean_ciede2000": details.ciede2000.mean(),
        "mean_processing_time_ms": details.processing_time_ms.mean(),
        **{f"pixel_{key}": value for key, value in pixel_metrics.items()},
    }]).to_csv(model_dir / "metrics" / "summary.csv", index=False)
    save_regression_diagnostics(model_dir, actual_array, predicted_array, FEATURE_NAMES)
    save_distributions(model_name, details)
    save_pixel_histogram(model_name, validation_pairs, details)
    save_error_analysis(model_name, details, validation_pairs)
    return details


def run() -> pd.DataFrame:
    summaries = []
    for degree in (2, 3):
        details = run_degree(degree)
        summaries.append({"degree": degree, "mean_psnr": details.psnr.mean(), "mean_ssim": details.ssim.mean(), "mean_ciede2000": details.ciede2000.mean()})
    summary = pd.DataFrame(summaries)
    summary.to_csv(OUTPUT / "polynomial_regression_degree_comparison.csv", index=False)
    return summary


if __name__ == "__main__":
    run()
