"""ML-based adaptive Gamma Correction trained from the shared ML split only."""

from __future__ import annotations

import cv2
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

from .common import (
    GAMMA_FEATURE_NAMES, OUTPUT, apply_gamma_float, enhancement_metrics, gamma_features,
    load_pairs, load_split, make_dirs, save_distributions, save_error_analysis,
    save_model_outputs, save_pickle, save_pixel_histogram,
)


GAMMA_GRID = np.arange(0.1, 1.0, 0.1)


def create_gamma_labels(names: list[str], pairs: dict[str, tuple[np.ndarray, np.ndarray]], split_name: str) -> pd.DataFrame:
    rows = []
    for name in names:
        low, high = pairs[name]
        scores = []
        for gamma in GAMMA_GRID:
            enhanced = apply_gamma_float(low, float(gamma))
            # PSNR is a strictly decreasing transform of MSE for fixed data_range;
            # minimizing MSE therefore selects exactly the same gamma as maximizing PSNR.
            scores.append(float(np.mean((high.astype(np.float32) - enhanced.astype(np.float32)) ** 2)))
        best_index = int(np.argmin(scores))
        mse = scores[best_index]
        oracle_psnr = float("inf") if mse == 0 else float(10.0 * np.log10((255.0 ** 2) / mse))
        row = {"image": name, "split": split_name, "optimal_gamma": float(GAMMA_GRID[best_index]), "oracle_psnr": oracle_psnr}
        row.update({key: value for key, value in zip(GAMMA_FEATURE_NAMES, gamma_features(low))})
        rows.append(row)
    return pd.DataFrame(rows)


def _fit_models(labels: pd.DataFrame):
    x = labels[GAMMA_FEATURE_NAMES].to_numpy()
    y = labels["optimal_gamma"].to_numpy()
    models = {
        "adaptive_gamma_linear": LinearRegression(),
        "adaptive_gamma_polynomial_degree_2": Pipeline([
            ("polynomial_features", PolynomialFeatures(degree=2, include_bias=True)),
            ("scaler", StandardScaler()),
            ("regressor", LinearRegression()),
        ]),
        "adaptive_gamma_random_forest": RandomForestRegressor(
            n_estimators=100, max_depth=8, min_samples_leaf=3, n_jobs=-1, random_state=42,
        ),
    }
    for model in models.values():
        model.fit(x, y)
    return models


def _run_predictor(model_name, model, validation_names, validation_pairs, labels):
    dirs = make_dirs(OUTPUT / model_name)
    predicted_rows = []
    predicted_gammas = {}

    def predict(image_bgr, image_name):
        gamma = float(np.clip(model.predict(gamma_features(image_bgr).reshape(1, -1))[0], GAMMA_GRID.min(), GAMMA_GRID.max()))
        predicted_gammas[image_name] = gamma
        return apply_gamma_float(image_bgr, gamma)

    rows = []
    details = save_model_outputs(model_name, validation_names, validation_pairs, predict, f"{model_name.replace('_', ' ').title()}")
    for name in validation_names:
        low, _ = validation_pairs[name]
        gamma = predicted_gammas[name]
        oracle = labels.loc[labels["image"].eq(name), "optimal_gamma"]
        predicted_rows.append({"image": name, "predicted_gamma": gamma, "oracle_gamma": float(oracle.iloc[0])})
    gamma_table = pd.DataFrame(predicted_rows)
    gamma_table["gamma_error"] = gamma_table["predicted_gamma"] - gamma_table["oracle_gamma"]
    gamma_table.to_csv(dirs["metrics"] / "gamma_predictions.csv", index=False)
    regression = {
        "mae": float(np.mean(np.abs(gamma_table.gamma_error))),
        "mse": float(np.mean(gamma_table.gamma_error ** 2)),
        "rmse": float(np.sqrt(np.mean(gamma_table.gamma_error ** 2))),
        "r2": float(1.0 - np.sum(gamma_table.gamma_error ** 2) / np.sum((gamma_table.oracle_gamma - gamma_table.oracle_gamma.mean()) ** 2)),
    }
    summary = pd.DataFrame([{
        "model": model_name, "mean_psnr": details.psnr.mean(), "mean_ssim": details.ssim.mean(),
        "mean_ciede2000": details.ciede2000.mean(), "mean_processing_time_ms": details.processing_time_ms.mean(),
        **{f"gamma_{key}": value for key, value in regression.items()},
    }])
    summary.to_csv(dirs["metrics"] / "summary.csv", index=False)
    save_distributions(model_name, details)
    save_pixel_histogram(model_name, validation_pairs, details)
    save_error_analysis(model_name, details, validation_pairs)
    fig, ax = __import__("matplotlib.pyplot", fromlist=["subplots"]).subplots(figsize=(8, 5))
    ax.hist(gamma_table.predicted_gamma, bins=10, alpha=0.8, label="Predicted gamma")
    ax.hist(gamma_table.oracle_gamma, bins=9, alpha=0.55, label="Oracle training-label gamma")
    ax.set_title("Gamma Prediction Distribution")
    ax.set_xlabel("Gamma")
    ax.set_ylabel("Validation image count")
    ax.legend()
    fig.tight_layout()
    fig.savefig(dirs["plots"] / "gamma_prediction_distribution.png", dpi=300)
    __import__("matplotlib.pyplot", fromlist=["close"]).close(fig)
    save_pickle({"model": model, "feature_names": GAMMA_FEATURE_NAMES, "gamma_grid": GAMMA_GRID.tolist()}, dirs["models"] / "model.pkl")
    return details, summary


def run() -> pd.DataFrame:
    train_names, validation_names = load_split()
    train_pairs, validation_pairs = load_pairs(train_names), load_pairs(validation_names)
    labels = create_gamma_labels(train_names, train_pairs, "train")
    validation_labels = create_gamma_labels(validation_names, validation_pairs, "validation")
    labels_all = pd.concat([labels, validation_labels], ignore_index=True)
    labels_all.to_csv(OUTPUT / "adaptive_gamma_labels.csv", index=False)
    models = _fit_models(labels)
    summaries = []
    for model_name, model in models.items():
        _, summary = _run_predictor(model_name, model, validation_names, validation_pairs, validation_labels)
        summaries.append(summary.iloc[0].to_dict())

    fixed_name = "fixed_gamma_0_3"
    fixed_details = save_model_outputs(fixed_name, validation_names, validation_pairs, lambda image: apply_gamma_float(image, 0.3), "Fixed Gamma (0.3)")
    save_distributions(fixed_name, fixed_details)
    save_pixel_histogram(fixed_name, validation_pairs, fixed_details)
    save_error_analysis(fixed_name, fixed_details, validation_pairs)
    summaries.append({"model": "Fixed Gamma (0.3)", "mean_psnr": fixed_details.psnr.mean(), "mean_ssim": fixed_details.ssim.mean(), "mean_ciede2000": fixed_details.ciede2000.mean(), "mean_processing_time_ms": fixed_details.processing_time_ms.mean()})
    summary = pd.DataFrame(summaries)
    summary.to_csv(OUTPUT / "adaptive_gamma_comparison.csv", index=False)
    return summary


if __name__ == "__main__":
    run()
