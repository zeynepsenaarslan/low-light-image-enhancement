"""Shared data, features, metrics, and output helpers for traditional ML runs."""

from __future__ import annotations

import pickle
import inspect
import time
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from metrics import calculate_ciede2000, calculate_psnr, calculate_ssim
from classical_methods.gamma_preprocessing import gamma_correction


ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "LOLdataset"
SPLIT_CSV = ROOT / "traditional_ml" / "data" / "ml_validation_split.csv"
OUTPUT = ROOT / "results" / "traditional_ml"
DPI = 300
SEED = 42
FEATURE_NAMES = ["red", "green", "blue", "local_brightness"]
GAMMA_FEATURE_NAMES = [
    "mean_brightness", "std_brightness", "entropy", "dark_pixel_ratio", "median_intensity", "p01_intensity"
]


def make_dirs(path: Path) -> dict[str, Path]:
    dirs = {
        "root": path,
        "original": path / "original",
        "ground_truth": path / "ground_truth",
        "enhanced": path / "enhanced",
        "comparisons": path / "comparisons",
        "plots": path / "plots",
        "metrics": path / "metrics",
        "error_analysis": path / "error_analysis",
        "models": path / "models",
    }
    for directory in dirs.values():
        directory.mkdir(parents=True, exist_ok=True)
    return dirs


def load_split() -> tuple[list[str], list[str]]:
    split = pd.read_csv(SPLIT_CSV)
    if set(split.columns) != {"image", "split"}:
        raise ValueError(f"Unexpected split columns: {split.columns.tolist()}")
    if split["image"].duplicated().any():
        raise ValueError("Split contains duplicate image names")
    train = split.loc[split["split"].eq("train"), "image"].astype(str).tolist()
    validation = split.loc[split["split"].eq("validation"), "image"].astype(str).tolist()
    if len(train) != 450 or len(validation) != 35 or set(train) & set(validation):
        raise ValueError(f"Expected 450/35 disjoint split, found {len(train)}/{len(validation)}")
    return train, validation


def read_pair(name: str) -> tuple[np.ndarray, np.ndarray]:
    low = cv2.imread(str(DATASET / "our485" / "low" / name), cv2.IMREAD_COLOR)
    high = cv2.imread(str(DATASET / "our485" / "high" / name), cv2.IMREAD_COLOR)
    if low is None or high is None:
        raise FileNotFoundError(name)
    if low.shape != high.shape or low.shape != (400, 600, 3):
        raise ValueError(f"Unexpected shape for {name}: {low.shape}, {high.shape}")
    return low, high


def load_pairs(names: list[str]) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    return {name: read_pair(name) for name in names}


def image_features(image_bgr: np.ndarray) -> np.ndarray:
    """Return per-pixel normalized BGR-as-RGB features plus local brightness."""
    rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
    local = cv2.GaussianBlur(gray, (5, 5), 0)
    return np.column_stack((rgb.reshape(-1, 3), local.reshape(-1)))


def image_targets(image_bgr: np.ndarray) -> np.ndarray:
    rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    return rgb.reshape(-1, 3)


def sample_training_pixels(
    pairs: dict[str, tuple[np.ndarray, np.ndarray]], max_pixels: int = 100_000, seed: int = SEED
) -> tuple[np.ndarray, np.ndarray]:
    """Sample pixels per image without loading all 450-image pixels at once."""
    rng = np.random.default_rng(seed)
    names = list(pairs)
    per_image = max(1, max_pixels // len(names))
    feature_parts, target_parts = [], []
    for name in names:
        low, high = pairs[name]
        features, targets = image_features(low), image_targets(high)
        count = min(per_image, len(features))
        indices = rng.choice(len(features), size=count, replace=False)
        feature_parts.append(features[indices])
        target_parts.append(targets[indices])
    features = np.concatenate(feature_parts, axis=0)
    targets = np.concatenate(target_parts, axis=0)
    if len(features) > max_pixels:
        indices = rng.choice(len(features), size=max_pixels, replace=False)
        features, targets = features[indices], targets[indices]
    return features, targets


def gamma_features(image_bgr: np.ndarray) -> np.ndarray:
    rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
    flat = gray.reshape(-1)
    hist, _ = np.histogram(flat, bins=256, range=(0.0, 1.0))
    probabilities = hist[hist > 0] / flat.size
    entropy = float(-(probabilities * np.log2(probabilities)).sum())
    return np.array(
        [
            rgb.mean(), rgb.std(), entropy,
            np.mean(flat < 0.1), np.median(flat), np.percentile(flat, 1),
        ], dtype=np.float64
    )


def apply_gamma_float(image_bgr: np.ndarray, gamma: float) -> np.ndarray:
    return gamma_correction(image_bgr, float(gamma))


def apply_he(image_bgr: np.ndarray) -> np.ndarray:
    lab = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2LAB)
    lab[:, :, 0] = cv2.equalizeHist(lab[:, :, 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


def apply_clahe(image_bgr: np.ndarray, clip_limit: float = 30.0, tile_grid: tuple[int, int] = (2, 2)) -> np.ndarray:
    lab = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2LAB)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid)
    lab[:, :, 0] = clahe.apply(lab[:, :, 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


def regression_metrics(targets: np.ndarray, predictions: np.ndarray) -> dict[str, float]:
    y_true, y_pred = targets.reshape(-1), predictions.reshape(-1)
    mse = mean_squared_error(y_true, y_pred)
    return {
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "mse": float(mse),
        "rmse": float(np.sqrt(mse)),
        "r2": float(r2_score(y_true, y_pred)),
    }


def enhancement_metrics(reference_bgr: np.ndarray, enhanced_bgr: np.ndarray) -> dict[str, float]:
    return {
        "psnr": calculate_psnr(reference_bgr, enhanced_bgr),
        "ssim": calculate_ssim(reference_bgr, enhanced_bgr),
        "ciede2000": calculate_ciede2000(reference_bgr, enhanced_bgr),
    }


def save_pickle(obj: object, path: Path) -> None:
    with path.open("wb") as handle:
        pickle.dump(obj, handle, protocol=pickle.HIGHEST_PROTOCOL)


def save_images_and_comparison(
    dirs: dict[str, Path], name: str, low: np.ndarray, enhanced: np.ndarray, high: np.ndarray,
    metrics: dict[str, float], label: str, write_comparison: bool = True,
) -> None:
    cv2.imwrite(str(dirs["original"] / name), low)
    cv2.imwrite(str(dirs["enhanced"] / name), enhanced)
    cv2.imwrite(str(dirs["ground_truth"] / name), high)
    if not write_comparison:
        return
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    for axis, image, title in zip(
        axes, (low, enhanced, high), ("Original Low-Light", label, "Ground Truth")
    ):
        axis.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        axis.set_title(title)
        axis.axis("off")
    fig.suptitle(
        f"{name} | {label} | PSNR={metrics['psnr']:.2f} dB | SSIM={metrics['ssim']:.4f} | Delta E={metrics['ciede2000']:.2f}"
    )
    fig.tight_layout()
    fig.savefig(dirs["comparisons"] / name, dpi=150, bbox_inches="tight")
    plt.close(fig)


def save_model_outputs(
    model_name: str, names: list[str], pairs: dict[str, tuple[np.ndarray, np.ndarray]],
    predict_fn, label: str,
) -> pd.DataFrame:
    dirs = make_dirs(OUTPUT / model_name)
    rows = []
    enhanced_by_name: dict[str, np.ndarray] = {}
    accepts_name = len(inspect.signature(predict_fn).parameters) >= 2
    for name in names:
        low, high = pairs[name]
        start = time.perf_counter()
        enhanced = predict_fn(low, name) if accepts_name else predict_fn(low)
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        enhanced = np.clip(enhanced, 0, 255).astype(np.uint8)
        enhanced_by_name[name] = enhanced
        quality = enhancement_metrics(high, enhanced)
        quality.update({"image": name, "processing_time_ms": elapsed_ms})
        save_images_and_comparison(dirs, name, low, enhanced, high, quality, label, write_comparison=False)
        rows.append(quality)
    details = pd.DataFrame(rows)
    selected = set(details.nlargest(5, "psnr")["image"]) | set(details.nsmallest(5, "psnr")["image"])
    for name in selected:
        low, high = pairs[name]
        save_images_and_comparison(dirs, name, low, enhanced_by_name[name], high, details.loc[details["image"].eq(name)].iloc[0].to_dict(), label, write_comparison=True)
    details.to_csv(dirs["metrics"] / "per_image_metrics.csv", index=False)
    details.describe().T.to_csv(dirs["metrics"] / "descriptive_statistics.csv")
    return details


def save_regression_diagnostics(
    model_dir: Path, actual: np.ndarray, predicted: np.ndarray, feature_names: list[str], model=None,
) -> None:
    rng = np.random.default_rng(SEED)
    count = min(20_000, len(actual))
    indices = rng.choice(len(actual), size=count, replace=False)
    actual_sample, predicted_sample = actual[indices], predicted[indices]
    flat_actual, flat_pred = actual_sample.reshape(-1), predicted_sample.reshape(-1)
    residuals = flat_pred - flat_actual

    fig, ax = plt.subplots(figsize=(7, 7))
    ax.scatter(flat_actual[::3], flat_pred[::3], s=2, alpha=0.25)
    ax.plot([0, 1], [0, 1], "r--", label="Ideal")
    ax.set_title("Actual vs. Predicted Pixel Values")
    ax.set_xlabel("Actual normalized value")
    ax.set_ylabel("Predicted normalized value")
    ax.legend()
    fig.tight_layout()
    fig.savefig(model_dir / "plots" / "actual_vs_predicted.png", dpi=DPI)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    axes[0].hist(residuals, bins=60, color="#4472C4", alpha=0.85)
    axes[0].set_title("Residual Distribution")
    axes[0].set_xlabel("Predicted - actual")
    axes[1].scatter(flat_actual[::3], residuals[::3], s=2, alpha=0.25)
    axes[1].axhline(0, color="red", linestyle="--")
    axes[1].set_title("Residual Scatter Plot")
    axes[1].set_xlabel("Actual normalized value")
    axes[1].set_ylabel("Residual")
    fig.tight_layout()
    fig.savefig(model_dir / "plots" / "residual_analysis.png", dpi=DPI)
    plt.close(fig)

    if model is not None and hasattr(model, "feature_importances_"):
        importance = pd.Series(model.feature_importances_, index=feature_names).sort_values()
        fig, ax = plt.subplots(figsize=(8, 5))
        importance.plot.barh(ax=ax, color="#70AD47")
        ax.set_title("Random Forest Feature Importance")
        ax.set_xlabel("Importance")
        fig.tight_layout()
        fig.savefig(model_dir / "plots" / "feature_importance.png", dpi=DPI)
        plt.close(fig)
        importance.rename("importance").to_csv(model_dir / "metrics" / "feature_importance.csv")


def save_error_analysis(model_name: str, details: pd.DataFrame, pairs: dict[str, tuple[np.ndarray, np.ndarray]]) -> None:
    directory = OUTPUT / model_name / "error_analysis"
    directory.mkdir(parents=True, exist_ok=True)
    rows = []
    for name in details["image"]:
        low, _ = pairs[name]
        gray = cv2.cvtColor(low, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
        rows.append({"image": name, "input_brightness": gray.mean(), "input_contrast": gray.std(), "dark_pixel_ratio": np.mean(gray < 0.1)})
    analysis = details.merge(pd.DataFrame(rows), on="image")
    analysis["rank_psnr"] = analysis["psnr"].rank(method="min", ascending=False).astype(int)
    analysis["rank_ciede2000"] = analysis["ciede2000"].rank(method="min", ascending=True).astype(int)
    analysis.to_csv(directory / "per_image_error_analysis.csv", index=False)
    analysis.nlargest(5, "psnr").to_csv(directory / "best_5_by_psnr.csv", index=False)
    analysis.nsmallest(5, "psnr").to_csv(directory / "worst_5_by_psnr.csv", index=False)


def save_distributions(model_name: str, details: pd.DataFrame) -> None:
    dirs = make_dirs(OUTPUT / model_name)
    specs = [("psnr", "PSNR Distribution", "PSNR (dB)"), ("ssim", "SSIM Distribution", "SSIM"), ("ciede2000", "CIEDE2000 Distribution", "CIEDE2000")]
    for column, title, xlabel in specs:
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.hist(details[column], bins=15, color="#4472C4", alpha=0.85)
        ax.set_title(title)
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Number of validation images")
        fig.tight_layout()
        fig.savefig(dirs["plots"] / f"{column}_distribution.png", dpi=DPI)
        plt.close(fig)


def save_pixel_histogram(model_name: str, pairs: dict[str, tuple[np.ndarray, np.ndarray]], details: pd.DataFrame) -> None:
    dirs = make_dirs(OUTPUT / model_name)
    low_values, enhanced_values, high_values = [], [], []
    for name in details["image"]:
        low, high = pairs[name]
        enhanced = cv2.imread(str(dirs["enhanced"] / name), cv2.IMREAD_COLOR)
        for target, collection in ((low, low_values), (enhanced, enhanced_values), (high, high_values)):
            collection.append(cv2.cvtColor(target, cv2.COLOR_BGR2GRAY).ravel())
    fig, ax = plt.subplots(figsize=(9, 5))
    bins = np.arange(257) - 0.5
    for values, label in ((low_values, "Original Low-Light"), (enhanced_values, "Enhanced"), (high_values, "Ground Truth")):
        ax.hist(np.concatenate(values), bins=bins, density=True, histtype="step", linewidth=1.3, label=label)
    ax.set_title("Pixel Intensity Histograms")
    ax.set_xlabel("Pixel intensity")
    ax.set_ylabel("Density")
    ax.legend()
    fig.tight_layout()
    fig.savefig(dirs["plots"] / "pixel_intensity_histograms.png", dpi=DPI)
    plt.close(fig)
