"""Gamma Correction evaluation on a fixed our485 validation split.

The script reads the existing dataset, creates a deterministic validation split,
evaluates only Gamma Correction, and writes results below results/classical/gamma.
It does not modify the dataset or the existing EDA outputs.
"""

from __future__ import annotations

import random
import time
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from skimage.metrics import peak_signal_noise_ratio, structural_similarity


ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "LOLdataset" / "our485"
OUTPUT = ROOT / "results" / "classical" / "gamma"
ORIGINAL = OUTPUT / "original"
GROUND_TRUTH = OUTPUT / "ground_truth"
ENHANCED = OUTPUT / "enhanced"
COMPARISONS = OUTPUT / "comparisons"
PLOTS = OUTPUT / "plots"
METRICS = OUTPUT / "metrics"

GAMMAS = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)
SEED = 42
VALIDATION_FRACTION = 0.20
DPI = 300


def output_directories() -> None:
    for directory in (ORIGINAL, GROUND_TRUTH, ENHANCED, COMPARISONS, PLOTS, METRICS):
        directory.mkdir(parents=True, exist_ok=True)


def create_validation_split() -> pd.DataFrame:
    """Create and persist the fixed 20% validation split used by this method."""
    low_names = {path.name for path in (DATASET / "low").glob("*.png")}
    high_names = {path.name for path in (DATASET / "high").glob("*.png")}
    names = sorted(low_names & high_names)
    if not names:
        raise RuntimeError("No matched our485 low/high image pairs were found.")

    rng = random.Random(SEED)
    validation_count = int(len(names) * VALIDATION_FRACTION)
    validation_names = set(rng.sample(names, validation_count))
    records = [
        {"image": name, "split": "validation" if name in validation_names else "train"}
        for name in names
    ]
    split = pd.DataFrame(records).sort_values("image").reset_index(drop=True)
    split.to_csv(METRICS / "validation_split.csv", index=False)
    split.loc[split["split"] == "validation", ["image"]].to_csv(
        METRICS / "validation_files.txt", index=False, header=False
    )
    split.loc[split["split"] == "train", ["image"]].to_csv(
        METRICS / "train_files.txt", index=False, header=False
    )
    return split


def read_validation_pairs(names: list[str]) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Read validation pairs once; this I/O is intentionally outside timing."""
    pairs: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for name in names:
        low = cv2.imread(str(DATASET / "low" / name), cv2.IMREAD_COLOR)
        high = cv2.imread(str(DATASET / "high" / name), cv2.IMREAD_COLOR)
        if low is None or high is None:
            raise RuntimeError(f"Could not read image pair: {name}")
        if low.shape != high.shape:
            raise ValueError(f"Shape mismatch in image pair: {name}")
        pairs[name] = (low, high)
    return pairs


def gamma_correct(image: np.ndarray, gamma: float) -> np.ndarray:
    """Apply I_out = I_in ** gamma on normalized pixel values."""
    normalized = image.astype(np.float32) / 255.0
    corrected = np.power(normalized, gamma)
    return np.clip(corrected * 255.0, 0, 255).round().astype(np.uint8)


def evaluate_gamma(
    gamma: float, pairs: dict[str, tuple[np.ndarray, np.ndarray]]
) -> tuple[dict[str, float], pd.DataFrame]:
    """Evaluate one gamma; processing time excludes I/O and metric calculation."""
    per_image: list[dict[str, float | str]] = []
    for name, (low, high) in pairs.items():
        start = time.perf_counter()
        enhanced = gamma_correct(low, gamma)
        processing_seconds = time.perf_counter() - start

        psnr = peak_signal_noise_ratio(high, enhanced, data_range=255)
        ssim = structural_similarity(high, enhanced, channel_axis=2, data_range=255)
        per_image.append(
            {
                "image": name,
                "gamma": gamma,
                "psnr": float(psnr),
                "ssim": float(ssim),
                "processing_time_seconds": processing_seconds,
            }
        )

    details = pd.DataFrame(per_image)
    summary = {
        "gamma": gamma,
        "mean_psnr": float(details["psnr"].mean()),
        "mean_ssim": float(details["ssim"].mean()),
        "mean_processing_time_seconds": float(details["processing_time_seconds"].mean()),
    }
    return summary, details


def save_metric_plots(results: pd.DataFrame, original_brightness: list[float], enhanced_brightness: list[float]) -> None:
    """Save all requested English-labelled plots at 300 DPI."""
    plot_specs = [
        ("mean_psnr", "Gamma vs. PSNR", "Gamma", "Mean PSNR (dB)", "gamma_vs_psnr.png"),
        ("mean_ssim", "Gamma vs. SSIM", "Gamma", "Mean SSIM", "gamma_vs_ssim.png"),
        (
            "mean_processing_time_seconds",
            "Gamma vs. Processing Time",
            "Gamma",
            "Mean Processing Time per Image (seconds)",
            "gamma_vs_processing_time.png",
        ),
    ]
    for column, title, xlabel, ylabel, filename in plot_specs:
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.plot(results["gamma"], results[column], marker="o")
        ax.set_title(title)
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        ax.grid(alpha=0.25)
        fig.tight_layout()
        fig.savefig(PLOTS / filename, dpi=DPI)
        plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.hist(original_brightness, bins=30, alpha=0.7, label="Original Low-Light")
    ax.hist(enhanced_brightness, bins=30, alpha=0.7, label="Gamma Enhanced")
    ax.set_title("Original and Enhanced Brightness Distribution")
    ax.set_xlabel("Mean Pixel Intensity")
    ax.set_ylabel("Number of Images")
    ax.legend()
    fig.tight_layout()
    fig.savefig(PLOTS / "original_enhanced_brightness_distribution.png", dpi=DPI)
    plt.close(fig)


def save_best_outputs(
    best_gamma: float,
    pairs: dict[str, tuple[np.ndarray, np.ndarray]],
    best_details: pd.DataFrame,
) -> tuple[list[float], list[float]]:
    """Save clean individual images and annotated three-way comparisons."""
    original_brightness: list[float] = []
    enhanced_brightness: list[float] = []
    detail_by_name = best_details.set_index("image")

    for name, (low, high) in pairs.items():
        enhanced = gamma_correct(low, best_gamma)
        cv2.imwrite(str(ORIGINAL / name), low)
        cv2.imwrite(str(GROUND_TRUTH / name), high)
        cv2.imwrite(str(ENHANCED / name), enhanced)

        original_brightness.append(float(cv2.cvtColor(low, cv2.COLOR_BGR2GRAY).mean()))
        enhanced_brightness.append(float(cv2.cvtColor(enhanced, cv2.COLOR_BGR2GRAY).mean()))

        metrics = detail_by_name.loc[name]
        low_rgb = cv2.cvtColor(low, cv2.COLOR_BGR2RGB)
        enhanced_rgb = cv2.cvtColor(enhanced, cv2.COLOR_BGR2RGB)
        high_rgb = cv2.cvtColor(high, cv2.COLOR_BGR2RGB)
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        for axis, image, title in zip(
            axes,
            (low_rgb, enhanced_rgb, high_rgb),
            ("Original Low-Light", "Gamma Enhanced", "Ground Truth"),
        ):
            axis.imshow(image)
            axis.set_title(title)
            axis.axis("off")
        fig.suptitle(
            f"{name} | Gamma={best_gamma:.1f} | PSNR={metrics['psnr']:.2f} dB | SSIM={metrics['ssim']:.3f}"
        )
        fig.tight_layout()
        fig.savefig(COMPARISONS / name, dpi=DPI, bbox_inches="tight")
        plt.close(fig)

    return original_brightness, enhanced_brightness


def write_report(results: pd.DataFrame, best_gamma: float, validation_count: int) -> None:
    best = results.loc[results["gamma"] == best_gamma].iloc[0]
    report = f"""# Gamma Correction Report

## Evaluation scope

- Dataset: `LOLdataset/our485`
- Validation split: {validation_count} of {validation_count / VALIDATION_FRACTION:.0f} matched pairs (20%), `random seed = {SEED}`.
- The split is persisted in `metrics/validation_split.csv` for reuse by later methods.
- `eval15` was not used.
- Processing time includes only normalized gamma transformation and excludes image I/O and PSNR/SSIM calculation.

## Algorithm

For every pixel, the normalized value was transformed with:

`I_out = I_in ** gamma`

and converted back to an 8-bit image. No HE, CLAHE, or machine-learning method was applied.

## Selection

The selected parameter is **gamma = {best_gamma:.1f}**, because it produced the highest validation mean PSNR: **{best['mean_psnr']:.4f} dB**. Its mean SSIM was **{best['mean_ssim']:.4f}** and mean processing time was **{best['mean_processing_time_seconds']:.8f} seconds/image**.

## Outputs

Per-gamma results are in `metrics/gamma_results.csv`; per-image metrics are in `metrics/per_image_metrics_gamma_*.csv`. Clean original, ground-truth, and enhanced images are stored separately, while comparisons contain only annotated visualizations.
"""
    (METRICS / "GAMMA_REPORT.md").write_text(report, encoding="utf-8")


def main() -> None:
    output_directories()
    split = create_validation_split()
    validation_names = split.loc[split["split"] == "validation", "image"].tolist()
    pairs = read_validation_pairs(validation_names)

    summaries: list[dict[str, float]] = []
    detail_tables: list[pd.DataFrame] = []
    for gamma in GAMMAS:
        summary, details = evaluate_gamma(gamma, pairs)
        summaries.append(summary)
        detail_tables.append(details)
        details.to_csv(METRICS / f"per_image_metrics_gamma_{gamma:.1f}.csv", index=False)

    results = pd.DataFrame(summaries)
    results.to_csv(METRICS / "gamma_results.csv", index=False)
    best_gamma = float(results.loc[results["mean_psnr"].idxmax(), "gamma"])
    best_details = detail_tables[GAMMAS.index(best_gamma)]
    original_brightness, enhanced_brightness = save_best_outputs(best_gamma, pairs, best_details)
    save_metric_plots(results, original_brightness, enhanced_brightness)
    write_report(results, best_gamma, len(validation_names))

    print(f"Validation pairs: {len(validation_names)}")
    print(results.to_string(index=False))
    print(f"Best gamma by mean PSNR: {best_gamma:.1f}")
    print(f"Outputs saved to: {OUTPUT}")


if __name__ == "__main__":
    main()
