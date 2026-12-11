"""Histogram Equalization (HE) experiment on the fixed Gamma validation split.

HE is applied only to the L channel in LAB colour space. Existing EDA and
Gamma Correction outputs are read but never overwritten.
"""

from __future__ import annotations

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
GAMMA_ROOT = ROOT / "results" / "classical" / "gamma"
GAMMA_METRICS = GAMMA_ROOT / "metrics"
HE_ROOT = ROOT / "results" / "classical" / "he"
ORIGINAL = HE_ROOT / "original"
GROUND_TRUTH = HE_ROOT / "ground_truth"
ENHANCED = HE_ROOT / "enhanced"
COMPARISONS = HE_ROOT / "comparisons"
PLOTS = HE_ROOT / "plots"
METRICS = HE_ROOT / "metrics"
ERROR_ANALYSIS = HE_ROOT / "error_analysis"
ERROR_PLOTS = ERROR_ANALYSIS / "plots"
ERROR_EXAMPLES = ERROR_ANALYSIS / "examples"
DPI = 300


def prepare_directories() -> None:
    for directory in (ORIGINAL, GROUND_TRUTH, ENHANCED, COMPARISONS, PLOTS, METRICS, ERROR_ANALYSIS, ERROR_PLOTS):
        directory.mkdir(parents=True, exist_ok=True)
    for rank in ("he_best_5", "he_worst_5", "gamma_best_5", "gamma_worst_5"):
        for kind in ("original", "enhanced", "gamma_enhanced", "ground_truth", "comparisons"):
            (ERROR_EXAMPLES / rank / kind).mkdir(parents=True, exist_ok=True)


def read_image(name: str, folder: str) -> np.ndarray:
    image = cv2.imread(str(DATASET / folder / name), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(f"Could not read {folder}/{name}")
    return image


def he_transform(image: np.ndarray) -> tuple[np.ndarray, float]:
    """Equalize only LAB-L; returned time excludes I/O and metric calculation."""
    start = time.perf_counter()
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    lab[:, :, 0] = cv2.equalizeHist(lab[:, :, 0])
    enhanced = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
    elapsed_ms = (time.perf_counter() - start) * 1000.0
    return enhanced, elapsed_ms


def load_fixed_reference_metrics(validation_names: list[str]) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    baseline = pd.read_csv(GAMMA_ROOT / "error_analysis" / "metrics" / "baseline_and_optimal_metrics.csv")
    baseline = baseline[baseline["image"].isin(validation_names)][["image", "baseline_psnr", "baseline_ssim", "input_brightness"]]
    gamma_per_image = pd.read_csv(GAMMA_METRICS / "per_image_metrics_gamma_0.3.csv")
    gamma_per_image = gamma_per_image[gamma_per_image["image"].isin(validation_names)].rename(
        columns={"psnr": "gamma_psnr", "ssim": "gamma_ssim", "processing_time_seconds": "gamma_processing_time_seconds"}
    )
    gamma_summary = pd.read_csv(GAMMA_METRICS / "gamma_results.csv")
    return baseline, gamma_per_image, gamma_summary


def run_experiment(names: list[str]) -> tuple[pd.DataFrame, dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]]]:
    records: list[dict[str, float | str]] = []
    images: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    for name in names:
        low = read_image(name, "low")
        high = read_image(name, "high")
        enhanced, elapsed_ms = he_transform(low)
        images[name] = (low, enhanced, high)
        enhanced_gray = cv2.cvtColor(enhanced, cv2.COLOR_BGR2GRAY)
        records.append(
            {
                "image": name,
                "psnr": float(peak_signal_noise_ratio(high, enhanced, data_range=255)),
                "ssim": float(structural_similarity(high, enhanced, channel_axis=2, data_range=255)),
                "processing_time_ms": elapsed_ms,
                "mean_brightness": float(enhanced_gray.mean()),
                "global_contrast": float(enhanced_gray.std()),
            }
        )
    return pd.DataFrame(records), images


def save_individual_outputs(images: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]], he_metrics: pd.DataFrame) -> None:
    metric_rows = he_metrics.set_index("image")
    for name, (low, enhanced, high) in images.items():
        cv2.imwrite(str(ORIGINAL / name), low)
        cv2.imwrite(str(ENHANCED / name), enhanced)
        cv2.imwrite(str(GROUND_TRUTH / name), high)
        row = metric_rows.loc[name]
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        for axis, image, title in zip(
            axes,
            (low, enhanced, high),
            ("Original Low-Light", "HE Enhanced", "Ground Truth"),
        ):
            axis.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
            axis.set_title(title)
            axis.axis("off")
        fig.suptitle(f"{name} | PSNR={row['psnr']:.2f} dB | SSIM={row['ssim']:.3f}")
        fig.tight_layout()
        fig.savefig(COMPARISONS / name, dpi=DPI, bbox_inches="tight")
        plt.close(fig)


def save_summary(he_metrics: pd.DataFrame, baseline: pd.DataFrame, gamma: pd.DataFrame, gamma_summary: pd.DataFrame) -> pd.DataFrame:
    rows = [
        {
            "method": "Baseline",
            "mean_psnr": baseline["baseline_psnr"].mean(),
            "mean_ssim": baseline["baseline_ssim"].mean(),
            "mean_processing_time_ms": np.nan,
            "mean_brightness": np.nan,
            "mean_global_contrast": np.nan,
        },
        {
            "method": "Gamma 0.3",
            "mean_psnr": gamma["gamma_psnr"].mean(),
            "mean_ssim": gamma["gamma_ssim"].mean(),
            "mean_processing_time_ms": gamma["gamma_processing_time_seconds"].mean() * 1000.0,
            "mean_brightness": np.nan,
            "mean_global_contrast": np.nan,
        },
        {
            "method": "Histogram Equalization",
            "mean_psnr": he_metrics["psnr"].mean(),
            "mean_ssim": he_metrics["ssim"].mean(),
            "mean_processing_time_ms": he_metrics["processing_time_ms"].mean(),
            "mean_brightness": he_metrics["mean_brightness"].mean(),
            "mean_global_contrast": he_metrics["global_contrast"].mean(),
        },
    ]
    summary = pd.DataFrame(rows)
    summary.to_csv(METRICS / "he_summary.csv", index=False)
    return summary


def save_histogram_plot(images: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]]) -> None:
    originals = []
    enhanced = []
    ground_truth = []
    for low, he_image, high in images.values():
        originals.append(cv2.cvtColor(low, cv2.COLOR_BGR2GRAY).ravel())
        enhanced.append(cv2.cvtColor(he_image, cv2.COLOR_BGR2GRAY).ravel())
        ground_truth.append(cv2.cvtColor(high, cv2.COLOR_BGR2GRAY).ravel())
    fig, ax = plt.subplots(figsize=(10, 6))
    bins = np.arange(257) - 0.5
    for values, label in (
        (np.concatenate(originals), "Original Low-Light"),
        (np.concatenate(enhanced), "HE Enhanced"),
        (np.concatenate(ground_truth), "Ground Truth"),
    ):
        ax.hist(values, bins=bins, density=True, histtype="step", linewidth=1.4, label=label)
    ax.set_title("Pixel Intensity Histograms Before and After HE")
    ax.set_xlabel("Pixel Intensity")
    ax.set_ylabel("Density")
    ax.legend()
    fig.tight_layout()
    fig.savefig(PLOTS / "pixel_intensity_histograms_before_after_he.png", dpi=DPI)
    plt.close(fig)


def save_plots(he_metrics: pd.DataFrame, baseline: pd.DataFrame, gamma: pd.DataFrame, summary: pd.DataFrame) -> None:
    original_brightness = baseline["input_brightness"]
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.hist(original_brightness, bins=30, alpha=0.7, label="Original Low-Light")
    ax.hist(he_metrics["mean_brightness"], bins=30, alpha=0.7, label="HE Enhanced")
    ax.set_title("Original vs. Enhanced Brightness Distribution")
    ax.set_xlabel("Mean Pixel Intensity")
    ax.set_ylabel("Number of Images")
    ax.legend()
    fig.tight_layout()
    fig.savefig(PLOTS / "brightness_distribution_original_vs_he.png", dpi=DPI)
    plt.close(fig)

    original_contrast = []
    for name in baseline["image"]:
        original_contrast.append(float(cv2.cvtColor(read_image(name, "low"), cv2.COLOR_BGR2GRAY).std()))
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.hist(original_contrast, bins=30, alpha=0.7, label="Original Low-Light")
    ax.hist(he_metrics["global_contrast"], bins=30, alpha=0.7, label="HE Enhanced")
    ax.set_title("Original vs. Enhanced Contrast Distribution")
    ax.set_xlabel("Global Contrast (Pixel Intensity Standard Deviation)")
    ax.set_ylabel("Number of Images")
    ax.legend()
    fig.tight_layout()
    fig.savefig(PLOTS / "contrast_distribution_original_vs_he.png", dpi=DPI)
    plt.close(fig)

    for metric, title, ylabel, filename in (
        ("mean_psnr", "PSNR Comparison: Baseline vs. Gamma vs. HE", "Mean PSNR (dB)", "psnr_comparison_baseline_gamma_he.png"),
        ("mean_ssim", "SSIM Comparison: Baseline vs. Gamma vs. HE", "Mean SSIM", "ssim_comparison_baseline_gamma_he.png"),
    ):
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.bar(summary["method"], summary[metric])
        ax.set_title(title)
        ax.set_ylabel(ylabel)
        ax.tick_params(axis="x", rotation=20)
        fig.tight_layout()
        fig.savefig(PLOTS / filename, dpi=DPI)
        plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 6))
    timing = summary[summary["method"].isin(["Gamma 0.3", "Histogram Equalization"])]
    ax.bar(timing["method"], timing["mean_processing_time_ms"])
    ax.set_title("Processing Time Comparison: Gamma vs. HE")
    ax.set_ylabel("Mean Processing Time per Image (ms)")
    fig.tight_layout()
    fig.savefig(PLOTS / "processing_time_comparison_gamma_he.png", dpi=DPI)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.scatter(baseline["input_brightness"], he_metrics["psnr"], alpha=0.75)
    ax.set_title("Input Brightness vs. HE PSNR")
    ax.set_xlabel("Original Mean Pixel Intensity")
    ax.set_ylabel("HE PSNR (dB)")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(PLOTS / "input_brightness_vs_he_psnr.png", dpi=DPI)
    plt.close(fig)


def error_measurements(images: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]], he_metrics: pd.DataFrame, baseline: pd.DataFrame, gamma: pd.DataFrame) -> pd.DataFrame:
    records: list[dict[str, float | str]] = []
    for name, (low, enhanced, high) in images.items():
        low_gray = cv2.cvtColor(low, cv2.COLOR_BGR2GRAY)
        he_gray = cv2.cvtColor(enhanced, cv2.COLOR_BGR2GRAY)
        high_gray = cv2.cvtColor(high, cv2.COLOR_BGR2GRAY)
        low_hsv = cv2.cvtColor(low, cv2.COLOR_BGR2HSV)
        he_hsv = cv2.cvtColor(enhanced, cv2.COLOR_BGR2HSV)
        high_hsv = cv2.cvtColor(high, cv2.COLOR_BGR2HSV)
        low_f = low.astype(np.float32) / 255.0
        he_f = enhanced.astype(np.float32) / 255.0
        high_f = high.astype(np.float32) / 255.0
        low_chroma = low_f / (low_f.sum(axis=2, keepdims=True) + 1e-6)
        he_chroma = he_f / (he_f.sum(axis=2, keepdims=True) + 1e-6)
        high_chroma = high_f / (high_f.sum(axis=2, keepdims=True) + 1e-6)
        lap_low = cv2.Laplacian(low_gray, cv2.CV_64F).var()
        lap_he = cv2.Laplacian(he_gray, cv2.CV_64F).var()
        records.append(
            {
                "image": name,
                "baseline_psnr": baseline.set_index("image").loc[name, "baseline_psnr"],
                "gamma_psnr": gamma.set_index("image").loc[name, "gamma_psnr"],
                "he_psnr": he_metrics.set_index("image").loc[name, "psnr"],
                "baseline_ssim": baseline.set_index("image").loc[name, "baseline_ssim"],
                "gamma_ssim": gamma.set_index("image").loc[name, "gamma_ssim"],
                "he_ssim": he_metrics.set_index("image").loc[name, "ssim"],
                "original_dark_pixel_fraction": float((low_gray < 16).mean()),
                "he_dark_pixel_fraction": float((he_gray < 16).mean()),
                "ground_truth_dark_pixel_fraction": float((high_gray < 16).mean()),
                "original_clipped_high_fraction": float((low_gray >= 250).mean()),
                "he_clipped_high_fraction": float((he_gray >= 250).mean()),
                "ground_truth_clipped_high_fraction": float((high_gray >= 250).mean()),
                "laplacian_variance_original": float(lap_low),
                "laplacian_variance_he": float(lap_he),
                "high_frequency_energy_ratio_he_original": float(lap_he / (lap_low + 1e-8)),
                "contrast_original": float(low_gray.std()),
                "contrast_he": float(he_gray.std()),
                "contrast_ground_truth": float(high_gray.std()),
                "contrast_ratio_he_original": float(he_gray.std() / (low_gray.std() + 1e-8)),
                "chroma_mae_original_to_he": float(np.abs(low_chroma - he_chroma).mean()),
                "chroma_mae_he_to_ground_truth": float(np.abs(he_chroma - high_chroma).mean()),
                "saturation_mae_he_to_ground_truth": float(np.abs(he_hsv[:, :, 1].astype(np.float32) - high_hsv[:, :, 1]).mean() / 255.0),
            }
        )
    return pd.DataFrame(records)


def save_error_examples(names: list[str], images: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]], he_metrics: pd.DataFrame, rank: str, include_gamma_reference: bool = False) -> None:
    rows = he_metrics.set_index("image")
    for name in names:
        low, he_image, high = images[name]
        base = ERROR_EXAMPLES / rank
        cv2.imwrite(str(base / "original" / name), low)
        cv2.imwrite(str(base / "enhanced" / name), he_image)
        cv2.imwrite(str(base / "ground_truth" / name), high)
        panels = [low, he_image, high]
        titles = ["Original Low-Light", "HE Enhanced", "Ground Truth"]
        if include_gamma_reference:
            gamma_image = cv2.imread(str(GAMMA_ROOT / "enhanced" / name), cv2.IMREAD_COLOR)
            if gamma_image is not None:
                cv2.imwrite(str(base / "gamma_enhanced" / name), gamma_image)
                panels = [low, gamma_image, he_image, high]
                titles = ["Original Low-Light", "Gamma Enhanced", "HE Enhanced", "Ground Truth"]
        row = rows.loc[name]
        fig, axes = plt.subplots(1, len(panels), figsize=(5 * len(panels), 5))
        axes = np.atleast_1d(axes)
        for axis, panel, title in zip(axes, panels, titles):
            axis.imshow(cv2.cvtColor(panel, cv2.COLOR_BGR2RGB))
            axis.set_title(title)
            axis.axis("off")
        fig.suptitle(f"{name} | HE PSNR={row['psnr']:.2f} dB | HE SSIM={row['ssim']:.3f}")
        fig.tight_layout()
        fig.savefig(base / "comparisons" / name, dpi=DPI, bbox_inches="tight")
        plt.close(fig)


def write_report(summary: pd.DataFrame, error: pd.DataFrame, he_metrics: pd.DataFrame, baseline: pd.DataFrame, gamma: pd.DataFrame, he_best: list[str], he_worst: list[str], gamma_best: list[str], gamma_worst: list[str]) -> None:
    row = summary.set_index("method")
    corr = baseline["input_brightness"].corr(he_metrics["psnr"])
    high_frequency = (error["high_frequency_energy_ratio_he_original"] > 1).mean() * 100
    contrast_ratio = error["contrast_ratio_he_original"].mean()
    he_clip = error["he_clipped_high_fraction"].mean()
    low_clip = error["original_clipped_high_fraction"].mean()
    he_dark = error["he_dark_pixel_fraction"].mean()
    low_dark = error["original_dark_pixel_fraction"].mean()
    chroma = error["chroma_mae_original_to_he"].mean()
    report = f"""# Histogram Equalization (HE) Report

## Method and scope

Histogram Equalization was applied with OpenCV after converting each BGR image to LAB. Only the L (Lightness) channel was equalized with `cv2.equalizeHist`; the a/b colour channels were not independently equalized. The result was converted back to BGR.

The fixed Gamma validation split was reused: **97 images from `our485`**, with no new split and no `eval15`. Existing EDA and Gamma outputs were read only.

## Mean validation results

| Method | PSNR (dB) | SSIM | Processing time (ms/image) |
|---|---:|---:|---:|
| Baseline | {row.loc['Baseline', 'mean_psnr']:.4f} | {row.loc['Baseline', 'mean_ssim']:.4f} | N/A |
| Gamma 0.3 | {row.loc['Gamma 0.3', 'mean_psnr']:.4f} | {row.loc['Gamma 0.3', 'mean_ssim']:.4f} | {row.loc['Gamma 0.3', 'mean_processing_time_ms']:.5f} |
| Histogram Equalization | {row.loc['Histogram Equalization', 'mean_psnr']:.4f} | {row.loc['Histogram Equalization', 'mean_ssim']:.4f} | {row.loc['Histogram Equalization', 'mean_processing_time_ms']:.5f} |

HE changes relative to baseline: **{row.loc['Histogram Equalization', 'mean_psnr'] - row.loc['Baseline', 'mean_psnr']:.4f} dB PSNR** and **{row.loc['Histogram Equalization', 'mean_ssim'] - row.loc['Baseline', 'mean_ssim']:.4f} SSIM**. Relative to Gamma 0.3, HE changes PSNR by **{row.loc['Histogram Equalization', 'mean_psnr'] - row.loc['Gamma 0.3', 'mean_psnr']:.4f} dB** and SSIM by **{row.loc['Histogram Equalization', 'mean_ssim'] - row.loc['Gamma 0.3', 'mean_ssim']:.4f}**.

## Error analysis

- HE's five highest-PSNR images: {', '.join(he_best)}.
- HE's five lowest-PSNR images: {', '.join(he_worst)}.
- Gamma's previously selected best images were also evaluated with HE: {', '.join(gamma_best)}.
- Gamma's previously selected worst images were also evaluated with HE: {', '.join(gamma_worst)}.
- Input brightness vs. HE PSNR Pearson correlation: **{corr:.4f}**.
- High-frequency energy increased for **{high_frequency:.1f}%** of images (`Laplacian variance HE / original > 1`). This is a noise/detail proxy and does not prove noise amplification.
- Mean global contrast ratio (HE/original): **{contrast_ratio:.4f}**. This supports a contrast-change observation, but not necessarily excessive contrast.
- Mean high-intensity clipping fraction changed from **{low_clip:.4f}** to **{he_clip:.4f}**; mean dark-pixel fraction changed from **{low_dark:.4f}** to **{he_dark:.4f}**. These are exposure proxies, not definitive perceptual overexposure/underexposure labels.
- Mean chromaticity shift (original to HE): **{chroma:.6f}**. This quantifies colour change; it does not alone establish visible colour distortion.

Detail-loss and noise conclusions remain limited because no independent noise-free or detail mask is available. All unsupported possibilities are therefore reported as proxies rather than definitive findings.

## Advantages and limitations

HE is simple, fast, and can increase global contrast without independently equalizing RGB channels. Applying it only to LAB-L helps preserve chromatic relationships better than per-channel RGB equalization. However, global HE is not illumination-aware: it can over-amplify local noise, produce unnatural contrast, alter colour indirectly through luminance/chroma interactions, and does not adapt to spatially varying lighting. The reported values are validation-set results only.
"""
    (HE_ROOT / "HE_REPORT.md").write_text(report, encoding="utf-8")


def main() -> None:
    prepare_directories()
    split = pd.read_csv(GAMMA_METRICS / "validation_split.csv")
    validation_names = split.loc[split["split"] == "validation", "image"].tolist()
    if len(validation_names) != 97:
        raise ValueError(f"Expected 97 validation images, found {len(validation_names)}")

    baseline, gamma, gamma_summary = load_fixed_reference_metrics(validation_names)
    he_metrics, images = run_experiment(validation_names)
    he_metrics.to_csv(METRICS / "he_per_image_metrics.csv", index=False)
    summary = save_summary(he_metrics, baseline, gamma, gamma_summary)
    save_individual_outputs(images, he_metrics)
    save_histogram_plot(images)
    save_plots(he_metrics, baseline, gamma, summary)

    error = error_measurements(images, he_metrics, baseline, gamma)
    error.to_csv(METRICS / "he_error_analysis.csv", index=False)
    he_best = he_metrics.nlargest(5, "psnr")["image"].tolist()
    he_worst = he_metrics.nsmallest(5, "psnr")["image"].tolist()
    gamma_best = pd.read_csv(GAMMA_ROOT / "error_analysis" / "metrics" / "fixed_gamma_best_5.csv")["image"].tolist()
    gamma_worst = pd.read_csv(GAMMA_ROOT / "error_analysis" / "metrics" / "fixed_gamma_worst_5.csv")["image"].tolist()
    save_error_examples(he_best, images, he_metrics, "he_best_5")
    save_error_examples(he_worst, images, he_metrics, "he_worst_5")
    save_error_examples(gamma_best, images, he_metrics, "gamma_best_5", include_gamma_reference=True)
    save_error_examples(gamma_worst, images, he_metrics, "gamma_worst_5", include_gamma_reference=True)
    write_report(summary, error, he_metrics, baseline, gamma, he_best, he_worst, gamma_best, gamma_worst)

    print(f"Validation images: {len(validation_names)}")
    print(summary.to_string(index=False))
    print("HE best five:", ", ".join(he_best))
    print("HE worst five:", ", ".join(he_worst))
    print("Outputs saved to:", HE_ROOT)


if __name__ == "__main__":
    main()
