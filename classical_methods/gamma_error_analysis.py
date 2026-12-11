"""Post-hoc analysis for the existing Gamma Correction validation experiment.

This script reuses the nine per-gamma CSV files and gamma=0.3 outputs. It does
not rerun Gamma Correction and does not modify the dataset or existing results.
"""

from __future__ import annotations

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
OUTPUT = GAMMA_ROOT / "error_analysis"
METRICS = OUTPUT / "metrics"
FIXED_ENHANCED = GAMMA_ROOT / "enhanced"
PLOTS = OUTPUT / "plots"
EXAMPLES = OUTPUT / "examples"
DPI = 300
FIXED_GAMMA = 0.3
GAMMAS = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)


def prepare_directories() -> None:
    METRICS.mkdir(parents=True, exist_ok=True)
    PLOTS.mkdir(parents=True, exist_ok=True)
    for rank in ("best_5", "worst_5"):
        for kind in ("original", "enhanced", "ground_truth", "comparisons"):
            (EXAMPLES / rank / kind).mkdir(parents=True, exist_ok=True)


def read_existing_gamma_metrics() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load existing per-gamma results; no Gamma transformation is repeated."""
    tables: list[pd.DataFrame] = []
    for gamma in GAMMAS:
        path = GAMMA_METRICS / f"per_image_metrics_gamma_{gamma:.1f}.csv"
        if not path.exists():
            raise FileNotFoundError(f"Missing existing intermediate result: {path}")
        tables.append(pd.read_csv(path))
    all_metrics = pd.concat(tables, ignore_index=True)
    fixed = all_metrics[all_metrics["gamma"] == FIXED_GAMMA].copy()
    optimal = (
        all_metrics.sort_values(["image", "psnr", "gamma"], ascending=[True, False, True])
        .drop_duplicates("image")
        .rename(columns={"gamma": "optimal_gamma", "psnr": "optimal_psnr", "ssim": "optimal_ssim"})
    )
    optimal = optimal[["image", "optimal_gamma", "optimal_psnr", "optimal_ssim"]]
    return fixed, optimal


def read_image(name: str, folder: str) -> np.ndarray:
    image = cv2.imread(str(DATASET / folder / name), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(f"Could not read {folder}/{name}")
    return image


def calculate_baseline(validation_names: list[str]) -> pd.DataFrame:
    records: list[dict[str, float | str]] = []
    for name in validation_names:
        low = read_image(name, "low")
        high = read_image(name, "high")
        records.append(
            {
                "image": name,
                "baseline_psnr": float(peak_signal_noise_ratio(high, low, data_range=255)),
                "baseline_ssim": float(structural_similarity(high, low, channel_axis=2, data_range=255)),
                "input_brightness": float(cv2.cvtColor(low, cv2.COLOR_BGR2GRAY).mean()),
            }
        )
    return pd.DataFrame(records)


def calculate_issue_measurements(names: list[str]) -> pd.DataFrame:
    """Calculate measurable indicators, keeping interpretation deliberately cautious."""
    records: list[dict[str, float | str]] = []
    for name in names:
        low = read_image(name, "low")
        high = read_image(name, "high")
        enhanced = cv2.imread(str(FIXED_ENHANCED / name), cv2.IMREAD_COLOR)
        if enhanced is None:
            raise FileNotFoundError(f"Could not read existing enhanced image: {enhanced}")

        low_gray = cv2.cvtColor(low, cv2.COLOR_BGR2GRAY)
        enhanced_gray = cv2.cvtColor(enhanced, cv2.COLOR_BGR2GRAY)
        high_gray = cv2.cvtColor(high, cv2.COLOR_BGR2GRAY)
        low_hsv = cv2.cvtColor(low, cv2.COLOR_BGR2HSV)
        enhanced_hsv = cv2.cvtColor(enhanced, cv2.COLOR_BGR2HSV)
        high_hsv = cv2.cvtColor(high, cv2.COLOR_BGR2HSV)

        low_float = low.astype(np.float32) / 255.0
        enhanced_float = enhanced.astype(np.float32) / 255.0
        high_float = high.astype(np.float32) / 255.0
        low_chroma = low_float / (low_float.sum(axis=2, keepdims=True) + 1e-6)
        enhanced_chroma = enhanced_float / (enhanced_float.sum(axis=2, keepdims=True) + 1e-6)
        high_chroma = high_float / (high_float.sum(axis=2, keepdims=True) + 1e-6)

        low_laplacian = cv2.Laplacian(low_gray, cv2.CV_64F).var()
        enhanced_laplacian = cv2.Laplacian(enhanced_gray, cv2.CV_64F).var()
        records.append(
            {
                "image": name,
                "original_brightness": float(low_gray.mean()),
                "enhanced_brightness": float(enhanced_gray.mean()),
                "ground_truth_brightness": float(high_gray.mean()),
                "original_dark_pixel_fraction": float((low_gray < 16).mean()),
                "enhanced_dark_pixel_fraction": float((enhanced_gray < 16).mean()),
                "ground_truth_dark_pixel_fraction": float((high_gray < 16).mean()),
                "original_clipped_high_fraction": float((low_gray >= 250).mean()),
                "enhanced_clipped_high_fraction": float((enhanced_gray >= 250).mean()),
                "ground_truth_clipped_high_fraction": float((high_gray >= 250).mean()),
                "laplacian_variance_original": float(low_laplacian),
                "laplacian_variance_enhanced": float(enhanced_laplacian),
                "high_frequency_energy_ratio": float(enhanced_laplacian / (low_laplacian + 1e-8)),
                "chroma_mae_original_to_enhanced": float(np.abs(low_chroma - enhanced_chroma).mean()),
                "chroma_mae_enhanced_to_ground_truth": float(np.abs(enhanced_chroma - high_chroma).mean()),
                "saturation_mae_enhanced_to_ground_truth": float(
                    np.abs(enhanced_hsv[:, :, 1].astype(np.float32) - high_hsv[:, :, 1]).mean() / 255.0
                ),
            }
        )
    return pd.DataFrame(records)


def save_comparison_examples(names: list[str], fixed: pd.DataFrame, rank: str) -> None:
    metrics = fixed.set_index("image")
    for name in names:
        low = read_image(name, "low")
        high = read_image(name, "high")
        enhanced = cv2.imread(str(FIXED_ENHANCED / name), cv2.IMREAD_COLOR)
        if enhanced is None:
            raise FileNotFoundError(f"Could not read existing enhanced image: {name}")
        base = EXAMPLES / rank
        cv2.imwrite(str(base / "original" / name), low)
        cv2.imwrite(str(base / "enhanced" / name), enhanced)
        cv2.imwrite(str(base / "ground_truth" / name), high)

        row = metrics.loc[name]
        images = [
            cv2.cvtColor(low, cv2.COLOR_BGR2RGB),
            cv2.cvtColor(enhanced, cv2.COLOR_BGR2RGB),
            cv2.cvtColor(high, cv2.COLOR_BGR2RGB),
        ]
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        for axis, image, title in zip(
            axes, images, ("Original Low-Light", "Gamma Enhanced", "Ground Truth")
        ):
            axis.imshow(image)
            axis.set_title(title)
            axis.axis("off")
        fig.suptitle(f"{name} | Gamma=0.3 | PSNR={row['psnr']:.2f} dB | SSIM={row['ssim']:.3f}")
        fig.tight_layout()
        fig.savefig(base / "comparisons" / name, dpi=DPI, bbox_inches="tight")
        plt.close(fig)


def save_plots(merged: pd.DataFrame, issue: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(10, 6))
    counts = merged["optimal_gamma"].value_counts().sort_index()
    ax.bar(counts.index.astype(str), counts.values)
    ax.set_title("Distribution of Image-Specific Optimal Gamma")
    ax.set_xlabel("Optimal Gamma")
    ax.set_ylabel("Number of Images")
    fig.tight_layout()
    fig.savefig(PLOTS / "optimal_gamma_distribution.png", dpi=DPI)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.scatter(merged["input_brightness"], merged["optimal_gamma"], alpha=0.75)
    ax.set_title("Input Brightness vs. Image-Specific Optimal Gamma")
    ax.set_xlabel("Original Mean Pixel Intensity")
    ax.set_ylabel("Optimal Gamma")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(PLOTS / "input_brightness_vs_optimal_gamma.png", dpi=DPI)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.boxplot(
        [merged["baseline_psnr"], merged["psnr"], merged["optimal_psnr"]],
        tick_labels=["Baseline", "Fixed Gamma=0.3", "Image-Specific Optimal"],
    )
    ax.set_title("PSNR Comparison Across Gamma Selection Strategies")
    ax.set_ylabel("PSNR (dB)")
    fig.tight_layout()
    fig.savefig(PLOTS / "psnr_strategy_comparison.png", dpi=DPI)
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    issue.boxplot(
        column=["original_dark_pixel_fraction", "enhanced_dark_pixel_fraction", "ground_truth_dark_pixel_fraction"],
        ax=axes[0],
    )
    axes[0].set_title("Dark Pixel Fraction")
    issue.boxplot(
        column=["original_clipped_high_fraction", "enhanced_clipped_high_fraction", "ground_truth_clipped_high_fraction"],
        ax=axes[1],
    )
    axes[1].set_title("High-Intensity Clipping Fraction")
    issue.boxplot(column=["high_frequency_energy_ratio"], ax=axes[2])
    axes[2].set_title("High-Frequency Energy Ratio")
    for axis in axes:
        axis.set_ylabel("Fraction / Ratio")
        axis.tick_params(axis="x", rotation=35)
    fig.suptitle("Measured Gamma Correction Error Proxies")
    fig.tight_layout()
    fig.savefig(PLOTS / "error_proxies.png", dpi=DPI, bbox_inches="tight")
    plt.close(fig)


def write_report(merged: pd.DataFrame, issue: pd.DataFrame, best_names: list[str], worst_names: list[str]) -> None:
    baseline_psnr = merged["baseline_psnr"].mean()
    baseline_ssim = merged["baseline_ssim"].mean()
    fixed_psnr = merged["psnr"].mean()
    fixed_ssim = merged["ssim"].mean()
    optimal_psnr = merged["optimal_psnr"].mean()
    optimal_ssim = merged["optimal_ssim"].mean()
    corr = merged["input_brightness"].corr(merged["optimal_gamma"])
    increased_hf = (issue["high_frequency_energy_ratio"] > 1).mean() * 100
    enhanced_clip = issue["enhanced_clipped_high_fraction"].mean()
    original_clip = issue["original_clipped_high_fraction"].mean()
    enhanced_dark = issue["enhanced_dark_pixel_fraction"].mean()
    original_dark = issue["original_dark_pixel_fraction"].mean()
    chroma_shift = issue["chroma_mae_original_to_enhanced"].mean()
    chroma_gt_error = issue["chroma_mae_enhanced_to_ground_truth"].mean()

    report = f"""# Gamma Correction Error Analysis

## Scope

- Same fixed `our485` validation split: **97 images**, `random seed=42`.
- `eval15` was not used.
- Existing Gamma Correction CSVs and images were reused; no Gamma experiment was rerun.

## Baseline and enhanced performance

| Method | Mean PSNR (dB) | Mean SSIM |
|---|---:|---:|
| Original low-light baseline | {baseline_psnr:.4f} | {baseline_ssim:.4f} |
| Fixed gamma = 0.3 | {fixed_psnr:.4f} | {fixed_ssim:.4f} |
| Image-specific PSNR-optimal gamma | {optimal_psnr:.4f} | {optimal_ssim:.4f} |

Fixed gamma=0.3 improves the baseline by **{fixed_psnr - baseline_psnr:.4f} dB PSNR** and **{fixed_ssim - baseline_ssim:.4f} SSIM**. Image-specific gamma adds **{optimal_psnr - fixed_psnr:.4f} dB PSNR** over fixed gamma=0.3.

The image-specific result is a **reference-dependent theoretical upper-bound analysis**: each image's gamma was selected using its ground-truth PSNR. It is not a deployable selection rule without access to the reference image.

## Image-specific gamma and brightness

- Optimal gamma distribution and brightness relation are in the plots folder.
- Pearson correlation between input brightness and optimal gamma: **{corr:.4f}**.
- Best fixed-gamma PSNR examples: {', '.join(best_names)}.
- Worst fixed-gamma PSNR examples: {', '.join(worst_names)}.

## Measured issue proxies

- **Noise/detail proxy:** the Laplacian-variance ratio (enhanced/original) exceeded 1 for **{increased_hf:.1f}%** of images. This indicates increased high-frequency energy, but cannot by itself prove noise amplification because real detail and noise are confounded.
- **Over-lighting/clipping proxy:** mean high-intensity clipping fraction changed from **{original_clip:.4f}** in the input to **{enhanced_clip:.4f}** after gamma=0.3. This is a measurable clipping statistic, not a universal perceptual overexposure judgment.
- **Under-lighting proxy:** mean dark-pixel fraction changed from **{original_dark:.4f}** to **{enhanced_dark:.4f}**. The enhanced distribution should be interpreted together with the ground truth and brightness plots.
- **Color distortion proxy:** mean chromaticity shift from original to enhanced was **{chroma_shift:.6f}**; enhanced-to-ground-truth chromaticity MAE was **{chroma_gt_error:.6f}**. These values quantify color change/error but do not establish visible color distortion without a perceptual assessment.

No possible problem is reported as a definitive finding unless supported by these measurements. Detailed per-image values are in `metrics/baseline_and_optimal_metrics.csv` and `metrics/issue_measurements.csv`.
"""
    (OUTPUT / "GAMMA_ERROR_ANALYSIS.md").write_text(report, encoding="utf-8")


def main() -> None:
    prepare_directories()
    split = pd.read_csv(GAMMA_METRICS / "validation_split.csv")
    validation_names = split.loc[split["split"] == "validation", "image"].tolist()
    fixed, optimal = read_existing_gamma_metrics()
    baseline = calculate_baseline(validation_names)
    merged = baseline.merge(fixed, on="image", validate="one_to_one").merge(optimal, on="image", validate="one_to_one")
    merged["psnr_gain_vs_baseline"] = merged["psnr"] - merged["baseline_psnr"]
    merged["ssim_gain_vs_baseline"] = merged["ssim"] - merged["baseline_ssim"]
    merged.to_csv(METRICS / "baseline_and_optimal_metrics.csv", index=False)

    issue = calculate_issue_measurements(validation_names)
    issue.to_csv(METRICS / "issue_measurements.csv", index=False)

    best_names = merged.nlargest(5, "psnr")["image"].tolist()
    worst_names = merged.nsmallest(5, "psnr")["image"].tolist()
    pd.DataFrame({"rank": range(1, 6), "image": best_names}).to_csv(METRICS / "fixed_gamma_best_5.csv", index=False)
    pd.DataFrame({"rank": range(1, 6), "image": worst_names}).to_csv(METRICS / "fixed_gamma_worst_5.csv", index=False)
    save_comparison_examples(best_names, fixed, "best_5")
    save_comparison_examples(worst_names, fixed, "worst_5")
    save_plots(merged, issue)
    write_report(merged, issue, best_names, worst_names)

    print("Baseline mean PSNR/SSIM:", baseline["baseline_psnr"].mean(), baseline["baseline_ssim"].mean())
    print("Fixed gamma=0.3 mean PSNR/SSIM:", fixed["psnr"].mean(), fixed["ssim"].mean())
    print("Image-specific optimal mean PSNR/SSIM:", optimal["optimal_psnr"].mean(), optimal["optimal_ssim"].mean())
    print("Best fixed-gamma images:", ", ".join(best_names))
    print("Worst fixed-gamma images:", ", ".join(worst_names))
    print("Outputs saved to:", OUTPUT)


if __name__ == "__main__":
    main()
