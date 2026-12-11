"""CLAHE parameter search and analysis on the fixed Gamma/HE validation split."""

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
HE_ROOT = ROOT / "results" / "classical" / "he"
CLAHE_ROOT = ROOT / "results" / "classical" / "clahe"
GAMMA_METRICS = GAMMA_ROOT / "metrics"
HE_METRICS = HE_ROOT / "metrics"
METRICS = CLAHE_ROOT / "metrics"
PLOTS = CLAHE_ROOT / "plots"
ERROR_ANALYSIS = CLAHE_ROOT / "error_analysis"
ERROR_PLOTS = ERROR_ANALYSIS / "plots"
ERROR_EXAMPLES = ERROR_ANALYSIS / "examples"
DPI = 300
CLIP_LIMITS = (1.0, 2.0, 3.0, 4.0, 5.0, 8.0)
TILE_GRIDS = ((4, 4), (8, 8), (16, 16))
PARAMETER_COLUMNS = [
    "clip_limit", "tile_grid_size", "tile_width", "tile_height",
    "mean_psnr", "mean_ssim", "mean_processing_time_ms", "psnr_std", "ssim_std", "n_images",
]
PER_IMAGE_COLUMNS = [
    "image", "clip_limit", "tile_grid_size", "tile_width", "tile_height",
    "psnr", "ssim", "processing_time_ms", "mean_brightness", "global_contrast",
]


def prepare_directories() -> None:
    for directory in (
        CLAHE_ROOT / "original", CLAHE_ROOT / "ground_truth", CLAHE_ROOT / "enhanced",
        CLAHE_ROOT / "comparisons", PLOTS, METRICS, ERROR_ANALYSIS, ERROR_PLOTS,
    ):
        directory.mkdir(parents=True, exist_ok=True)
    for group in ("clahe_best_5", "clahe_worst_5", "gamma_best_5", "gamma_worst_5", "he_best_5", "he_worst_5"):
        for kind in ("original", "gamma", "he", "clahe", "ground_truth", "comparisons"):
            (ERROR_EXAMPLES / group / kind).mkdir(parents=True, exist_ok=True)


def read_image(name: str, folder: str) -> np.ndarray:
    image = cv2.imread(str(DATASET / folder / name), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(f"Could not read {folder}/{name}")
    return image


def load_pairs(names: list[str]) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    pairs = {}
    for name in names:
        low = read_image(name, "low")
        high = read_image(name, "high")
        if low.shape != high.shape:
            raise ValueError(f"Shape mismatch for {name}")
        pairs[name] = (low, high)
    return pairs


def apply_clahe(image: np.ndarray, clip_limit: float, tile_grid: tuple[int, int]) -> tuple[np.ndarray, float]:
    """Apply CLAHE only to LAB-L; timing excludes I/O and metric calculation."""
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid)
    start = time.perf_counter()
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    lab[:, :, 0] = clahe.apply(lab[:, :, 0])
    enhanced = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
    return enhanced, (time.perf_counter() - start) * 1000.0


def evaluate_combination(
    clip_limit: float, tile_grid: tuple[int, int], pairs: dict[str, tuple[np.ndarray, np.ndarray]]
) -> tuple[dict[str, float | int | str], pd.DataFrame]:
    rows = []
    tile_label = f"{tile_grid[0]}x{tile_grid[1]}"
    for name, (low, high) in pairs.items():
        enhanced, elapsed_ms = apply_clahe(low, clip_limit, tile_grid)
        gray = cv2.cvtColor(enhanced, cv2.COLOR_BGR2GRAY)
        rows.append(
            {
                "image": name,
                "clip_limit": clip_limit,
                "tile_grid_size": tile_label,
                "tile_width": tile_grid[0],
                "tile_height": tile_grid[1],
                "psnr": float(peak_signal_noise_ratio(high, enhanced, data_range=255)),
                "ssim": float(structural_similarity(high, enhanced, channel_axis=2, data_range=255)),
                "processing_time_ms": elapsed_ms,
                "mean_brightness": float(gray.mean()),
                "global_contrast": float(gray.std()),
            }
        )
    details = pd.DataFrame(rows, columns=PER_IMAGE_COLUMNS)
    summary = {
        "clip_limit": clip_limit,
        "tile_grid_size": tile_label,
        "tile_width": tile_grid[0],
        "tile_height": tile_grid[1],
        "mean_psnr": details["psnr"].mean(),
        "mean_ssim": details["ssim"].mean(),
        "mean_processing_time_ms": details["processing_time_ms"].mean(),
        "psnr_std": details["psnr"].std(ddof=0),
        "ssim_std": details["ssim"].std(ddof=0),
        "n_images": len(details),
    }
    return summary, details


def run_parameter_search(pairs: dict[str, tuple[np.ndarray, np.ndarray]]) -> tuple[pd.DataFrame, pd.DataFrame]:
    parameter_path = METRICS / "clahe_parameter_results.csv"
    per_image_path = METRICS / "clahe_per_image_metrics.csv"
    results = pd.read_csv(parameter_path) if parameter_path.exists() else pd.DataFrame(columns=PARAMETER_COLUMNS)
    details = pd.read_csv(per_image_path) if per_image_path.exists() else pd.DataFrame(columns=PER_IMAGE_COLUMNS)
    done = {
        (float(row.clip_limit), row.tile_grid_size)
        for row in results.itertuples()
        if int(row.n_images) == len(pairs)
        and len(details[(details["clip_limit"] == float(row.clip_limit)) & (details["tile_grid_size"] == row.tile_grid_size)]) == len(pairs)
    }
    total = len(CLIP_LIMITS) * len(TILE_GRIDS)
    for index, (clip_limit, tile_grid) in enumerate(((c, t) for c in CLIP_LIMITS for t in TILE_GRIDS), start=1):
        tile_label = f"{tile_grid[0]}x{tile_grid[1]}"
        key = (clip_limit, tile_label)
        if key in done:
            print(f"[{index}/{total}] Skipping completed clipLimit={clip_limit}, tileGridSize={tile_label}")
            continue
        summary, new_details = evaluate_combination(clip_limit, tile_grid, pairs)
        results = pd.concat([results, pd.DataFrame([summary])], ignore_index=True)
        details = pd.concat([details, new_details], ignore_index=True)
        results = results.drop_duplicates(["clip_limit", "tile_grid_size"], keep="last").sort_values(["clip_limit", "tile_width"])
        details = details.drop_duplicates(["image", "clip_limit", "tile_grid_size"], keep="last")
        results.to_csv(parameter_path, index=False)
        details.to_csv(per_image_path, index=False)
        print(f"[{index}/{total}] Completed clipLimit={clip_limit}, tileGridSize={tile_label}")
    return pd.read_csv(parameter_path), pd.read_csv(per_image_path)


def load_reference_metrics(names: list[str]) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    baseline = pd.read_csv(GAMMA_ROOT / "error_analysis" / "metrics" / "baseline_and_optimal_metrics.csv")
    baseline = baseline[baseline["image"].isin(names)][["image", "baseline_psnr", "baseline_ssim", "input_brightness"]]
    gamma = pd.read_csv(GAMMA_METRICS / "per_image_metrics_gamma_0.3.csv")
    gamma = gamma[gamma["image"].isin(names)].rename(columns={"psnr": "gamma_psnr", "ssim": "gamma_ssim", "processing_time_seconds": "gamma_processing_time_seconds"})
    he = pd.read_csv(HE_METRICS / "he_per_image_metrics.csv")
    he = he[he["image"].isin(names)].rename(columns={"psnr": "he_psnr", "ssim": "he_ssim", "processing_time_ms": "he_processing_time_ms"})
    gamma_summary = pd.read_csv(GAMMA_METRICS / "gamma_results.csv")
    he_summary = pd.read_csv(HE_METRICS / "he_summary.csv")
    return baseline, gamma, he, pd.concat([gamma_summary.assign(source="gamma"), he_summary.assign(source="he")], ignore_index=True)


def save_best_images(best_details: pd.DataFrame, pairs: dict[str, tuple[np.ndarray, np.ndarray]], best: pd.Series) -> None:
    metrics = best_details.set_index("image")
    for name, (low, high) in pairs.items():
        enhanced, _ = apply_clahe(low, float(best.clip_limit), (int(best.tile_width), int(best.tile_height)))
        cv2.imwrite(str(CLAHE_ROOT / "original" / name), low)
        cv2.imwrite(str(CLAHE_ROOT / "enhanced" / name), enhanced)
        cv2.imwrite(str(CLAHE_ROOT / "ground_truth" / name), high)
        row = metrics.loc[name]
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        for axis, image, title in zip(axes, (low, enhanced, high), ("Original Low-Light", "CLAHE Enhanced", "Ground Truth")):
            axis.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
            axis.set_title(title)
            axis.axis("off")
        fig.suptitle(f"{name} | CLAHE {best.tile_grid_size}, clipLimit={best.clip_limit:.1f} | PSNR={row['psnr']:.2f} dB | SSIM={row['ssim']:.3f}")
        fig.tight_layout()
        fig.savefig(CLAHE_ROOT / "comparisons" / name, dpi=DPI, bbox_inches="tight")
        plt.close(fig)


def heatmap(results: pd.DataFrame, column: str, title: str, filename: str) -> None:
    pivot = results.pivot(index="tile_grid_size", columns="clip_limit", values=column).reindex(index=["4x4", "8x8", "16x16"], columns=CLIP_LIMITS)
    fig, ax = plt.subplots(figsize=(10, 6))
    image = ax.imshow(pivot.values, aspect="auto", cmap="viridis")
    ax.set_xticks(range(len(CLIP_LIMITS)), [str(x) for x in CLIP_LIMITS])
    ax.set_yticks(range(3), pivot.index)
    ax.set_xlabel("Clip Limit")
    ax.set_ylabel("Tile Grid Size")
    ax.set_title(title)
    for i in range(pivot.shape[0]):
        for j in range(pivot.shape[1]):
            ax.text(j, i, f"{pivot.iloc[i, j]:.3f}", ha="center", va="center", color="white", fontsize=8)
    fig.colorbar(image, ax=ax, label=column.replace("_", " ").title())
    fig.tight_layout()
    fig.savefig(PLOTS / filename, dpi=DPI)
    plt.close(fig)


def save_plots(results: pd.DataFrame, details: pd.DataFrame, pairs: dict[str, tuple[np.ndarray, np.ndarray]], summary: pd.DataFrame) -> None:
    heatmap(results, "mean_psnr", "PSNR Heatmap: Clip Limit vs. Tile Grid Size", "psnr_heatmap.png")
    heatmap(results, "mean_ssim", "SSIM Heatmap: Clip Limit vs. Tile Grid Size", "ssim_heatmap.png")
    heatmap(results, "mean_processing_time_ms", "Processing Time Heatmap", "processing_time_heatmap.png")

    for column, title, ylabel, filename in (("mean_psnr", "Clip Limit vs. Average PSNR", "Mean PSNR (dB)", "clip_limit_vs_average_psnr.png"), ("mean_ssim", "Clip Limit vs. Average SSIM", "Mean SSIM", "clip_limit_vs_average_ssim.png")):
        fig, ax = plt.subplots(figsize=(10, 6))
        for tile in ["4x4", "8x8", "16x16"]:
            subset = results[results["tile_grid_size"] == tile]
            ax.plot(subset["clip_limit"], subset[column], marker="o", label=tile)
        ax.set_title(title)
        ax.set_xlabel("Clip Limit")
        ax.set_ylabel(ylabel)
        ax.legend(title="Tile Grid Size")
        ax.grid(alpha=0.25)
        fig.tight_layout()
        fig.savefig(PLOTS / filename, dpi=DPI)
        plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 6))
    for clip in CLIP_LIMITS:
        subset = results[results["clip_limit"] == clip].sort_values("tile_width")
        ax.plot(subset["tile_grid_size"], subset["mean_psnr"], marker="o", label=f"clipLimit={clip:g}")
    ax.set_title("Tile Grid Size vs. Average PSNR")
    ax.set_xlabel("Tile Grid Size")
    ax.set_ylabel("Mean PSNR (dB)")
    ax.legend(ncol=2)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(PLOTS / "tile_grid_size_vs_average_psnr.png", dpi=DPI)
    plt.close(fig)

    original_brightness = []
    original_contrast = []
    enhanced_brightness = details[(details["clip_limit"] == results.loc[results["mean_psnr"].idxmax(), "clip_limit"]) & (details["tile_grid_size"] == results.loc[results["mean_psnr"].idxmax(), "tile_grid_size"])]
    for name, (low, _, _) in pairs.items():
        gray = cv2.cvtColor(low, cv2.COLOR_BGR2GRAY)
        original_brightness.append(gray.mean())
        original_contrast.append(gray.std())
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.hist(original_brightness, bins=30, alpha=0.7, label="Original Low-Light")
    ax.hist(enhanced_brightness["mean_brightness"], bins=30, alpha=0.7, label="CLAHE Enhanced")
    ax.set_title("Original vs. Enhanced Brightness Distribution")
    ax.set_xlabel("Mean Pixel Intensity")
    ax.set_ylabel("Number of Images")
    ax.legend()
    fig.tight_layout()
    fig.savefig(PLOTS / "brightness_distribution_original_vs_clahe.png", dpi=DPI)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.hist(original_contrast, bins=30, alpha=0.7, label="Original Low-Light")
    ax.hist(enhanced_brightness["global_contrast"], bins=30, alpha=0.7, label="CLAHE Enhanced")
    ax.set_title("Original vs. Enhanced Contrast Distribution")
    ax.set_xlabel("Global Contrast (Pixel Intensity Standard Deviation)")
    ax.set_ylabel("Number of Images")
    ax.legend()
    fig.tight_layout()
    fig.savefig(PLOTS / "contrast_distribution_original_vs_clahe.png", dpi=DPI)
    plt.close(fig)

    for metric, title, ylabel, filename in (("mean_psnr", "PSNR Comparison: Baseline vs. Gamma vs. HE vs. CLAHE", "Mean PSNR (dB)", "psnr_comparison_baseline_gamma_he_clahe.png"), ("mean_ssim", "SSIM Comparison: Baseline vs. Gamma vs. HE vs. CLAHE", "Mean SSIM", "ssim_comparison_baseline_gamma_he_clahe.png")):
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.bar(summary["method"], summary[metric])
        ax.set_title(title)
        ax.set_ylabel(ylabel)
        ax.tick_params(axis="x", rotation=20)
        fig.tight_layout()
        fig.savefig(PLOTS / filename, dpi=DPI)
        plt.close(fig)

    timing = summary[summary["method"].isin(["Gamma 0.3", "Histogram Equalization", "CLAHE"])]
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.bar(timing["method"], timing["mean_processing_time_ms"])
    ax.set_title("Processing Time Comparison: Gamma vs. HE vs. CLAHE")
    ax.set_ylabel("Mean Processing Time per Image (ms)")
    fig.tight_layout()
    fig.savefig(PLOTS / "processing_time_comparison_gamma_he_clahe.png", dpi=DPI)
    plt.close(fig)

    values = {"Original Low-Light": [], "CLAHE Enhanced": [], "Ground Truth": []}
    for low, clahe_image, high in pairs.values():
        values["Original Low-Light"].append(cv2.cvtColor(low, cv2.COLOR_BGR2GRAY).ravel())
        values["CLAHE Enhanced"].append(cv2.cvtColor(clahe_image, cv2.COLOR_BGR2GRAY).ravel())
        values["Ground Truth"].append(cv2.cvtColor(high, cv2.COLOR_BGR2GRAY).ravel())
    fig, ax = plt.subplots(figsize=(10, 6))
    bins = np.arange(257) - 0.5
    for label, arrays in values.items():
        ax.hist(np.concatenate(arrays), bins=bins, density=True, histtype="step", linewidth=1.4, label=label)
    ax.set_title("Pixel Intensity Histograms Before and After CLAHE")
    ax.set_xlabel("Pixel Intensity")
    ax.set_ylabel("Density")
    ax.legend()
    fig.tight_layout()
    fig.savefig(PLOTS / "pixel_intensity_histograms_before_after_clahe.png", dpi=DPI)
    plt.close(fig)


def error_analysis(best: pd.Series, best_details: pd.DataFrame, pairs: dict[str, tuple[np.ndarray, np.ndarray]], baseline: pd.DataFrame, gamma: pd.DataFrame, he: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, np.ndarray], list[str], list[str]]:
    best_images = {}
    records = []
    baseline_idx = baseline.set_index("image")
    gamma_idx = gamma.set_index("image")
    he_idx = he.set_index("image")
    best_idx = best_details.set_index("image")
    for name, (low, high) in pairs.items():
        clahe_image, _ = apply_clahe(low, float(best.clip_limit), (int(best.tile_width), int(best.tile_height)))
        best_images[name] = clahe_image
        low_gray = cv2.cvtColor(low, cv2.COLOR_BGR2GRAY)
        clahe_gray = cv2.cvtColor(clahe_image, cv2.COLOR_BGR2GRAY)
        gt_gray = cv2.cvtColor(high, cv2.COLOR_BGR2GRAY)
        low_f = low.astype(np.float32) / 255.0
        clahe_f = clahe_image.astype(np.float32) / 255.0
        gt_f = high.astype(np.float32) / 255.0
        low_chroma = low_f / (low_f.sum(axis=2, keepdims=True) + 1e-6)
        clahe_chroma = clahe_f / (clahe_f.sum(axis=2, keepdims=True) + 1e-6)
        gt_chroma = gt_f / (gt_f.sum(axis=2, keepdims=True) + 1e-6)
        lap_low = cv2.Laplacian(low_gray, cv2.CV_64F).var()
        lap_clahe = cv2.Laplacian(clahe_gray, cv2.CV_64F).var()
        records.append({
            "image": name,
            "baseline_psnr": baseline_idx.loc[name, "baseline_psnr"], "gamma_psnr": gamma_idx.loc[name, "gamma_psnr"], "he_psnr": he_idx.loc[name, "he_psnr"], "clahe_psnr": best_idx.loc[name, "psnr"],
            "baseline_ssim": baseline_idx.loc[name, "baseline_ssim"], "gamma_ssim": gamma_idx.loc[name, "gamma_ssim"], "he_ssim": he_idx.loc[name, "he_ssim"], "clahe_ssim": best_idx.loc[name, "ssim"],
            "original_dark_pixel_fraction": (low_gray < 16).mean(), "clahe_dark_pixel_fraction": (clahe_gray < 16).mean(), "ground_truth_dark_pixel_fraction": (gt_gray < 16).mean(),
            "original_clipped_high_fraction": (low_gray >= 250).mean(), "clahe_clipped_high_fraction": (clahe_gray >= 250).mean(), "ground_truth_clipped_high_fraction": (gt_gray >= 250).mean(),
            "laplacian_variance_original": lap_low, "laplacian_variance_clahe": lap_clahe, "high_frequency_energy_ratio_clahe_original": lap_clahe / (lap_low + 1e-8),
            "contrast_original": low_gray.std(), "contrast_clahe": clahe_gray.std(), "contrast_ground_truth": gt_gray.std(), "contrast_ratio_clahe_original": clahe_gray.std() / (low_gray.std() + 1e-8),
            "chroma_mae_original_to_clahe": np.abs(low_chroma - clahe_chroma).mean(), "chroma_mae_clahe_to_ground_truth": np.abs(clahe_chroma - gt_chroma).mean(),
        })
    error = pd.DataFrame(records)
    error.to_csv(METRICS / "clahe_error_analysis.csv", index=False)
    return error, best_images, best_details.nlargest(5, "psnr")["image"].tolist(), best_details.nsmallest(5, "psnr")["image"].tolist()


def save_five_panel(names: list[str], group: str, clahe_images: dict[str, np.ndarray], pairs: dict[str, tuple[np.ndarray, np.ndarray]]) -> None:
    for name in names:
        low, high = pairs[name]
        gamma_image = cv2.imread(str(GAMMA_ROOT / "enhanced" / name), cv2.IMREAD_COLOR)
        he_image = cv2.imread(str(HE_ROOT / "enhanced" / name), cv2.IMREAD_COLOR)
        clahe_image = clahe_images[name]
        panels = [low, gamma_image, he_image, clahe_image, high]
        titles = ["Original", "Gamma", "HE", "CLAHE", "Ground Truth"]
        base = ERROR_EXAMPLES / group
        for panel, kind in zip(panels, ("original", "gamma", "he", "clahe", "ground_truth")):
            if panel is not None:
                cv2.imwrite(str(base / kind / name), panel)
        fig, axes = plt.subplots(1, 5, figsize=(25, 5))
        for axis, panel, title in zip(axes, panels, titles):
            if panel is not None:
                axis.imshow(cv2.cvtColor(panel, cv2.COLOR_BGR2RGB))
            axis.set_title(title)
            axis.axis("off")
        fig.suptitle(f"{name} | Original | Gamma | HE | CLAHE | Ground Truth")
        fig.tight_layout()
        fig.savefig(base / "comparisons" / name, dpi=DPI, bbox_inches="tight")
        plt.close(fig)


def write_report(results: pd.DataFrame, summary: pd.DataFrame, error: pd.DataFrame, best: pd.Series, best_ssim: pd.Series, clahe_best: list[str], clahe_worst: list[str], gamma_best: list[str], gamma_worst: list[str], he_best: list[str], he_worst: list[str], baseline: pd.DataFrame) -> None:
    clip_boundary = best.clip_limit in (min(CLIP_LIMITS), max(CLIP_LIMITS))
    tile_boundary = int(best.tile_width) in (4, 16)
    ssim_clip_boundary = best_ssim.clip_limit in (min(CLIP_LIMITS), max(CLIP_LIMITS))
    ssim_tile_boundary = int(best_ssim.tile_width) in (4, 16)
    corr = baseline["input_brightness"].corr(error["clahe_psnr"])
    hf = (error["high_frequency_energy_ratio_clahe_original"] > 1).mean() * 100
    clip_before = error["original_clipped_high_fraction"].mean()
    clip_after = error["clahe_clipped_high_fraction"].mean()
    dark_before = error["original_dark_pixel_fraction"].mean()
    dark_after = error["clahe_dark_pixel_fraction"].mean()
    report = f"""# CLAHE Report

## Method and experiment

CLAHE was applied with OpenCV in LAB colour space. Each BGR image was converted to LAB, CLAHE was applied only to the L channel, and the result was converted back to BGR. No independent colour-channel CLAHE was used.

The existing Gamma/HE `validation_split.csv` was reused without creating a new split: **97 `our485` validation images**. `eval15` was not used. Image I/O and metric calculation were excluded from processing time; BGR↔LAB conversions were included.

## Parameter search

All **18 combinations** were evaluated: clipLimit values `{', '.join(map(str, CLIP_LIMITS))}` × tileGridSize values `{', '.join(f'{x}x{x}' for x, _ in TILE_GRIDS)}`. This equals **1,746 image evaluations**. No additional parameter values were tried.

- Best mean PSNR: **clipLimit={best.clip_limit:.1f}, tileGridSize={best.tile_grid_size}**, mean PSNR **{best.mean_psnr:.4f} dB**, mean SSIM **{best.mean_ssim:.4f}**.
- Best mean SSIM: **clipLimit={best_ssim.clip_limit:.1f}, tileGridSize={best_ssim.tile_grid_size}**, mean SSIM **{best_ssim.mean_ssim:.4f}**, mean PSNR **{best_ssim.mean_psnr:.4f} dB**.
- PSNR optimum at search boundary: clipLimit={clip_boundary}, tileGridSize={tile_boundary}.
- SSIM optimum at search boundary: clipLimit={ssim_clip_boundary}, tileGridSize={ssim_tile_boundary}.

The search was not extended beyond the requested ranges.

## Comparison on the validation split

| Method | Mean PSNR (dB) | Mean SSIM | Mean processing time (ms/image) |
|---|---:|---:|---:|
| Baseline | {summary.loc[summary.method == 'Baseline', 'mean_psnr'].iloc[0]:.4f} | {summary.loc[summary.method == 'Baseline', 'mean_ssim'].iloc[0]:.4f} | N/A |
| Gamma 0.3 | {summary.loc[summary.method == 'Gamma 0.3', 'mean_psnr'].iloc[0]:.4f} | {summary.loc[summary.method == 'Gamma 0.3', 'mean_ssim'].iloc[0]:.4f} | {summary.loc[summary.method == 'Gamma 0.3', 'mean_processing_time_ms'].iloc[0]:.5f} |
| HE | {summary.loc[summary.method == 'HE', 'mean_psnr'].iloc[0]:.4f} | {summary.loc[summary.method == 'HE', 'mean_ssim'].iloc[0]:.4f} | {summary.loc[summary.method == 'HE', 'mean_processing_time_ms'].iloc[0]:.5f} |
| CLAHE | {summary.loc[summary.method == 'CLAHE', 'mean_psnr'].iloc[0]:.4f} | {summary.loc[summary.method == 'CLAHE', 'mean_ssim'].iloc[0]:.4f} | {summary.loc[summary.method == 'CLAHE', 'mean_processing_time_ms'].iloc[0]:.5f} |

## Error analysis

- CLAHE best PSNR images: {', '.join(clahe_best)}.
- CLAHE worst PSNR images: {', '.join(clahe_worst)}.
- Gamma-selected best images also inspected with CLAHE: {', '.join(gamma_best)}.
- Gamma-selected worst images also inspected with CLAHE: {', '.join(gamma_worst)}.
- HE-selected best images also inspected with CLAHE: {', '.join(he_best)}.
- HE-selected worst images also inspected with CLAHE: {', '.join(he_worst)}.
- Input brightness vs. CLAHE PSNR Pearson correlation: **{corr:.4f}**.
- Laplacian high-frequency energy increased for **{hf:.1f}%** of images. This is a noise/detail proxy, not proof of noise amplification or detail preservation.
- Mean high-intensity clipping changed from **{clip_before:.4f}** to **{clip_after:.4f}**; mean dark-pixel fraction changed from **{dark_before:.4f}** to **{dark_after:.4f}**. These are exposure proxies only.
- Contrast and chromaticity proxy measurements are in `clahe_error_analysis.csv`. They do not by themselves prove excessive contrast, colour distortion, or detail loss.

CLAHE advantages include local contrast adaptation and better handling of spatially varying illumination than global HE. Limitations include sensitivity to clipLimit/tileGridSize, parameter-dependent processing cost, possible noise/detail amplification, and possible unnatural local contrast. In this run, the selected CLAHE combination averaged {summary.loc[summary.method == 'CLAHE', 'mean_processing_time_ms'].iloc[0]:.5f} ms/image versus HE's {summary.loc[summary.method == 'HE', 'mean_processing_time_ms'].iloc[0]:.5f} ms/image. All conclusions are restricted to this validation split.
"""
    (CLAHE_ROOT / "CLAHE_REPORT.md").write_text(report, encoding="utf-8")


def main() -> None:
    prepare_directories()
    split = pd.read_csv(GAMMA_METRICS / "validation_split.csv")
    names = split.loc[split["split"] == "validation", "image"].tolist()
    if len(names) != 97:
        raise ValueError(f"Expected 97 validation images, found {len(names)}")
    pairs = load_pairs(names)
    results, details = run_parameter_search(pairs)
    if len(results) != 18 or len(details) != 18 * 97:
        raise ValueError(f"Expected 18 combinations and 1746 per-image rows, got {len(results)} and {len(details)}")

    baseline, gamma, he, _ = load_reference_metrics(names)
    best = results.loc[results["mean_psnr"].idxmax()]
    best_ssim = results.loc[results["mean_ssim"].idxmax()]
    best_key = (float(best.clip_limit), best.tile_grid_size)
    best_details = details[(details["clip_limit"] == best_key[0]) & (details["tile_grid_size"] == best_key[1])].copy()
    save_best_images(best_details, pairs, best)

    summary = pd.DataFrame([
        {"method": "Baseline", "mean_psnr": baseline.baseline_psnr.mean(), "mean_ssim": baseline.baseline_ssim.mean(), "mean_processing_time_ms": np.nan},
        {"method": "Gamma 0.3", "mean_psnr": gamma.gamma_psnr.mean(), "mean_ssim": gamma.gamma_ssim.mean(), "mean_processing_time_ms": gamma.gamma_processing_time_seconds.mean() * 1000.0},
        {"method": "HE", "mean_psnr": he.he_psnr.mean(), "mean_ssim": he.he_ssim.mean(), "mean_processing_time_ms": he.he_processing_time_ms.mean()},
        {"method": "CLAHE", "mean_psnr": best.mean_psnr, "mean_ssim": best.mean_ssim, "mean_processing_time_ms": best.mean_processing_time_ms},
    ])
    summary.to_csv(METRICS / "clahe_summary.csv", index=False)
    error, best_images, clahe_best, clahe_worst = error_analysis(best, best_details, pairs, baseline, gamma, he)
    gamma_best = pd.read_csv(GAMMA_ROOT / "error_analysis" / "metrics" / "fixed_gamma_best_5.csv")["image"].tolist()
    gamma_worst = pd.read_csv(GAMMA_ROOT / "error_analysis" / "metrics" / "fixed_gamma_worst_5.csv")["image"].tolist()
    he_error = pd.read_csv(HE_ROOT / "metrics" / "he_error_analysis.csv")
    he_best = he_error.nlargest(5, "he_psnr")["image"].tolist()
    he_worst = he_error.nsmallest(5, "he_psnr")["image"].tolist()
    for names_for_group, group in ((clahe_best, "clahe_best_5"), (clahe_worst, "clahe_worst_5"), (gamma_best, "gamma_best_5"), (gamma_worst, "gamma_worst_5"), (he_best, "he_best_5"), (he_worst, "he_worst_5")):
        save_five_panel(names_for_group, group, best_images, pairs)
    save_plots(results, details, {name: (low, best_images[name], high) for name, (low, high) in pairs.items()}, summary)
    write_report(results, summary, error, best, best_ssim, clahe_best, clahe_worst, gamma_best, gamma_worst, he_best, he_worst, baseline)

    print(f"Validation images: {len(names)}")
    print(f"Parameter combinations: {len(results)}; per-image evaluations: {len(details)}")
    print(results.to_string(index=False))
    print(f"Best PSNR parameters: clipLimit={best.clip_limit}, tileGridSize={best.tile_grid_size}")
    print(f"Best SSIM parameters: clipLimit={best_ssim.clip_limit}, tileGridSize={best_ssim.tile_grid_size}")
    print(f"Outputs saved to: {CLAHE_ROOT}")


if __name__ == "__main__":
    main()
