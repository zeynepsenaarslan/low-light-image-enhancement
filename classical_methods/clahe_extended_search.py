"""Extended CLAHE search that reuses the completed first CLAHE scan."""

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
CLAHE_ROOT = ROOT / "results" / "classical" / "clahe"
OUTPUT = CLAHE_ROOT / "extended_search"
METRICS = OUTPUT / "metrics"
PLOTS = OUTPUT / "plots"
ERROR = OUTPUT / "error_analysis"
EXAMPLES = ERROR / "examples"
GAMMA_ROOT = ROOT / "results" / "classical" / "gamma"
HE_ROOT = ROOT / "results" / "classical" / "he"
GAMMA_METRICS = GAMMA_ROOT / "metrics"
HE_METRICS = HE_ROOT / "metrics"
DPI = 300
EXTENDED_CLIPS = (8.0, 10.0, 12.0, 15.0, 20.0, 30.0, 40.0)
EXTENDED_TILES = ((2, 2), (4, 4), (8, 8))
ALL_CLIPS = (1.0, 2.0, 3.0, 4.0, 5.0, 8.0, 10.0, 12.0, 15.0, 20.0, 30.0, 40.0)
ALL_TILES = ("2x2", "4x4", "8x8", "16x16")


def prepare_directories() -> None:
    for directory in (OUTPUT / "original", OUTPUT / "ground_truth", OUTPUT / "enhanced", OUTPUT / "comparisons", METRICS, PLOTS, ERROR):
        directory.mkdir(parents=True, exist_ok=True)
    for group in ("new_best_5", "new_worst_5"):
        for kind in ("original", "enhanced", "ground_truth", "comparisons"):
            (EXAMPLES / group / kind).mkdir(parents=True, exist_ok=True)


def read_image(name: str, folder: str) -> np.ndarray:
    image = cv2.imread(str(DATASET / folder / name), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(f"Could not read {folder}/{name}")
    return image


def apply_clahe(image: np.ndarray, clip_limit: float, tile_grid: tuple[int, int]) -> tuple[np.ndarray, float]:
    """Use the original CLAHE timing principle and LAB-L implementation."""
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid)
    start = time.perf_counter()
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    lab[:, :, 0] = clahe.apply(lab[:, :, 0])
    enhanced = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
    return enhanced, (time.perf_counter() - start) * 1000.0


def load_pairs(names: list[str]) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    pairs = {}
    for name in names:
        low, high = read_image(name, "low"), read_image(name, "high")
        if low.shape != high.shape:
            raise ValueError(f"Shape mismatch for {name}")
        pairs[name] = (low, high)
    return pairs


def evaluate_combination(clip_limit: float, tile_grid: tuple[int, int], pairs: dict[str, tuple[np.ndarray, np.ndarray]]) -> tuple[dict[str, float | int | str], pd.DataFrame]:
    rows = []
    label = f"{tile_grid[0]}x{tile_grid[1]}"
    for name, (low, high) in pairs.items():
        enhanced, elapsed_ms = apply_clahe(low, clip_limit, tile_grid)
        gray = cv2.cvtColor(enhanced, cv2.COLOR_BGR2GRAY)
        rows.append({
            "image": name, "clip_limit": clip_limit, "tile_grid_size": label,
            "tile_width": tile_grid[0], "tile_height": tile_grid[1],
            "psnr": float(peak_signal_noise_ratio(high, enhanced, data_range=255)),
            "ssim": float(structural_similarity(high, enhanced, channel_axis=2, data_range=255)),
            "processing_time_ms": elapsed_ms, "mean_brightness": float(gray.mean()), "global_contrast": float(gray.std()),
        })
    details = pd.DataFrame(rows)
    summary = {
        "clip_limit": clip_limit, "tile_grid_size": label, "tile_width": tile_grid[0], "tile_height": tile_grid[1],
        "mean_psnr": details.psnr.mean(), "mean_ssim": details.ssim.mean(),
        "mean_processing_time_ms": details.processing_time_ms.mean(), "psnr_std": details.psnr.std(ddof=0),
        "ssim_std": details.ssim.std(ddof=0), "n_images": len(details),
    }
    return summary, details


def run_extended_search(pairs: dict[str, tuple[np.ndarray, np.ndarray]]) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    first_results = pd.read_csv(CLAHE_ROOT / "metrics" / "clahe_parameter_results.csv")
    first_details = pd.read_csv(CLAHE_ROOT / "metrics" / "clahe_per_image_metrics.csv")
    extended_path = METRICS / "extended_parameter_results.csv"
    extended_details_path = METRICS / "extended_per_image_metrics.csv"
    extended = pd.read_csv(extended_path) if extended_path.exists() else pd.DataFrame(columns=first_results.columns)
    extended_details = pd.read_csv(extended_details_path) if extended_details_path.exists() else pd.DataFrame(columns=first_details.columns)

    for index, (clip_limit, tile_grid) in enumerate(((c, t) for c in EXTENDED_CLIPS for t in EXTENDED_TILES), start=1):
        label = f"{tile_grid[0]}x{tile_grid[1]}"
        existing = extended[(extended.clip_limit == clip_limit) & (extended.tile_grid_size == label)]
        detail_count = len(extended_details[(extended_details.clip_limit == clip_limit) & (extended_details.tile_grid_size == label)])
        if len(existing) == 1 and detail_count == len(pairs):
            print(f"[{index}/21] Skipping completed clipLimit={clip_limit}, tileGridSize={label}")
            continue
        first_match = first_results[(first_results.clip_limit == clip_limit) & (first_results.tile_grid_size == label)]
        first_detail_match = first_details[(first_details.clip_limit == clip_limit) & (first_details.tile_grid_size == label)]
        if len(first_match) == 1 and len(first_detail_match) == len(pairs):
            summary = first_match.iloc[0].to_dict()
            details = first_detail_match.copy()
            print(f"[{index}/21] Reusing existing clipLimit={clip_limit}, tileGridSize={label}")
        else:
            summary, details = evaluate_combination(clip_limit, tile_grid, pairs)
            print(f"[{index}/21] Computed clipLimit={clip_limit}, tileGridSize={label}")
        extended = pd.concat([extended, pd.DataFrame([summary])], ignore_index=True).drop_duplicates(["clip_limit", "tile_grid_size"], keep="last")
        extended_details = pd.concat([extended_details, details], ignore_index=True).drop_duplicates(["image", "clip_limit", "tile_grid_size"], keep="last")
        extended = extended.sort_values(["clip_limit", "tile_width"])
        extended.to_csv(extended_path, index=False)
        extended_details.to_csv(extended_details_path, index=False)

    combined_results = pd.concat([first_results, extended], ignore_index=True).drop_duplicates(["clip_limit", "tile_grid_size"], keep="last").sort_values(["clip_limit", "tile_width"])
    combined_details = pd.concat([first_details, extended_details], ignore_index=True).drop_duplicates(["image", "clip_limit", "tile_grid_size"], keep="last")
    combined_results.to_csv(METRICS / "combined_parameter_results.csv", index=False)
    return extended, extended_details, combined_results, combined_details


def heatmap(results: pd.DataFrame, column: str, title: str, filename: str) -> None:
    pivot = results.pivot(index="tile_grid_size", columns="clip_limit", values=column).reindex(index=ALL_TILES, columns=ALL_CLIPS)
    data = np.ma.masked_invalid(pivot.to_numpy(dtype=float))
    cmap = plt.get_cmap("viridis").copy()
    cmap.set_bad("white")
    fig, ax = plt.subplots(figsize=(12, 6))
    image = ax.imshow(data, aspect="auto", cmap=cmap)
    ax.set_xticks(range(len(ALL_CLIPS)), [str(x) for x in ALL_CLIPS])
    ax.set_yticks(range(len(ALL_TILES)), ALL_TILES)
    ax.set_xlabel("Clip Limit")
    ax.set_ylabel("Tile Grid Size")
    ax.set_title(title)
    for i in range(pivot.shape[0]):
        for j in range(pivot.shape[1]):
            value = pivot.iloc[i, j]
            if pd.notna(value):
                ax.text(j, i, f"{value:.3f}", ha="center", va="center", color="white", fontsize=7)
    fig.colorbar(image, ax=ax, label=column.replace("_", " ").title())
    fig.tight_layout()
    fig.savefig(PLOTS / filename, dpi=DPI)
    plt.close(fig)


def load_method_comparisons(names: list[str]) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    baseline = pd.read_csv(GAMMA_ROOT / "error_analysis" / "metrics" / "baseline_and_optimal_metrics.csv")
    baseline = baseline[baseline.image.isin(names)]
    gamma = pd.read_csv(GAMMA_METRICS / "per_image_metrics_gamma_0.3.csv")
    gamma = gamma[gamma.image.isin(names)].rename(columns={"psnr": "gamma_psnr", "ssim": "gamma_ssim"})
    he = pd.read_csv(HE_METRICS / "he_per_image_metrics.csv")
    he = he[he.image.isin(names)].rename(columns={"psnr": "he_psnr", "ssim": "he_ssim"})
    return baseline, gamma, he


def save_best_outputs(best: pd.Series, best_details: pd.DataFrame, pairs: dict[str, tuple[np.ndarray, np.ndarray]]) -> dict[str, np.ndarray]:
    enhanced_images = {}
    detail_index = best_details.set_index("image")
    tile = (int(best.tile_width), int(best.tile_height))
    for name, (low, high) in pairs.items():
        enhanced, _ = apply_clahe(low, float(best.clip_limit), tile)
        enhanced_images[name] = enhanced
        cv2.imwrite(str(OUTPUT / "original" / name), low)
        cv2.imwrite(str(OUTPUT / "enhanced" / name), enhanced)
        cv2.imwrite(str(OUTPUT / "ground_truth" / name), high)
        row = detail_index.loc[name]
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        for axis, image, title in zip(axes, (low, enhanced, high), ("Original Low-Light", "CLAHE Enhanced", "Ground Truth")):
            axis.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
            axis.set_title(title)
            axis.axis("off")
        fig.suptitle(f"{name} | clipLimit={best.clip_limit:.1f}, tileGridSize={best.tile_grid_size} | PSNR={row.psnr:.2f} dB | SSIM={row.ssim:.3f}")
        fig.tight_layout()
        fig.savefig(OUTPUT / "comparisons" / name, dpi=DPI, bbox_inches="tight")
        plt.close(fig)
    return enhanced_images


def save_plots(combined: pd.DataFrame, best: pd.Series, pairs: dict[str, tuple[np.ndarray, np.ndarray]], enhanced: dict[str, np.ndarray]) -> None:
    heatmap(combined, "mean_psnr", "PSNR Heatmap: Clip Limit vs. Tile Grid Size", "psnr_heatmap.png")
    heatmap(combined, "mean_ssim", "SSIM Heatmap: Clip Limit vs. Tile Grid Size", "ssim_heatmap.png")
    clips = sorted(combined.clip_limit.unique())
    for column, title, ylabel, filename in (("mean_psnr", "Clip Limit vs. PSNR", "Mean PSNR (dB)", "clip_limit_vs_psnr.png"), ("mean_ssim", "Clip Limit vs. SSIM", "Mean SSIM", "clip_limit_vs_ssim.png")):
        fig, ax = plt.subplots(figsize=(10, 6))
        for tile in ALL_TILES:
            subset = combined[combined.tile_grid_size == tile].sort_values("clip_limit")
            ax.plot(subset.clip_limit, subset[column], marker="o", label=tile)
        ax.set_title(title)
        ax.set_xlabel("Clip Limit")
        ax.set_ylabel(ylabel)
        ax.set_xticks(clips)
        ax.legend(title="Tile Grid Size")
        ax.grid(alpha=0.25)
        fig.tight_layout()
        fig.savefig(PLOTS / filename, dpi=DPI)
        plt.close(fig)

    original_brightness, clahe_brightness = [], []
    original_contrast, clahe_contrast = [], []
    for name, (low, _) in pairs.items():
        gray = cv2.cvtColor(low, cv2.COLOR_BGR2GRAY)
        enhanced_gray = cv2.cvtColor(enhanced[name], cv2.COLOR_BGR2GRAY)
        original_brightness.append(gray.mean()); clahe_brightness.append(enhanced_gray.mean())
        original_contrast.append(gray.std()); clahe_contrast.append(enhanced_gray.std())
    for before, after, title, xlabel, filename in ((original_brightness, clahe_brightness, "Original vs. Enhanced Brightness Distribution", "Mean Pixel Intensity", "brightness_distribution.png"), (original_contrast, clahe_contrast, "Original vs. Enhanced Contrast Distribution", "Global Contrast (Pixel Intensity Standard Deviation)", "contrast_distribution.png")):
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.hist(before, bins=30, alpha=0.7, label="Original Low-Light")
        ax.hist(after, bins=30, alpha=0.7, label="CLAHE Enhanced")
        ax.set_title(title); ax.set_xlabel(xlabel); ax.set_ylabel("Number of Images"); ax.legend()
        fig.tight_layout(); fig.savefig(PLOTS / filename, dpi=DPI); plt.close(fig)


def calculate_error_metrics(names: list[str], best: pd.Series, best_details: pd.DataFrame, enhanced: dict[str, np.ndarray], baseline: pd.DataFrame, gamma: pd.DataFrame, he: pd.DataFrame) -> pd.DataFrame:
    bidx, gidx, hidx, cidx = baseline.set_index("image"), gamma.set_index("image"), he.set_index("image"), best_details.set_index("image")
    rows = []
    for name in names:
        low = read_image(name, "low"); high = read_image(name, "high"); clahe = enhanced[name]
        low_gray, clahe_gray, gt_gray = [cv2.cvtColor(x, cv2.COLOR_BGR2GRAY) for x in (low, clahe, high)]
        low_f, clahe_f, gt_f = [x.astype(np.float32) / 255.0 for x in (low, clahe, high)]
        low_chroma = low_f / (low_f.sum(axis=2, keepdims=True) + 1e-6)
        clahe_chroma = clahe_f / (clahe_f.sum(axis=2, keepdims=True) + 1e-6)
        gt_chroma = gt_f / (gt_f.sum(axis=2, keepdims=True) + 1e-6)
        lap_low = cv2.Laplacian(low_gray, cv2.CV_64F).var(); lap_clahe = cv2.Laplacian(clahe_gray, cv2.CV_64F).var()
        rows.append({
            "image": name, "baseline_psnr": bidx.loc[name, "baseline_psnr"], "gamma_psnr": gidx.loc[name, "gamma_psnr"], "he_psnr": hidx.loc[name, "he_psnr"], "clahe_psnr": cidx.loc[name, "psnr"],
            "baseline_ssim": bidx.loc[name, "baseline_ssim"], "gamma_ssim": gidx.loc[name, "gamma_ssim"], "he_ssim": hidx.loc[name, "he_ssim"], "clahe_ssim": cidx.loc[name, "ssim"],
            "original_dark_pixel_fraction": (low_gray < 16).mean(), "clahe_dark_pixel_fraction": (clahe_gray < 16).mean(), "ground_truth_dark_pixel_fraction": (gt_gray < 16).mean(),
            "original_clipped_high_fraction": (low_gray >= 250).mean(), "clahe_clipped_high_fraction": (clahe_gray >= 250).mean(), "ground_truth_clipped_high_fraction": (gt_gray >= 250).mean(),
            "high_frequency_energy_ratio_clahe_original": lap_clahe / (lap_low + 1e-8), "contrast_ratio_clahe_original": clahe_gray.std() / (low_gray.std() + 1e-8),
            "chroma_mae_original_to_clahe": np.abs(low_chroma - clahe_chroma).mean(), "chroma_mae_clahe_to_ground_truth": np.abs(clahe_chroma - gt_chroma).mean(),
        })
    return pd.DataFrame(rows)


def save_error_examples(names: list[str], group: str, enhanced: dict[str, np.ndarray], pairs: dict[str, tuple[np.ndarray, np.ndarray]]) -> None:
    for name in names:
        low, high = pairs[name]
        base = EXAMPLES / group
        for image, kind in ((low, "original"), (enhanced[name], "enhanced"), (high, "ground_truth")):
            cv2.imwrite(str(base / kind / name), image)
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        for axis, image, title in zip(axes, (low, enhanced[name], high), ("Original Low-Light", "New CLAHE Best", "Ground Truth")):
            axis.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB)); axis.set_title(title); axis.axis("off")
        fig.suptitle(f"{name} | New CLAHE Best | Original | CLAHE | Ground Truth")
        fig.tight_layout(); fig.savefig(base / "comparisons" / name, dpi=DPI, bbox_inches="tight"); plt.close(fig)


def write_report(combined: pd.DataFrame, extended: pd.DataFrame, best: pd.Series, first_best: pd.Series, error: pd.DataFrame, baseline: pd.DataFrame, gamma: pd.DataFrame, he: pd.DataFrame, new_best_names: list[str], new_worst_names: list[str], changed: bool) -> None:
    best_ssim = combined.loc[combined.mean_ssim.idxmax()]
    corr = baseline.input_brightness.corr(error.clahe_psnr)
    boundary_psnr = best.clip_limit in (min(EXTENDED_CLIPS), max(EXTENDED_CLIPS)) or best.tile_grid_size in ("2x2", "8x8")
    boundary_ssim = best_ssim.clip_limit in (min(ALL_CLIPS), max(ALL_CLIPS)) or best_ssim.tile_grid_size in ALL_TILES[:1] + ALL_TILES[-1:]
    report = f"""# Extended CLAHE Search Report

## Search and reuse policy

The same 97 `our485` validation images and the existing LAB-L CLAHE implementation principle were used. The first scan's 18 combinations were read from the existing CSV files. Only missing combinations in the second search space were computed; no existing CLAHE, Gamma, HE, EDA, or dataset file was overwritten.

- New search space: clipLimit `{', '.join(map(str, EXTENDED_CLIPS))}` × tileGridSize `2x2, 4x4, 8x8`.
- Extended search rows: **{len(extended)}** (including reused rows).
- Combined unique rows: **{len(combined)}**.
- Combined image evaluations represented: **{len(combined) * 97}**.
- Missing cells in heatmaps are intentionally blank; no values were estimated.

## Optimum comparison

| Search | clipLimit | tileGridSize | Mean PSNR (dB) | Mean SSIM |
|---|---:|---|---:|---:|
| First search best | {first_best.clip_limit:.1f} | {first_best.tile_grid_size} | {first_best.mean_psnr:.4f} | {first_best.mean_ssim:.4f} |
| Combined search best PSNR | {best.clip_limit:.1f} | {best.tile_grid_size} | {best.mean_psnr:.4f} | {best.mean_ssim:.4f} |
| Combined search best SSIM | {best_ssim.clip_limit:.1f} | {best_ssim.tile_grid_size} | {best_ssim.mean_psnr:.4f} | {best_ssim.mean_ssim:.4f} |

The best PSNR combination changed: **{changed}**. The combined-search PSNR optimum is at the extended search boundary: **{boundary_psnr}**. The best SSIM result is at an overall combined-search boundary: **{boundary_ssim}**. No automatic third search was started.

## Reference-method context

Existing validation means were read from the prior CSV files: baseline **{baseline.baseline_psnr.mean():.4f} dB / {baseline.baseline_ssim.mean():.4f} SSIM**, Gamma 0.3 **{gamma.gamma_psnr.mean():.4f} dB / {gamma.gamma_ssim.mean():.4f}**, and HE **{he.he_psnr.mean():.4f} dB / {he.he_ssim.mean():.4f}**.

## Error analysis for the new optimum

- New-best CLAHE images by PSNR: {', '.join(new_best_names)}.
- New-worst CLAHE images by PSNR: {', '.join(new_worst_names)}.
- Input brightness vs. new-best CLAHE PSNR correlation: **{corr:.4f}**.
- High-frequency, clipping, dark-pixel, contrast, and chromaticity proxies are in `error_analysis/extended_error_analysis.csv`. A high-frequency increase is not proof of noise amplification or detail preservation; proxy measurements do not establish color distortion, overexposure, underexposure, or detail loss without perceptual/reference-specific evidence.

Only the new optimum's images were exported because the optimum changed. The processing remains limited to CLAHE; no eval15, adaptive gamma, or machine-learning method was used.
"""
    (OUTPUT / "EXTENDED_SEARCH_REPORT.md").write_text(report, encoding="utf-8")


def main() -> None:
    prepare_directories()
    split = pd.read_csv(GAMMA_METRICS / "validation_split.csv")
    names = split.loc[split.split == "validation", "image"].tolist()
    if len(names) != 97:
        raise ValueError(f"Expected 97 validation images, found {len(names)}")
    pairs = load_pairs(names)
    extended, extended_details, combined, combined_details = run_extended_search(pairs)
    if len(extended) != 21 or len(combined) != 37 or len(extended_details) != 21 * 97 or len(combined_details) != 37 * 97:
        raise ValueError(f"Unexpected search sizes: extended={len(extended)}, combined={len(combined)}, extended_details={len(extended_details)}, combined_details={len(combined_details)}")

    first_best = pd.read_csv(CLAHE_ROOT / "metrics" / "clahe_parameter_results.csv").loc[lambda x: x.mean_psnr.idxmax()]
    best = combined.loc[combined.mean_psnr.idxmax()]
    baseline, gamma, he = load_method_comparisons(names)
    changed = not (float(best.clip_limit) == float(first_best.clip_limit) and best.tile_grid_size == first_best.tile_grid_size)
    best_details = combined_details[(combined_details.clip_limit == best.clip_limit) & (combined_details.tile_grid_size == best.tile_grid_size)]
    enhanced = {}
    if changed:
        enhanced = save_best_outputs(best, best_details, pairs)
        error = calculate_error_metrics(names, best, best_details, enhanced, baseline, gamma, he)
        error.to_csv(ERROR / "extended_error_analysis.csv", index=False)
        new_best = best_details.nlargest(5, "psnr").image.tolist()
        new_worst = best_details.nsmallest(5, "psnr").image.tolist()
        save_error_examples(new_best, "new_best_5", enhanced, pairs)
        save_error_examples(new_worst, "new_worst_5", enhanced, pairs)
    else:
        error = pd.DataFrame()
        new_best, new_worst = [], []
    save_plots(combined, best, pairs, enhanced if enhanced else {name: apply_clahe(low, float(best.clip_limit), (int(best.tile_width), int(best.tile_height)))[0] for name, (low, _) in pairs.items()})
    write_report(combined, extended, best, first_best, error, baseline, gamma, he, new_best, new_worst, changed)
    print(f"Validation images: {len(names)}")
    print(f"Extended combinations: {len(extended)}; combined unique combinations: {len(combined)}")
    print(f"Extended per-image rows: {len(extended_details)}; combined per-image rows: {len(combined_details)}")
    print(f"First best: clipLimit={first_best.clip_limit}, tileGridSize={first_best.tile_grid_size}, PSNR={first_best.mean_psnr:.4f}")
    print(f"Combined best: clipLimit={best.clip_limit}, tileGridSize={best.tile_grid_size}, PSNR={best.mean_psnr:.4f}")
    print(f"Outputs saved to: {OUTPUT}")


if __name__ == "__main__":
    main()
