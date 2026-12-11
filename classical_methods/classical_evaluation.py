"""Final comparison of saved classical enhancement outputs using CIEDE2000."""

from __future__ import annotations

import re
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import Normalize
from skimage.color import deltaE_ciede2000, rgb2lab


ROOT = Path(__file__).resolve().parents[1]
GAMMA_ROOT = ROOT / "results" / "classical" / "gamma"
HE_ROOT = ROOT / "results" / "classical" / "he"
CLAHE_ROOT = ROOT / "results" / "classical" / "clahe"
OUTPUT = ROOT / "results" / "classical" / "final_comparison"
PLOTS = OUTPUT / "plots"
MAPS = OUTPUT / "delta_e_maps"
DPI = 300

METHODS = [
    "Original Low-Light",
    "Gamma Correction (0.3)",
    "Histogram Equalization",
    "CLAHE (8.0, 4x4)",
    "CLAHE (30.0, 2x2)",
]
SHORT_LABELS = ["Baseline", "Gamma 0.3", "HE", "CLAHE 8/4", "CLAHE 30/2"]


def _safe_name(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", value)


def _read_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(path)
    return pd.read_csv(path)


def _validation_images() -> list[str]:
    split = _read_csv(GAMMA_ROOT / "metrics" / "validation_split.csv")
    if "split" in split.columns:
        split = split[split["split"].astype(str).str.lower() == "validation"]
    names = split["image"].astype(str).tolist()
    if len(names) != 97 or len(set(names)) != 97:
        raise ValueError(f"Expected 97 unique validation images, found {len(names)}")
    return names


def _bgr_to_lab(image: np.ndarray) -> np.ndarray:
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    return rgb2lab(rgb)


def _delta_e_map(image: np.ndarray, ground_truth: np.ndarray) -> np.ndarray:
    return deltaE_ciede2000(_bgr_to_lab(image), _bgr_to_lab(ground_truth))


def _load_image(path: Path) -> np.ndarray:
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(path)
    return image


def _saved_paths(image_name: str) -> dict[str, Path]:
    return {
        METHODS[0]: GAMMA_ROOT / "original" / image_name,
        METHODS[1]: GAMMA_ROOT / "enhanced" / image_name,
        METHODS[2]: HE_ROOT / "enhanced" / image_name,
        METHODS[3]: CLAHE_ROOT / "enhanced" / image_name,
        METHODS[4]: CLAHE_ROOT / "extended_search" / "enhanced" / image_name,
    }


def _load_metric_tables() -> dict[str, pd.DataFrame]:
    baseline = _read_csv(GAMMA_ROOT / "error_analysis" / "metrics" / "baseline_and_optimal_metrics.csv")
    baseline = baseline[["image", "baseline_psnr", "baseline_ssim"]].rename(
        columns={"baseline_psnr": "psnr", "baseline_ssim": "ssim"}
    )
    baseline["processing_time_ms"] = np.nan

    gamma = _read_csv(GAMMA_ROOT / "metrics" / "per_image_metrics_gamma_0.3.csv")
    gamma = gamma[["image", "psnr", "ssim", "processing_time_seconds"]].rename(
        columns={"processing_time_seconds": "processing_time_ms"}
    )
    gamma["processing_time_ms"] *= 1000.0

    he = _read_csv(HE_ROOT / "metrics" / "he_per_image_metrics.csv")
    he = he[["image", "psnr", "ssim", "processing_time_ms"]]

    clahe_first = _read_csv(CLAHE_ROOT / "metrics" / "clahe_per_image_metrics.csv")
    clahe_first = clahe_first[
        (clahe_first["clip_limit"] == 8.0)
        & (clahe_first["tile_grid_size"].astype(str) == "4x4")
    ][["image", "psnr", "ssim", "processing_time_ms"]]

    clahe_optimized = _read_csv(
        CLAHE_ROOT / "extended_search" / "metrics" / "extended_per_image_metrics.csv"
    )
    clahe_optimized = clahe_optimized[
        (clahe_optimized["clip_limit"] == 30.0)
        & (clahe_optimized["tile_grid_size"].astype(str) == "2x2")
    ][["image", "psnr", "ssim", "processing_time_ms"]]

    tables = dict(zip(METHODS, [baseline, gamma, he, clahe_first, clahe_optimized]))
    for method, table in tables.items():
        if len(table) != 97 or table["image"].nunique() != 97:
            raise ValueError(f"{method} metric table does not contain exactly 97 images")
        table["image"] = table["image"].astype(str)
    return tables


def _write_delta_e_outputs(names: list[str], metric_tables: dict[str, pd.DataFrame]) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    rows: list[dict[str, object]] = []
    for image_name in names:
        paths = _saved_paths(image_name)
        ground_truth = _load_image(GAMMA_ROOT / "ground_truth" / image_name)
        for method in METHODS:
            image = _load_image(paths[method])
            if image.shape != ground_truth.shape:
                raise ValueError(f"Shape mismatch for {image_name}, method {method}")
            score = float(_delta_e_map(image, ground_truth).mean())
            table = metric_tables[method]
            record = table.loc[table["image"] == image_name]
            if len(record) != 1:
                raise ValueError(f"Missing metric row for {method}: {image_name}")
            record = record.iloc[0]
            rows.append(
                {
                    "image": image_name,
                    "method": method,
                    "delta_e": score,
                    "psnr": float(record["psnr"]),
                    "ssim": float(record["ssim"]),
                    "processing_time_ms": record["processing_time_ms"],
                }
            )

    per_image = pd.DataFrame(rows)
    per_image.to_csv(OUTPUT / "delta_e_per_image.csv", index=False)
    summary = (
        per_image.groupby("method", sort=False)["delta_e"]
        .agg(mean_delta_e="mean", median_delta_e="median", std_delta_e="std", min_delta_e="min", max_delta_e="max")
        .reindex(METHODS)
        .reset_index()
    )
    summary.to_csv(OUTPUT / "delta_e_summary.csv", index=False)

    comparison = (
        per_image.groupby("method", sort=False)
        .agg(mean_psnr=("psnr", "mean"), mean_ssim=("ssim", "mean"), mean_ciede2000=("delta_e", "mean"), mean_processing_time_ms=("processing_time_ms", "mean"))
        .reindex(METHODS)
        .reset_index()
    )
    comparison.to_csv(OUTPUT / "classical_methods_comparison.csv", index=False)
    return per_image, summary, comparison


def _bar_plot(values: pd.Series, title: str, ylabel: str, filename: str) -> None:
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.bar(SHORT_LABELS, values.to_numpy(), color="#4472C4")
    ax.set_title(title)
    ax.set_ylabel(ylabel)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(PLOTS / filename, dpi=DPI, bbox_inches="tight")
    plt.close(fig)


def _write_plots(per_image: pd.DataFrame, comparison: pd.DataFrame) -> None:
    _bar_plot(comparison["mean_psnr"], "Average PSNR Comparison", "PSNR (dB)", "average_psnr_comparison.png")
    _bar_plot(comparison["mean_ssim"], "Average SSIM Comparison", "SSIM", "average_ssim_comparison.png")
    _bar_plot(comparison["mean_ciede2000"], "Average Delta E Comparison", "Mean CIEDE2000 (lower is better)", "average_delta_e_comparison.png")
    _bar_plot(comparison["mean_processing_time_ms"], "Processing Time Comparison", "Processing time (ms)", "processing_time_comparison.png")

    fig, ax = plt.subplots(figsize=(12, 7))
    data = [per_image.loc[per_image["method"] == method, "delta_e"].to_numpy() for method in METHODS]
    ax.boxplot(data, tick_labels=SHORT_LABELS, patch_artist=True, boxprops={"facecolor": "#9DC3E6"})
    ax.set_title("Delta E Distribution")
    ax.set_ylabel("CIEDE2000 (Delta E)")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(PLOTS / "delta_e_distribution_boxplot.png", dpi=DPI, bbox_inches="tight")
    plt.close(fig)


def _write_maps(names: list[str]) -> float:
    map_records: list[tuple[str, str, np.ndarray]] = []
    for image_name in names[:5]:
        ground_truth = _load_image(GAMMA_ROOT / "ground_truth" / image_name)
        for method in METHODS:
            map_records.append((image_name, method, _delta_e_map(_load_image(_saved_paths(image_name)[method]), ground_truth)))
    vmax = max(float(delta_map.max()) for _, _, delta_map in map_records)
    norm = Normalize(vmin=0.0, vmax=vmax)
    cmap = "magma"
    for image_name, method, delta_map in map_records:
        fig, ax = plt.subplots(figsize=(8, 6))
        im = ax.imshow(delta_map, cmap=cmap, norm=norm)
        ax.set_title(f"{image_name} — {method} Delta E")
        ax.axis("off")
        colorbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        colorbar.set_label("CIEDE2000 (Delta E)")
        fig.tight_layout()
        fig.savefig(MAPS / f"{_safe_name(image_name)}__{_safe_name(method)}.png", dpi=DPI, bbox_inches="tight")
        plt.close(fig)
    return vmax


def _write_report(names: list[str], summary: pd.DataFrame, comparison: pd.DataFrame, map_vmax: float) -> None:
    def row(method: str) -> pd.Series:
        return comparison.loc[comparison["method"] == method].iloc[0]

    lines = [
        "# Classical Methods Comparison",
        "",
        "## Scope and methodology",
        "",
        "This analysis uses the same 97-image validation split recorded in `results/classical/gamma/metrics/validation_split.csv`. The eval15 test set was not used. Saved Original, Gamma, HE, and CLAHE images and existing PSNR/SSIM/processing-time CSV values were read; the enhancement algorithms were not rerun.",
        "",
        "For each method, BGR images were converted to RGB, normalized to [0, 1], transformed with `skimage.color.rgb2lab`, and compared with the ground truth using per-pixel `deltaE_ciede2000`. The image score is the mean pixel Delta E. Lower Delta E indicates smaller perceptual color difference from the reference.",
        "",
        "## Results",
        "",
        "| Method | PSNR (dB) | SSIM | CIEDE2000 | Processing time (ms) |",
        "|---|---:|---:|---:|---:|",
    ]
    for method in METHODS:
        item = row(method)
        time_value = "N/A" if pd.isna(item["mean_processing_time_ms"]) else f"{item['mean_processing_time_ms']:.5f}"
        lines.append(f"| {method} | {item['mean_psnr']:.4f} | {item['mean_ssim']:.4f} | {item['mean_ciede2000']:.4f} | {time_value} |")

    best_psnr = comparison.loc[comparison["mean_psnr"].idxmax(), "method"]
    best_ssim = comparison.loc[comparison["mean_ssim"].idxmax(), "method"]
    best_delta = comparison.loc[comparison["mean_ciede2000"].idxmin(), "method"]
    best_time = comparison.dropna(subset=["mean_processing_time_ms"]).loc[comparison.dropna(subset=["mean_processing_time_ms"])["mean_processing_time_ms"].idxmin(), "method"]
    lines += [
        "",
        f"In this validation comparison, the highest PSNR is achieved by **{best_psnr}**, the highest SSIM by **{best_ssim}**, the lowest mean CIEDE2000 by **{best_delta}**, and the lowest measured enhancement processing time by **{best_time}**.",
        "",
        "## Interpretation",
        "",
        "- The baseline is the unenhanced low-light input and provides the reference point for enhancement gains.",
        "- Gamma Correction changes intensity through a global nonlinear mapping; it can improve structural metrics while potentially changing color/lightness relationships.",
        "- Histogram Equalization and CLAHE operate on luminance-related information in LAB in the existing experiments, which can improve local visibility but may increase contrast or amplify artifacts in difficult regions.",
        "- CIEDE2000 measures perceptual color difference, whereas PSNR emphasizes pixel-wise error and SSIM emphasizes structural similarity. Therefore, the method ranking can differ across these metrics; no single metric alone describes all enhancement behavior.",
        "- Processing time values are the existing algorithm timings and exclude image I/O and metric calculation according to the prior experiments. Baseline has no enhancement processing time and is reported as N/A.",
        "",
        "## Delta E maps",
        "",
        f"Maps were generated for the first five validation images in split order: {', '.join(names[:5])}. All 25 maps use the shared color scale [0, {map_vmax:.4f}] for fair visual comparison.",
        "",
        "Delta E is a color-difference proxy, not a direct proof of noise amplification, detail loss, overexposure, or underexposure. Such claims require additional targeted measurements and visual inspection.",
        "",
        "## Limitations",
        "",
        "The comparison is restricted to this fixed validation split and the saved outputs. It does not evaluate generalization to eval15 or introduce additional perceptual/no-reference metrics.",
    ]
    (OUTPUT / "CLASSICAL_COMPARISON_REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    for directory in (OUTPUT, PLOTS, MAPS):
        directory.mkdir(parents=True, exist_ok=True)
    names = _validation_images()
    metric_tables = _load_metric_tables()
    per_image, summary, comparison = _write_delta_e_outputs(names, metric_tables)
    _write_plots(per_image, comparison)
    map_vmax = _write_maps(names)
    _write_report(names, summary, comparison, map_vmax)
    print(f"Evaluated {len(names)} validation images across {len(METHODS)} methods ({len(per_image)} rows).")
    print(comparison.to_string(index=False))
    print(f"Shared Delta E map scale: 0.0000 to {map_vmax:.4f}")
    print(f"Outputs: {OUTPUT}")


if __name__ == "__main__":
    main()
