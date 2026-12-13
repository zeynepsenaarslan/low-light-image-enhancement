"""Aggregate traditional ML and classical validation results without test data."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from .common import DPI, OUTPUT, load_pairs, load_split


def _markdown_table(frame: pd.DataFrame) -> str:
    columns = [str(column) for column in frame.columns]
    lines = ["| " + " | ".join(columns) + " |", "| " + " | ".join("---" for _ in columns) + " |"]
    for _, row in frame.iterrows():
        values = [str(row[column]) if pd.notna(row[column]) else "" for column in frame.columns]
        lines.append("| " + " | ".join(values) + " |")
    return "\n".join(lines)


def _summary_files() -> list[Path]:
    paths = [OUTPUT / "classical_baselines_summary.csv", OUTPUT / "adaptive_gamma_comparison.csv"]
    paths += [OUTPUT / name / "metrics" / "summary.csv" for name in ["linear_regression", "random_forest_regression"]]
    paths += [OUTPUT / f"polynomial_regression_degree_{degree}" / "metrics" / "summary.csv" for degree in (2, 3)]
    return paths


def run() -> pd.DataFrame:
    _, validation_names = load_split()
    summary_parts = []
    for path in _summary_files():
        if path.exists():
            part = pd.read_csv(path)
            if "model" not in part.columns and "method" in part.columns:
                part["model"] = part["method"]
            summary_parts.append(part)
    comparison = pd.concat(summary_parts, ignore_index=True)
    if "model" in comparison.columns and "method" in comparison.columns:
        comparison["model"] = comparison["model"].fillna(comparison["method"])
    comparison["validation_images"] = len(validation_names)
    comparison.to_csv(OUTPUT / "final_comparison_metrics.csv", index=False)
    plots = OUTPUT / "final_comparison" / "plots"
    plots.mkdir(parents=True, exist_ok=True)
    labels = comparison["model"].tolist() if "model" in comparison else comparison["method"].tolist()
    x = range(len(comparison))
    for column, title, ylabel, filename in [
        ("mean_psnr", "Average PSNR Comparison on ML Validation", "PSNR (dB)", "psnr_comparison.png"),
        ("mean_ssim", "Average SSIM Comparison on ML Validation", "SSIM", "ssim_comparison.png"),
        ("mean_ciede2000", "Average CIEDE2000 Comparison on ML Validation", "CIEDE2000 (lower is better)", "ciede2000_comparison.png"),
        ("mean_processing_time_ms", "CPU Processing Time Comparison", "Processing time (ms/image)", "processing_time_comparison.png"),
    ]:
        fig, ax = plt.subplots(figsize=(max(10, len(comparison) * 1.25), 6))
        ax.bar(x, comparison[column], color="#4472C4")
        ax.set_title(title)
        ax.set_ylabel(ylabel)
        ax.set_xticks(list(x), labels, rotation=45, ha="right")
        ax.grid(axis="y", alpha=0.25)
        fig.tight_layout()
        fig.savefig(plots / filename, dpi=DPI)
        plt.close(fig)

    report = [
        "# Traditional Machine-Learning Comparison",
        "",
        f"All traditional ML and classical baseline results below use the shared `our485` split with {450} training and {len(validation_names)} validation images. The `eval15` test set was not read or used for training, selection, or reporting.",
        "",
        "The pixel-regression models use normalized RGB values and a Gaussian local-brightness feature. Training pixels are sampled deterministically to control RAM. Adaptive Gamma labels are generated from the new training images only by selecting the gamma with the highest training-pair PSNR; validation labels are used only for post-hoc analysis.",
        "",
        "## Results",
        "",
        _markdown_table(comparison),
        "",
        "## Interpretation protocol",
        "",
        "PSNR, SSIM, and CIEDE2000 are computed on full-resolution BGR uint8 outputs through the shared project metric functions. MAE, MSE, RMSE, and R² are reported separately for pixel regression or Gamma-label regression. Processing time contains feature extraction, model inference, and enhancement transformation, but excludes image I/O and metric calculation. All timings are CPU timings from this environment and should not be treated as GPU-equivalent.",
        "",
        "No claim about noise, detail loss, or color distortion is treated as a measurement unless supported by the saved quantitative proxies and visual inspection. The deep-learning branch contains code and README-level eval15 summaries, but no raw checkpoints/per-image outputs in the branch; therefore those values are not merged into this validation table.",
    ]
    (OUTPUT / "TRADITIONAL_ML_REPORT.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    return comparison


if __name__ == "__main__":
    run()
