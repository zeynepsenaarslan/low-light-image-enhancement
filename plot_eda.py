"""Create the remaining EDA figures from the existing dataset statistics."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent
DATASET = ROOT / "LOLdataset" / "our485"
OUTPUT = ROOT / "results" / "eda"
STATS_PATH = OUTPUT / "dataset_statistics.csv"
SUMMARY_PATH = OUTPUT / "summary_statistics.csv"
DPI = 300


def save_distribution(df: pd.DataFrame, feature: str, xlabel: str) -> Path:
    low = df[f"low_{feature}"]
    high = df[f"high_{feature}"]
    bins = np.linspace(min(low.min(), high.min()), max(low.max(), high.max()), 31)
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.hist(low, bins=bins, alpha=0.7, label="Low-light")
    ax.hist(high, bins=bins, alpha=0.7, label="Normal-light")
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Number of Images")
    ax.set_title(f"{feature.capitalize()} Distribution")
    ax.legend()
    fig.tight_layout()
    path = OUTPUT / f"{feature}_distribution.png"
    fig.savefig(path, dpi=DPI)
    plt.close(fig)
    return path


def load_image_pair(name: str) -> tuple[np.ndarray, np.ndarray]:
    low = cv2.imread(str(DATASET / "low" / name), cv2.IMREAD_COLOR)
    high = cv2.imread(str(DATASET / "high" / name), cv2.IMREAD_COLOR)
    if low is None or high is None:
        raise FileNotFoundError(f"Could not read matched pair: {name}")
    if low.shape != high.shape:
        raise ValueError(f"Shape mismatch for matched pair: {name}")
    return cv2.cvtColor(low, cv2.COLOR_BGR2RGB), cv2.cvtColor(high, cv2.COLOR_BGR2RGB)


def save_pair_comparison(names: list[str]) -> Path:
    fig, axes = plt.subplots(len(names), 2, figsize=(10, 3.2 * len(names)))
    for row, name in enumerate(names):
        low, high = load_image_pair(name)
        axes[row, 0].imshow(low)
        axes[row, 1].imshow(high)
        axes[row, 0].set_ylabel(name, rotation=90, labelpad=12)
        axes[row, 0].set_title("Low-light" if row == 0 else "")
        axes[row, 1].set_title("Normal-light" if row == 0 else "")
        axes[row, 0].axis("off")
        axes[row, 1].axis("off")
    fig.suptitle("Comparative View of Five Matched Image Pairs", y=0.995)
    fig.tight_layout()
    path = OUTPUT / "five_image_pairs_comparison.png"
    fig.savefig(path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    return path


def save_pair_histograms(names: list[str]) -> Path:
    fig, axes = plt.subplots(len(names), 1, figsize=(10, 3 * len(names)), sharex=True)
    for ax, name in zip(axes, names):
        low, high = load_image_pair(name)
        low_gray = cv2.cvtColor(low, cv2.COLOR_RGB2GRAY).ravel()
        high_gray = cv2.cvtColor(high, cv2.COLOR_RGB2GRAY).ravel()
        ax.hist(low_gray, bins=256, range=(0, 255), alpha=0.65, label="Low-light")
        ax.hist(high_gray, bins=256, range=(0, 255), alpha=0.65, label="Normal-light")
        ax.set_ylabel(name)
        ax.legend(loc="upper right")
    axes[-1].set_xlabel("Pixel Intensity")
    fig.suptitle("Pixel Intensity Histograms for Five Matched Pairs", y=0.995)
    fig.tight_layout()
    path = OUTPUT / "five_pair_pixel_intensity_histograms.png"
    fig.savefig(path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    return path


def write_report(df: pd.DataFrame, names: list[str], output_paths: list[Path]) -> Path:
    summary = pd.read_csv(SUMMARY_PATH, index_col=0)
    report = f"""# EDA Report

## Scope

- Dataset split: `LOLdataset/our485`
- Matched image pairs in the existing statistics CSV: **{len(df)}**
- CSV inputs were read only; no dataset image or CSV was modified.
- New figures were rendered with Matplotlib's `Agg` backend at **300 DPI**.

## Validation

- `dataset_statistics.csv` contains {len(df)} image rows and the required brightness, contrast, PSNR, and SSIM columns.
- `summary_statistics.csv` reports `count = {summary.loc['count', 'low_brightness']:.0f}` for each metric column.
- The five visual comparison pairs are: {', '.join(names)}.

## Observations

- Mean brightness: low-light **{df['low_brightness'].mean():.2f}**, normal-light **{df['high_brightness'].mean():.2f}**.
- Mean contrast (grayscale standard deviation): low-light **{df['low_contrast'].mean():.2f}**, normal-light **{df['high_contrast'].mean():.2f}**.
- Mean baseline PSNR: **{df['psnr'].mean():.2f} dB**; mean SSIM: **{df['ssim'].mean():.3f}**.

The aggregate statistics show that the low-light images are substantially darker and have lower average grayscale contrast than their normal-light counterparts. This report is limited to EDA; no enhancement method or machine-learning model was applied.

## Generated outputs

""" + "\n".join(f"- `{path.relative_to(ROOT)}`" for path in output_paths) + "\n"
    path = OUTPUT / "EDA_REPORT.md"
    path.write_text(report, encoding="utf-8")
    return path


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(STATS_PATH)
    required = {"image", "low_brightness", "high_brightness", "low_contrast", "high_contrast", "psnr", "ssim"}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"Missing required columns in {STATS_PATH}: {sorted(missing)}")
    summary = pd.read_csv(SUMMARY_PATH, index_col=0)
    if len(df) != int(summary.loc["count", "low_brightness"]):
        raise ValueError("Existing CSV files are inconsistent; refusing to overwrite them.")
    names = df["image"].head(5).tolist()
    if len(names) != 5:
        raise ValueError("At least five matched image pairs are required for EDA.")

    outputs = [
        save_distribution(df, "brightness", "Mean Pixel Intensity"),
        save_distribution(df, "contrast", "Pixel Intensity Standard Deviation"),
        save_pair_comparison(names),
        save_pair_histograms(names),
    ]
    outputs.append(write_report(df, names, outputs))
    print("EDA outputs:")
    for path in outputs:
        print(path)


if __name__ == "__main__":
    main()
