"""Evaluate the fixed Gamma Correction setting on the LOL eval15 test split."""

from __future__ import annotations

import time
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from skimage.color import deltaE_ciede2000, rgb2lab
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

from gamma import gamma_correct


ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "LOLdataset" / "eval15"
OUTPUT = ROOT / "results" / "classical" / "gamma" / "test"
ORIGINAL = OUTPUT / "original"
ENHANCED = OUTPUT / "enhanced"
GROUND_TRUTH = OUTPUT / "ground_truth"
COMPARISONS = OUTPUT / "comparisons"
METRICS = OUTPUT / "metrics"
PLOTS = OUTPUT / "plots"
GAMMA = 0.3
DPI = 300


def make_directories() -> None:
    for directory in (ORIGINAL, ENHANCED, GROUND_TRUTH, COMPARISONS, METRICS, PLOTS):
        directory.mkdir(parents=True, exist_ok=True)


def matched_names() -> list[str]:
    low = {path.name for path in (DATASET / "low").glob("*.png")}
    high = {path.name for path in (DATASET / "high").glob("*.png")}
    names = sorted(low & high, key=lambda value: int(Path(value).stem))
    if len(names) != 15:
        raise ValueError(f"Expected 15 eval15 pairs, found {len(names)}")
    return names


def read_pairs(names: list[str]) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    pairs: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for name in names:
        low = cv2.imread(str(DATASET / "low" / name), cv2.IMREAD_COLOR)
        high = cv2.imread(str(DATASET / "high" / name), cv2.IMREAD_COLOR)
        if low is None or high is None:
            raise FileNotFoundError(name)
        if low.shape != high.shape:
            raise ValueError(f"Shape mismatch: {name}")
        pairs[name] = (low, high)
    return pairs


def ciede2000_score(image_bgr: np.ndarray, ground_truth_bgr: np.ndarray) -> float:
    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    truth_rgb = cv2.cvtColor(ground_truth_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    image_lab = rgb2lab(image_rgb)
    truth_lab = rgb2lab(truth_rgb)
    return float(deltaE_ciede2000(image_lab, truth_lab).mean())


def save_comparison(
    name: str,
    low: np.ndarray,
    enhanced: np.ndarray,
    high: np.ndarray,
    psnr: float,
    ssim: float,
    delta_e: float,
) -> None:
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
    fig.suptitle(
        f"{name} | Gamma=0.3 | PSNR={psnr:.2f} dB | SSIM={ssim:.4f} | CIEDE2000={delta_e:.2f}"
    )
    fig.tight_layout()
    fig.savefig(COMPARISONS / name, dpi=DPI, bbox_inches="tight")
    plt.close(fig)


def evaluate(names: list[str], pairs: dict[str, tuple[np.ndarray, np.ndarray]]) -> pd.DataFrame:
    rows: list[dict[str, float | str]] = []
    for name in names:
        low, high = pairs[name]
        start = time.perf_counter()
        enhanced = gamma_correct(low, GAMMA)
        processing_time_ms = (time.perf_counter() - start) * 1000.0

        psnr = float(peak_signal_noise_ratio(high, enhanced, data_range=255))
        ssim = float(structural_similarity(high, enhanced, channel_axis=2, data_range=255))
        delta_e = ciede2000_score(enhanced, high)

        cv2.imwrite(str(ORIGINAL / name), low)
        cv2.imwrite(str(ENHANCED / name), enhanced)
        cv2.imwrite(str(GROUND_TRUTH / name), high)
        save_comparison(name, low, enhanced, high, psnr, ssim, delta_e)
        rows.append(
            {
                "image": name,
                "gamma": GAMMA,
                "psnr": psnr,
                "ssim": ssim,
                "ciede2000": delta_e,
                "processing_time_ms": processing_time_ms,
            }
        )
    return pd.DataFrame(rows)


def save_summary(details: pd.DataFrame) -> pd.DataFrame:
    summary = pd.DataFrame(
        [
            {
                "dataset": "eval15",
                "image_count": len(details),
                "gamma": GAMMA,
                "mean_psnr": details["psnr"].mean(),
                "mean_ssim": details["ssim"].mean(),
                "mean_ciede2000": details["ciede2000"].mean(),
                "mean_processing_time_ms": details["processing_time_ms"].mean(),
            }
        ]
    )
    details.to_csv(METRICS / "per_image_metrics.csv", index=False)
    summary.to_csv(METRICS / "summary.csv", index=False)
    return summary


def save_plots(details: pd.DataFrame) -> None:
    specs = [
        ("psnr", "PSNR Across eval15 Images", "PSNR (dB)", "psnr.png"),
        ("ssim", "SSIM Across eval15 Images", "SSIM", "ssim.png"),
        ("ciede2000", "CIEDE2000 Across eval15 Images", "CIEDE2000 (lower is better)", "ciede2000.png"),
        ("processing_time_ms", "Gamma Processing Time Across eval15 Images", "Processing time (ms)", "processing_time.png"),
    ]
    for column, title, ylabel, filename in specs:
        fig, ax = plt.subplots(figsize=(11, 6))
        ax.bar(details["image"], details[column], color="#4472C4")
        ax.set_title(title)
        ax.set_xlabel("Image")
        ax.set_ylabel(ylabel)
        ax.tick_params(axis="x", rotation=45)
        ax.grid(axis="y", alpha=0.25)
        fig.tight_layout()
        fig.savefig(PLOTS / filename, dpi=DPI, bbox_inches="tight")
        plt.close(fig)


def write_report(summary: pd.DataFrame) -> None:
    result = summary.iloc[0]
    report = f"""# Gamma Correction eval15 Test Report

## Scope

- Dataset: `LOLdataset/eval15`
- Test pairs: **{int(result['image_count'])}**
- Fixed parameter: **gamma = 0.3**
- The existing Gamma Correction implementation was reused without modification.
- No validation split, parameter optimization, training, or evaluation-set tuning was performed.
- Existing validation outputs were not changed.

## Metrics

| Metric | Mean |
|---|---:|
| PSNR (dB) | {result['mean_psnr']:.4f} |
| SSIM | {result['mean_ssim']:.4f} |
| CIEDE2000 | {result['mean_ciede2000']:.4f} |
| Processing time (ms/image) | {result['mean_processing_time_ms']:.5f} |

Processing time contains only the Gamma Correction transformation. Image reading/writing and metric calculations are outside the timed region. CIEDE2000 was calculated after BGR-to-RGB conversion, normalization to [0, 1], RGB-to-CIELAB conversion, and per-pixel comparison with the ground truth.

Clean images are stored separately from annotated three-way comparisons. All saved clean images preserve their original dimensions.
"""
    (OUTPUT / "GAMMA_TEST_REPORT.md").write_text(report, encoding="utf-8")


def main() -> None:
    make_directories()
    names = matched_names()
    pairs = read_pairs(names)
    details = evaluate(names, pairs)
    summary = save_summary(details)
    save_plots(details)
    write_report(summary)
    print(f"Evaluated {len(details)} eval15 image pairs with gamma={GAMMA}.")
    print(summary.to_string(index=False))
    print(f"Outputs saved to: {OUTPUT}")


if __name__ == "__main__":
    main()
