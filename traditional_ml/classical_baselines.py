"""Re-evaluate classical baselines on the ML branch's 450/35 validation split."""

from __future__ import annotations

import pandas as pd

from .common import (
    OUTPUT, apply_clahe, apply_gamma_float, apply_he, load_pairs, load_split,
    save_distributions, save_error_analysis, save_model_outputs, save_pixel_histogram,
)


def run() -> pd.DataFrame:
    _, validation_names = load_split()
    validation_pairs = load_pairs(validation_names)
    specs = {
        "gamma_0_3": (lambda image: apply_gamma_float(image, 0.3), "Gamma Correction (0.3)"),
        "histogram_equalization": (apply_he, "Histogram Equalization"),
        "clahe_30_2": (lambda image: apply_clahe(image, 30.0, (2, 2)), "CLAHE (30.0, 2x2)"),
    }
    summaries = []
    for name, (transform, label) in specs.items():
        details = save_model_outputs(f"classical_baselines/{name}", validation_names, validation_pairs, transform, label)
        save_distributions(f"classical_baselines/{name}", details)
        save_pixel_histogram(f"classical_baselines/{name}", validation_pairs, details)
        save_error_analysis(f"classical_baselines/{name}", details, validation_pairs)
        summaries.append({
            "method": label, "mean_psnr": details.psnr.mean(), "mean_ssim": details.ssim.mean(),
            "mean_ciede2000": details.ciede2000.mean(), "mean_processing_time_ms": details.processing_time_ms.mean(),
        })
    summary = pd.DataFrame(summaries)
    summary.to_csv(OUTPUT / "classical_baselines_summary.csv", index=False)
    return summary


if __name__ == "__main__":
    run()
