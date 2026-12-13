"""Run the CPU traditional-ML experiments on the shared 450/35 split."""

from __future__ import annotations

from . import adaptive_gamma, classical_baselines, final_comparison, linear_regression, polynomial_regression, random_forest_regression
from .common import OUTPUT, load_split


def main() -> None:
    train, validation = load_split()
    print(f"Shared split verified: train={len(train)}, validation={len(validation)}, test=eval15 (not used)")
    print("[1/5] Classical baselines on ML validation split")
    classical_baselines.run()
    print("[2/5] Linear Regression")
    linear_regression.run()
    print("[3/5] Polynomial Regression degrees 2 and 3")
    polynomial_regression.run()
    print("[4/5] Random Forest Regression")
    random_forest_regression.run()
    print("[5/5] ML-based Adaptive Gamma Regression models")
    adaptive_gamma.run()
    final_comparison.run()
    print(f"All traditional ML results saved to {OUTPUT}")


if __name__ == "__main__":
    main()
