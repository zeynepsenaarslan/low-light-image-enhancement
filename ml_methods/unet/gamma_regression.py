"""Can the adaptive-gamma target be predicted per image from the LOW image alone?

Current method: adaptive_gamma(low, target) with a FIXED target = mean GT brightness of
the training set (~0.454). Hypothesis: some scenes are naturally darker / brighter, so a
per-image target regressed from low-image statistics could bring the gamma-corrected
input closer to the ground truth.

This script works ONLY on the LOL-v1 training split (<data_root>/our485); eval15 is never
read. It runs K-fold cross-validation over our485:
  * targets y = mean brightness of the GT (high) image,
  * features = statistics of the LOW image only (no GT information),
  * models: constant (train-fold mean of y = current method), linear regression, ridge,
    random forest, XGBoost (skipped with a warning if xgboost is not installed),
  * gamma-only enhancement (no network) evaluated with PSNR (and optionally SSIM)
    on out-of-fold images, plus an `oracle` target (true GT mean, analysis-only bound).

Final ridge / RF models fitted on all our485 images are saved with joblib, and
`extract_features` is importable so targets can later be predicted for eval15 without GT:

    from gamma_regression import extract_features, FEATURE_NAMES
    model = joblib.load("results/gamma_regression/rf.joblib")
    target = float(model.predict(extract_features(low_img)[None])[0])

Usage:
    python gamma_regression.py --data_root <root> --out results/gamma_regression --ssim
"""
import argparse
import csv
import json
import os
import sys
import time

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else os.getcwd()
sys.path.insert(0, _HERE)
from data import adaptive_gamma, list_pairs, load_rgb, mean_brightness  # noqa: E402
from metrics import psnr, ssim  # noqa: E402

# ---------------------------------------------------------------- verdict thresholds
MIN_R2 = 0.10                 # best learned model's out-of-fold R^2 must reach this
MIN_ORACLE_DPSNR = 0.30       # oracle mean PSNR gain over constant target (dB)

# predicted targets are clipped to this range before gamma (an unregularised model can
# predict <= 0 or >= 1, where log(target) is undefined); regression metrics use raw values
TARGET_CLIP = (0.05, 0.95)

# ---------------------------------------------------------------- feature settings
EPS = 1e-6
LOG_OFFSET = 1e-3             # luminance histogram is built on log10(Y + LOG_OFFSET)
HIST_BINS = 16
HIST_RANGE = (np.log10(LOG_OFFSET), 0.0)   # [-3, 0] covers Y in [0, 1]
PERCENTILES = (1, 5, 25, 75, 95, 99, 99.9)

FEATURE_NAMES = (
    ["lum_mean", "lum_median", "lum_std"]
    + [f"lum_p{str(p).replace('.', '_')}" for p in PERCENTILES]
    + [f"loghist_{i:02d}" for i in range(HIST_BINS)]
    + ["r_mean", "g_mean", "b_mean", "ratio_r_g", "ratio_b_g",
       "frac_gt_0_2", "frac_gt_0_5", "log_lum_mean"]
)


def _has_xgboost():
    try:
        import xgboost  # noqa: F401
        return True
    except ImportError:
        print("WARNING: xgboost not installed -> 'xgb' model skipped (pip install xgboost)")
        return False


LEARNED_MODELS = ("linear", "ridge", "rf") + (("xgb",) if _has_xgboost() else ())
MODEL_NAMES = ("constant",) + LEARNED_MODELS
TARGET_NAMES = MODEL_NAMES + ("oracle",)


def luminance(img):
    """Rec.601 luma Y of an HxWx3 RGB image in [0, 1]."""
    return 0.299 * img[..., 0] + 0.587 * img[..., 1] + 0.114 * img[..., 2]


def extract_features(low):
    """Feature vector (float64, len(FEATURE_NAMES)) computed from the LOW image ONLY.

    `low` is an HxWx3 float array in [0, 1]. No ground-truth information is used.
    """
    low = np.asarray(low, dtype=np.float64)
    y = luminance(low).ravel()
    feats = [y.mean(), np.median(y), y.std()]
    feats += list(np.percentile(y, PERCENTILES))
    # Very dark images: most values < 0.1, so a log-scale histogram spreads them out.
    hist, _ = np.histogram(np.log10(y + LOG_OFFSET), bins=HIST_BINS, range=HIST_RANGE)
    feats += list(hist / max(hist.sum(), 1))
    r, g, b = (float(low[..., c].mean()) for c in range(3))
    feats += [r, g, b, r / (g + EPS), b / (g + EPS)]
    feats += [float(np.mean(y > 0.2)), float(np.mean(y > 0.5))]
    feats += [float(np.log(y.mean() + EPS))]
    out = np.asarray(feats, dtype=np.float64)
    assert out.shape[0] == len(FEATURE_NAMES)
    return out


def make_models(seed):
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.linear_model import LinearRegression, RidgeCV
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    models = {
        # plain least squares (no regularisation) - most basic baseline
        "linear": make_pipeline(StandardScaler(), LinearRegression()),
        # L2-regularised; alpha chosen by internal (efficient LOO) CV on the train folds
        "ridge": make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-3, 3, 13))),
        # shallow-ish trees + min leaf size to limit overfitting on ~400 samples
        "rf": RandomForestRegressor(n_estimators=300, max_depth=6, min_samples_leaf=5,
                                    random_state=seed, n_jobs=-1),
    }
    if "xgb" in LEARNED_MODELS:
        from xgboost import XGBRegressor
        # conservative settings for a small dataset: small lr, shallow trees, subsampling,
        # L2 penalty; not tuned (fixed a priori)
        models["xgb"] = XGBRegressor(n_estimators=300, learning_rate=0.05, max_depth=3,
                                     subsample=0.8, colsample_bytree=0.8, min_child_weight=5,
                                     reg_lambda=1.0, random_state=seed, n_jobs=-1)
    return models


def regression_metrics(y, p):
    from sklearn.metrics import r2_score
    err = p - y
    return {"mae": float(np.mean(np.abs(err))),
            "rmse": float(np.sqrt(np.mean(err ** 2))),
            "r2": float(r2_score(y, p))}


def gamma_eval(low, high, target, do_ssim):
    enh, gamma = adaptive_gamma(low, target)
    enh = enh.astype(np.float64)
    high = high.astype(np.float64)
    out = {"psnr": float(psnr(enh, high)), "gamma": gamma}
    if do_ssim:
        out["ssim"] = float(ssim(enh, high))
    return out


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data_root", required=True, help="LOL root containing our485/")
    ap.add_argument("--out", default="results/gamma_regression")
    ap.add_argument("--ssim", action="store_true", help="also compute SSIM (slow)")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max_images", type=int, default=None, help="use first N pairs (testing)")
    ap.add_argument("--show", action="store_true", help="plt.show() the scatter figure")
    return ap.parse_args()


def main():
    args = parse_args()
    from sklearn.model_selection import KFold
    import joblib

    os.makedirs(args.out, exist_ok=True)
    pairs = list_pairs(os.path.join(args.data_root, "our485"))   # eval15 never touched
    if args.max_images:
        pairs = pairs[:args.max_images]
    n = len(pairs)
    if n < args.folds:
        raise ValueError(f"Need at least {args.folds} images, found {n}")
    names = [os.path.basename(l) for l, _ in pairs]
    print(f"our485 pairs: {n}  | folds: {args.folds}  | seed: {args.seed}  | SSIM: {args.ssim}")

    # ------------------------------------------------------------ load + features
    t0 = time.time()
    lows, highs, X, y = [], [], [], []
    for lp, hp in pairs:
        low, high = load_rgb(lp), load_rgb(hp)
        lows.append(low)
        highs.append(high)
        X.append(extract_features(low))          # LOW image only
        y.append(mean_brightness(high))          # GT mean = regression target
    X, y = np.stack(X), np.asarray(y)
    print(f"Loaded + features in {time.time() - t0:.1f}s  | X shape {X.shape}")
    print(f"GT mean brightness y: mean {y.mean():.4f}  std {y.std():.4f}  "
          f"min {y.min():.4f}  max {y.max():.4f}")

    # ------------------------------------------------------------ K-fold OOF predictions
    kf = KFold(n_splits=args.folds, shuffle=True, random_state=args.seed)
    oof = {m: np.zeros(n) for m in MODEL_NAMES}
    fold_r2 = {m: [] for m in MODEL_NAMES}
    from sklearn.metrics import r2_score
    for k, (tr, te) in enumerate(kf.split(X)):
        oof["constant"][te] = y[tr].mean()       # train-fold mean only (current method)
        for name, model in make_models(args.seed).items():
            model.fit(X[tr], y[tr])
            oof[name][te] = model.predict(X[te])
        for m in MODEL_NAMES:
            fold_r2[m].append(float(r2_score(y[te], oof[m][te])))

    print("\n=== Target regression (out-of-fold) ===")
    print(f"{'model':<10}{'MAE':>9}{'RMSE':>9}{'R2':>11}   per-fold R2 mean +- std")
    reg = {}
    for m in MODEL_NAMES:
        r = regression_metrics(y, oof[m])
        r["fold_r2_mean"] = float(np.mean(fold_r2[m]))
        r["fold_r2_std"] = float(np.std(fold_r2[m]))
        r["fold_r2"] = fold_r2[m]
        reg[m] = r
        print(f"{m:<10}{r['mae']:>9.4f}{r['rmse']:>9.4f}{r['r2']:>11.4f}   "
              f"{r['fold_r2_mean']:+.4f} +- {r['fold_r2_std']:.4f}")

    # ------------------------------------------------------------ gamma-only enhancement
    t0 = time.time()
    targets = {m: np.clip(oof[m], *TARGET_CLIP) for m in MODEL_NAMES}
    for m in LEARNED_MODELS:
        n_clip = int(np.sum((oof[m] < TARGET_CLIP[0]) | (oof[m] > TARGET_CLIP[1])))
        if n_clip:
            print(f"note: {m}: {n_clip} predicted targets outside {TARGET_CLIP} were clipped")
    targets["oracle"] = y   # oracle uses GT -> analysis-only upper bound
    res = {t: {"psnr": np.zeros(n), "ssim": np.zeros(n), "gamma": np.zeros(n)}
           for t in TARGET_NAMES}
    for i in range(n):
        for t in TARGET_NAMES:
            e = gamma_eval(lows[i], highs[i], float(targets[t][i]), args.ssim)
            res[t]["psnr"][i] = e["psnr"]
            res[t]["gamma"][i] = e["gamma"]
            if args.ssim:
                res[t]["ssim"][i] = e["ssim"]
    print(f"\n=== Gamma-only enhancement on out-of-fold images ({time.time() - t0:.1f}s) ===")
    print("(oracle = true GT mean of each image: uses GT, analysis-only upper bound)")
    hdr = f"{'target':<10}{'PSNR':>9}" + (f"{'SSIM':>9}" if args.ssim else "")
    hdr += f"{'#better':>10}{'dPSNR mean':>12}{'dPSNR med':>11}"
    print(hdr)
    enh = {}
    base = res["constant"]["psnr"]
    for t in TARGET_NAMES:
        p = res[t]["psnr"]
        row = {"psnr_mean": float(p.mean()), "gamma_mean": float(res[t]["gamma"].mean())}
        line = f"{t:<10}{p.mean():>9.3f}"
        if args.ssim:
            row["ssim_mean"] = float(res[t]["ssim"].mean())
            line += f"{row['ssim_mean']:>9.4f}"
        if t != "constant":
            d = p - base
            row.update(n_improved=int(np.sum(d > 0)), dpsnr_mean=float(d.mean()),
                       dpsnr_median=float(np.median(d)))
            line += f"{row['n_improved']:>6}/{n:<3}{d.mean():>+12.3f}{np.median(d):>+11.3f}"
        else:
            line += f"{'-':>10}{'-':>12}{'-':>11}"
        enh[t] = row
        print(line)

    # ------------------------------------------------------------ final models on all data
    final = make_models(args.seed)
    for name, model in final.items():
        model.fit(X, y)
        joblib.dump(model, os.path.join(args.out, f"{name}.joblib"))

    importances = {}
    for m in ("rf", "xgb"):
        if m not in final:
            continue
        imp = final[m].feature_importances_
        order = np.argsort(imp)[::-1][:10]
        importances[m] = [(FEATURE_NAMES[j], float(imp[j])) for j in order]
        print(f"\n=== {m.upper()} feature importances (top 10, model fit on all images) ===")
        for f, v in importances[m]:
            print(f"  {f:<16}{v:.4f}")
    rf_top = importances["rf"]

    ridge_cv = final["ridge"][-1]
    coef = ridge_cv.coef_
    order = np.argsort(np.abs(coef))[::-1][:10]
    ridge_top = [(FEATURE_NAMES[j], float(coef[j])) for j in order]
    print(f"\n=== Ridge standardized coefficients (top 10 by |coef|, alpha={ridge_cv.alpha_:g}) ===")
    for f, v in ridge_top:
        print(f"  {f:<16}{v:+.5f}")

    # ------------------------------------------------------------ verdict
    best = max(LEARNED_MODELS, key=lambda m: reg[m]["r2"])
    best_r2 = reg[best]["r2"]
    oracle_gain = enh["oracle"]["dpsnr_mean"]
    promising = best_r2 >= MIN_R2 and oracle_gain >= MIN_ORACLE_DPSNR
    reasons = []
    if best_r2 < MIN_R2:
        reasons.append(f"best R2 {best_r2:.3f} < {MIN_R2}")
    if oracle_gain < MIN_ORACLE_DPSNR:
        reasons.append(f"oracle dPSNR {oracle_gain:+.3f} dB < {MIN_ORACLE_DPSNR} dB")
    verdict = ("promising - train U-Net with learned target" if promising
               else "not promising (" + "; ".join(reasons) + ")")
    print("\n=== Verdict ===")
    print(f"best model: {best} (OOF R2 {best_r2:.4f}, dPSNR vs constant "
          f"{enh[best]['dpsnr_mean']:+.3f} dB)  | oracle dPSNR {oracle_gain:+.3f} dB")
    if promising and enh[best]["dpsnr_mean"] <= 0:
        print("note: learned target does not beat the constant in gamma-only PSNR yet.")
    print(f"VERDICT: {verdict}")

    # ------------------------------------------------------------ save outputs
    csv_path = os.path.join(args.out, "oof_predictions.csv")
    cols = ["image", "y_true"] + [f"pred_{m}" for m in MODEL_NAMES]
    cols += [f"psnr_{t}" for t in TARGET_NAMES]
    if args.ssim:
        cols += [f"ssim_{t}" for t in TARGET_NAMES]
    cols += [f"gamma_{t}" for t in TARGET_NAMES]
    with open(csv_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(cols)
        for i in range(n):
            row = [names[i], f"{y[i]:.6f}"] + [f"{oof[m][i]:.6f}" for m in MODEL_NAMES]
            row += [f"{res[t]['psnr'][i]:.4f}" for t in TARGET_NAMES]
            if args.ssim:
                row += [f"{res[t]['ssim'][i]:.5f}" for t in TARGET_NAMES]
            row += [f"{res[t]['gamma'][i]:.5f}" for t in TARGET_NAMES]
            w.writerow(row)

    summary = {
        "n_images": n, "folds": args.folds, "seed": args.seed, "ssim": args.ssim,
        "features": FEATURE_NAMES, "luminance": "Rec.601 Y",
        "y_stats": {"mean": float(y.mean()), "std": float(y.std()),
                    "min": float(y.min()), "max": float(y.max())},
        "regression": reg, "enhancement": enh,
        "models": list(MODEL_NAMES),
        "rf_top10_importance": rf_top, "ridge_top10_std_coef": ridge_top,
        "top10_importance": importances,
        "ridge_alpha": float(ridge_cv.alpha_),
        "thresholds": {"min_r2": MIN_R2, "min_oracle_dpsnr": MIN_ORACLE_DPSNR},
        "best_model": best, "promising": bool(promising), "verdict": verdict,
    }
    with open(os.path.join(args.out, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    import matplotlib
    if not args.show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, len(MODEL_NAMES), figsize=(4.3 * len(MODEL_NAMES), 4.3),
                             sharex=True, sharey=True)
    lo, hi = float(min(y.min(), min(oof[m].min() for m in MODEL_NAMES))), \
        float(max(y.max(), max(oof[m].max() for m in MODEL_NAMES)))
    pad = 0.02
    for ax, m in zip(axes, MODEL_NAMES):
        ax.scatter(y, oof[m], s=10, alpha=0.6)
        ax.plot([lo - pad, hi + pad], [lo - pad, hi + pad], "k--", lw=1)
        ax.set_title(f"{m}: R2={reg[m]['r2']:.3f}, MAE={reg[m]['mae']:.4f}")
        ax.set_xlabel("true GT mean brightness")
        ax.set_xlim(lo - pad, hi + pad)
        ax.set_ylim(lo - pad, hi + pad)
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("predicted target (out-of-fold)")
    fig.tight_layout()
    fig.savefig(os.path.join(args.out, "scatter.png"), dpi=120)
    if args.show:
        plt.show()
    plt.close(fig)

    print(f"\nSaved to {os.path.abspath(args.out)}: oof_predictions.csv, summary.json, "
          f"scatter.png, " + ", ".join(f"{m}.joblib" for m in LEARNED_MODELS))


if __name__ == "__main__":
    main()
