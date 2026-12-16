"""Learned per-image gamma target (Deney 3).

A Random Forest predicts the mean brightness the enhanced image should have (= mean of the
GT/high image) from features of the LOW image only. That prediction replaces the fixed
target (train GT mean) of adaptive gamma.

Leakage rules:
  * The RF is fit ONLY on the U-Net training split (450 images). Validation and test GT are
    never used to fit it.
  * Training images get OUT-OF-FOLD targets (5-fold cross-fitting): each training image's
    target comes from an RF that did not see that image. Otherwise the RF would give its own
    training images unrealistically good targets and the U-Net would be trained on targets it
    will never get at test time.
  * Validation / test images get targets from the RF fit on all 450 training images,
    computed from their low image only.

Features and RF settings are identical to gamma_regression.py (the feasibility study).
"""
import os

import numpy as np

from data import load_rgb, mean_brightness
from gamma_regression import TARGET_CLIP, extract_features

RF_PARAMS = dict(n_estimators=300, max_depth=6, min_samples_leaf=5, n_jobs=-1)


def make_rf(seed=42):
    from sklearn.ensemble import RandomForestRegressor
    return RandomForestRegressor(random_state=seed, **RF_PARAMS)


def _name(pair):
    return os.path.basename(pair[0])


def low_features(pairs):
    return np.stack([extract_features(load_rgb(l)) for l, _ in pairs])


def gt_brightness(pairs):
    return np.array([mean_brightness(load_rgb(h)) for _, h in pairs])


def clip_target(t):
    return float(np.clip(t, *TARGET_CLIP))


def fit_rf_targets(train_pairs, n_folds=5, seed=42):
    """Fit the RF on the training split.

    Returns (train_targets, rf, info):
      train_targets: {image name: out-of-fold predicted target (clipped)}
      rf:            RF fit on ALL training images (use it for val/test)
      info:          dict with out-of-fold R2 / MAE (for logging)
    """
    from sklearn.metrics import mean_absolute_error, r2_score
    from sklearn.model_selection import KFold

    X = low_features(train_pairs)
    y = gt_brightness(train_pairs)
    oof = np.zeros(len(y))
    for tr, te in KFold(n_splits=n_folds, shuffle=True, random_state=seed).split(X):
        oof[te] = make_rf(seed).fit(X[tr], y[tr]).predict(X[te])
    rf = make_rf(seed).fit(X, y)
    targets = {_name(p): clip_target(t) for p, t in zip(train_pairs, oof)}
    info = {"oof_r2": float(r2_score(y, oof)), "oof_mae": float(mean_absolute_error(y, oof)),
            "n_train": len(y), "n_folds": n_folds}
    return targets, rf, info


def predict_targets(rf, pairs):
    """{image name: predicted target} from the LOW images only (no GT is read)."""
    pred = rf.predict(low_features(pairs))
    return {_name(p): clip_target(t) for p, t in zip(pairs, pred)}
