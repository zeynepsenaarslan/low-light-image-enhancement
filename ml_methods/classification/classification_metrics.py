"""Confusion matrix, accuracy, precision, recall and F1 for low-light enhancement outputs.

Enhancement is an image-to-image regression task, so it has no class labels of its own.
Here every pixel is turned into a brightness class and the output is compared with the GT:

    true class      = brightness class of the GT pixel
    predicted class = brightness class of the same pixel in the model output

Classes: 0 dark, 1 medium, 2 bright. The two thresholds are the 1/3 and 2/3 quantiles of the
brightness of all TRAINING GT pixels (450 images), so no test image is used to choose them.
Brightness = 8-bit luma (ITU-R 601, PIL "L").

Precision / recall / F1 are macro averages (each class counts equally). Pixels of all test
images are pooled into one matrix. The metrics only say whether the brightness LEVEL is right;
they do not measure colour, noise or detail, so PSNR / SSIM / CIEDE2000 stay the main metrics.

No network is run: the enhanced images already saved by the evaluate.py scripts are read.
"""
import csv
import os
import random

import cv2
import numpy as np
from PIL import Image
from skimage.color import deltaE_ciede2000, rgb2lab
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

CLASSES = ["Karanlık", "Orta", "Parlak"]


def load_rgb8(path):
    return np.array(Image.open(path).convert("RGB"))


def luma(rgb8):
    return np.array(Image.fromarray(rgb8).convert("L"))


def train_names(data_root, val_count=35, seed=42):
    """Same 450 training images as data.train_val_split (seed 42)."""
    names = sorted(os.listdir(os.path.join(data_root, "our485", "high")))
    names = [n for n in names if n.lower().endswith((".png", ".jpg", ".jpeg", ".bmp"))]
    idx = list(range(len(names)))
    random.Random(seed).shuffle(idx)
    return [names[i] for i in sorted(idx[val_count:])]


def brightness_thresholds(data_root, val_count=35, seed=42):
    """(t1, t2): 1/3 and 2/3 quantiles of the training GT luma."""
    hist = np.zeros(256, dtype=np.int64)
    for n in train_names(data_root, val_count, seed):
        y = luma(load_rgb8(os.path.join(data_root, "our485", "high", n)))
        hist += np.bincount(y.ravel(), minlength=256)
    cdf = np.cumsum(hist) / hist.sum()
    return tuple(int(np.searchsorted(cdf, q)) for q in (1 / 3, 2 / 3))


def to_class(y, thresholds):
    """0 if y <= t1, 1 if t1 < y <= t2, 2 if y > t2."""
    return np.digitize(y, thresholds, right=True)


def confusion(true, pred, k=3):
    """Rows = true (GT) class, columns = predicted (model output) class."""
    return np.bincount(k * true.ravel() + pred.ravel(), minlength=k * k).reshape(k, k)


def scores(cm):
    """Accuracy and per-class precision / recall / F1 (0 where a class is never predicted)."""
    cm = cm.astype(float)
    tp = np.diag(cm)
    div = lambda a, b: np.divide(a, b, out=np.zeros_like(a), where=b > 0)
    p, r = div(tp, cm.sum(0)), div(tp, cm.sum(1))
    return tp.sum() / cm.sum(), p, r, div(2 * p * r, p + r)


# ---- classical methods, same definitions as classical_methods/ in the repository
def _on_l_channel(rgb8, fn):
    lab = cv2.cvtColor(cv2.cvtColor(rgb8, cv2.COLOR_RGB2BGR), cv2.COLOR_BGR2LAB)
    lab[:, :, 0] = fn(lab[:, :, 0])
    return cv2.cvtColor(cv2.cvtColor(lab, cv2.COLOR_LAB2BGR), cv2.COLOR_BGR2RGB)


CLASSICAL = {
    "Girdi (işlenmemiş)": lambda x: x,
    "Gamma (0.3)": lambda x: np.clip((x.astype(np.float32) / 255) ** 0.3 * 255, 0, 255).round().astype(np.uint8),
    "HE": lambda x: _on_l_channel(x, cv2.equalizeHist),
    "CLAHE (30, 2x2)": lambda x: _on_l_channel(
        x, cv2.createCLAHE(clipLimit=30.0, tileGridSize=(2, 2)).apply),
}


def evaluate_all(data_root, model_dirs, out_dir, val_count=35):
    """model_dirs: {method name: folder with the enhanced eval15 images}.

    Returns (rows, matrices, thresholds) and writes the CSV files to out_dir.
    """
    os.makedirs(out_dir, exist_ok=True)
    low_dir, gt_dir = (os.path.join(data_root, "eval15", d) for d in ("low", "high"))
    names = sorted(n for n in os.listdir(gt_dir) if n.lower().endswith(".png"))
    th = brightness_thresholds(data_root, val_count)

    sources = {m: (lambda n, f=f: f(load_rgb8(os.path.join(low_dir, n)))) for m, f in CLASSICAL.items()}
    for m, d in model_dirs.items():
        missing = [n for n in names if not os.path.exists(os.path.join(d, n))]
        if missing:
            print(f"ATLANDI  {m}: {len(missing)}/{len(names)} görüntü yok -> {d}")
            continue
        sources[m] = lambda n, d=d: load_rgb8(os.path.join(d, n))

    rows, matrices, per_class = [], {}, []
    for m, get in sources.items():
        cm, quality = np.zeros((3, 3), dtype=np.int64), []
        for n in names:
            gt, out = load_rgb8(os.path.join(gt_dir, n)), get(n)
            if gt.shape != out.shape:
                raise ValueError(f"{m} / {n}: boyut farklı, çıktı {out.shape}, GT {gt.shape}")
            cm += confusion(to_class(luma(gt), th), to_class(luma(out), th))
            g, o = gt / 255.0, out / 255.0
            quality.append((peak_signal_noise_ratio(g, o, data_range=1.0),
                            structural_similarity(g, o, data_range=1.0, channel_axis=2),
                            deltaE_ciede2000(rgb2lab(g), rgb2lab(o)).mean()))
        acc, p, r, f1 = scores(cm)
        q = np.mean(quality, axis=0)
        matrices[m] = cm
        rows.append({"Yöntem": m, "Accuracy": acc, "Precision": p.mean(), "Recall": r.mean(),
                     "F1": f1.mean(), "PSNR": q[0], "SSIM": q[1], "ΔE": q[2]})
        for i, c in enumerate(CLASSES):
            per_class.append({"Yöntem": m, "Sınıf": c, "Precision": p[i], "Recall": r[i], "F1": f1[i],
                              "GT piksel": int(cm[i].sum()),
                              **{f"tahmin_{k}": int(v) for k, v in zip(CLASSES, cm[i])}})
        print(f"{m:38s} Acc {acc:.4f}  P {p.mean():.4f}  R {r.mean():.4f}  F1 {f1.mean():.4f}"
              f"  | PSNR {q[0]:.2f}  SSIM {q[1]:.4f}  dE {q[2]:.2f}")

    for fname, data in (("siniflandirma_metrikleri.csv", rows), ("sinif_bazinda_ve_matrisler.csv", per_class)):
        with open(os.path.join(out_dir, fname), "w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, fieldnames=list(data[0]))
            w.writeheader()
            w.writerows(data)
    return rows, matrices, th


def plot_matrices(matrices, path, cols=4):
    """One heat map per method; every row (true class) sums to 100 %."""
    import matplotlib.pyplot as plt
    n_rows = -(-len(matrices) // cols)
    fig, axes = plt.subplots(n_rows, cols, figsize=(4.1 * cols, 4.0 * n_rows), squeeze=False)
    for ax in axes.flat[len(matrices):]:
        ax.axis("off")
    for ax, (m, cm) in zip(axes.flat, matrices.items()):
        pct = 100 * cm / np.maximum(cm.sum(1, keepdims=True), 1)
        ax.imshow(pct, cmap="Blues", vmin=0, vmax=100)
        for i in range(3):
            for j in range(3):
                ax.text(j, i, f"%{pct[i, j]:.1f}", ha="center", va="center",
                        color="white" if pct[i, j] > 55 else "black", fontsize=11)
        ax.set_xticks(range(3), CLASSES)
        ax.set_yticks(range(3), CLASSES)
        ax.set_xlabel("Model çıktısı")
        ax.set_ylabel("Ground truth")
        acc, _, _, f1 = scores(cm)
        ax.set_title(f"{m}\nAcc {acc:.3f}  F1 {f1.mean():.3f}", fontsize=10)
    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.show()
