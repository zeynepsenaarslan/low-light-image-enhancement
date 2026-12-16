"""LOL dataset loader.

Expected layout (LOL-v1):
    <root>/our485/low/*.png   <root>/our485/high/*.png   (train, 485 pairs)
    <root>/eval15/low/*.png   <root>/eval15/high/*.png   (test, 15 pairs)
Low and high images are paired by identical filename.
"""
import os
import random

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

IMG_EXT = (".png", ".jpg", ".jpeg", ".bmp")


def list_pairs(split_dir):
    low_dir = os.path.join(split_dir, "low")
    high_dir = os.path.join(split_dir, "high")
    names = sorted(f for f in os.listdir(low_dir) if f.lower().endswith(IMG_EXT))
    pairs = []
    for n in names:
        hp = os.path.join(high_dir, n)
        if not os.path.exists(hp):
            raise FileNotFoundError(f"No matching high image for {n}")
        pairs.append((os.path.join(low_dir, n), hp))
    return pairs


def load_rgb(path):
    return np.asarray(Image.open(path).convert("RGB"), dtype=np.float32) / 255.0


def to_tensor(img):
    return torch.from_numpy(np.ascontiguousarray(img.transpose(2, 0, 1)))


def mean_brightness(img):
    """Mean intensity over all pixels and RGB channels (image in [0, 1])."""
    return float(np.mean(img))


def train_gt_mean(train_pairs):
    """Mean brightness of the TRAINING ground-truth (high) images.

    Computed once from the training split only and then fixed: the validation/test
    GT images are never used, so no information leaks from them.
    """
    return float(np.mean([mean_brightness(load_rgb(h)) for _, h in train_pairs]))


def adaptive_gamma(img, target, g_min=0.15, g_max=1.0, eps=1e-4):
    """Per-image gamma so that the image mean moves towards `target`.

    gamma = log(target) / log(mean(img)), clipped to [g_min, g_max].
    Uses ONLY the low-light image itself (+ a fixed target), never its own GT.
    Must be applied to the FULL image (before cropping) so it reflects global brightness.
    """
    m = min(max(mean_brightness(img), eps), 1 - eps)
    gamma = float(np.clip(np.log(target) / np.log(m), g_min, g_max))
    return np.power(np.clip(img, eps, 1.0), gamma).astype(np.float32), gamma


class LOLDataset(Dataset):
    """Paired dataset. Images are cached in RAM (LOL is small).

    gamma_target: if given, every low image is gamma-corrected once, at full resolution,
    with adaptive_gamma(low, target) before any cropping/augmentation.
    Either one number (same target for all images) or a dict {image name: target}
    (per-image learned target, see gamma_rf.py).
    """

    def __init__(self, pairs, crop_size=None, augment=False, gamma_target=None):
        self.pairs = pairs
        self.crop_size = crop_size
        self.augment = augment
        self.cache = [(load_rgb(l), load_rgb(h)) for l, h in pairs]
        self.gammas = None
        self.targets = None
        if gamma_target is not None:
            self.gammas, self.targets = [], []
            for i, (low, high) in enumerate(self.cache):
                if isinstance(gamma_target, dict):
                    t = gamma_target[os.path.basename(pairs[i][0])]
                else:
                    t = gamma_target
                low, g = adaptive_gamma(low, t)
                self.cache[i] = (low, high)
                self.gammas.append(g)
                self.targets.append(float(t))

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        low, high = self.cache[idx]
        if self.crop_size:
            h, w, _ = low.shape
            cs = self.crop_size
            y = random.randint(0, h - cs)
            x = random.randint(0, w - cs)
            low = low[y:y + cs, x:x + cs]
            high = high[y:y + cs, x:x + cs]
        if self.augment:
            if random.random() < 0.5:
                low, high = low[:, ::-1], high[:, ::-1]
            if random.random() < 0.5:
                low, high = low[::-1], high[::-1]
            k = random.randint(0, 3)
            low, high = np.rot90(low, k), np.rot90(high, k)
        name = os.path.basename(self.pairs[idx][0])
        return to_tensor(low), to_tensor(high), name


def split_from_csv(pairs, csv_path):
    """Explicit split from a CSV with columns image,split (split = train | validation).

    `splits/ml_validation_split.csv` reproduces train_val_split(pairs, 35, seed=42) exactly,
    but lists every image so the split is transparent and does not depend on the code.
    """
    import csv
    with open(csv_path, newline="") as f:
        lab = {r["image"]: r["split"] for r in csv.DictReader(f)}
    names = [os.path.basename(l) for l, _ in pairs]
    missing = [n for n in names if n not in lab]
    if missing:
        raise ValueError(f"{len(missing)} images not in {csv_path}, e.g. {missing[:3]}")
    train = [p for p, n in zip(pairs, names) if lab[n] == "train"]
    val = [p for p, n in zip(pairs, names) if lab[n] == "validation"]
    return train, val


def train_val_split(pairs, val_count, seed=42):
    rng = random.Random(seed)
    idx = list(range(len(pairs)))
    rng.shuffle(idx)
    val = [pairs[i] for i in sorted(idx[:val_count])]
    train = [pairs[i] for i in sorted(idx[val_count:])]
    return train, val
