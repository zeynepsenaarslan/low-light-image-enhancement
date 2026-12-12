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


class LOLDataset(Dataset):
    """Paired dataset. Images are cached in RAM (LOL is small)."""

    def __init__(self, pairs, crop_size=None, augment=False):
        self.pairs = pairs
        self.crop_size = crop_size
        self.augment = augment
        self.cache = [(load_rgb(l), load_rgb(h)) for l, h in pairs]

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


def train_val_split(pairs, val_count, seed=42):
    rng = random.Random(seed)
    idx = list(range(len(pairs)))
    rng.shuffle(idx)
    val = [pairs[i] for i in sorted(idx[:val_count])]
    train = [pairs[i] for i in sorted(idx[val_count:])]
    return train, val
