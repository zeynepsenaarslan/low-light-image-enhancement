"""Evaluate a trained SCI on the LOL test set (eval15) at full resolution.

Only the illumination network runs at test time: output = clamp(low / illumination, 0, 1).
Metrics: PSNR, SSIM and Delta E (CIEDE2000, lower is better).

Example:
    python evaluate.py --data_root data/LOL --ckpt runs/sci/best.pt --out results/sci --save_illum
"""
import argparse
import csv
import os

import numpy as np
import torch
from PIL import Image

from data import LOLDataset, list_pairs
from metrics import delta_e, psnr, ssim, tensor_to_np
from model import SCI


def save_img(arr, path):
    Image.fromarray((arr * 255).round().astype(np.uint8)).save(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_root", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", default="results/sci")
    ap.add_argument("--split", default="eval15")
    ap.add_argument("--save_illum", action="store_true")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    ck = torch.load(args.ckpt, map_location=device)
    model = SCI(stage=ck.get("stage", 3)).to(device)
    model.load_state_dict(ck["model"])
    model.eval()

    ds = LOLDataset(list_pairs(os.path.join(args.data_root, args.split)))
    img_dir = os.path.join(args.out, "images")
    os.makedirs(img_dir, exist_ok=True)
    illum_dir = os.path.join(args.out, "illumination")
    if args.save_illum:
        os.makedirs(illum_dir, exist_ok=True)

    rows = []
    for low, high, name in ds:
        enh, illu = model.infer(low.unsqueeze(0).to(device))
        pred, gt = tensor_to_np(enh[0]), tensor_to_np(high)
        p, s, de = psnr(pred, gt), ssim(pred, gt), delta_e(pred, gt)
        rows.append((name, p, s, de))
        save_img(pred, os.path.join(img_dir, name))
        if args.save_illum:
            save_img(tensor_to_np(illu[0]), os.path.join(illum_dir, name))
        print(f"{name:>12s}  PSNR {p:6.2f}  SSIM {s:.4f}  dE {de:6.2f}")

    mp, ms, mde = (np.mean([r[k] for r in rows]) for k in (1, 2, 3))
    with open(os.path.join(args.out, "metrics.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["image", "psnr", "ssim", "delta_e"])
        w.writerows(rows)
        w.writerow(["MEAN", mp, ms, mde])
    print(f"\nMEAN  PSNR {mp:.2f}  SSIM {ms:.4f}  dE {mde:.2f}")


if __name__ == "__main__":
    main()
