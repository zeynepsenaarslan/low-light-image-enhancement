"""Evaluate a trained Zero-DCE on the LOL test set (eval15) at full resolution.

Output = clamp(enhanced, 0, 1). Metrics: PSNR, SSIM and Delta E (CIEDE2000, lower is better).

Example:
    python evaluate.py --data_root data/LOL --ckpt runs/zerodce/best.pt --out results/zerodce --save_curves
"""
import argparse
import csv
import os

import numpy as np
import torch
from PIL import Image

from data import LOLDataset, list_pairs
from metrics import delta_e, psnr, ssim, tensor_to_np
from model import DCENet


def save_img(arr, path):
    Image.fromarray((arr * 255).round().astype(np.uint8)).save(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_root", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", default="results/zerodce")
    ap.add_argument("--split", default="eval15")
    ap.add_argument("--save_curves", action="store_true")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = DCENet().to(device)
    model.load_state_dict(torch.load(args.ckpt, map_location=device)["model"])
    model.eval()

    ds = LOLDataset(list_pairs(os.path.join(args.data_root, args.split)))
    img_dir = os.path.join(args.out, "images")
    os.makedirs(img_dir, exist_ok=True)
    curve_dir = os.path.join(args.out, "curves")
    if args.save_curves:
        os.makedirs(curve_dir, exist_ok=True)

    rows = []
    with torch.no_grad():
        for low, high, name in ds:
            enh, r = model(low.unsqueeze(0).to(device))
            pred = tensor_to_np(enh[0].clamp(0, 1))
            gt = tensor_to_np(high)
            p, s, de = psnr(pred, gt), ssim(pred, gt), delta_e(pred, gt)
            rows.append((name, p, s, de))
            save_img(pred, os.path.join(img_dir, name))
            if args.save_curves:
                # mean over the 8 iterations of |A| per RGB channel, normalised to [0,1]
                a = r[0].abs().view(-1, 3, r.shape[2], r.shape[3]).mean(0)
                a = (a - a.min()) / (a.max() - a.min() + 1e-8)
                stem = os.path.splitext(name)[0]
                save_img(tensor_to_np(a), os.path.join(curve_dir, f"{stem}_A.png"))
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
