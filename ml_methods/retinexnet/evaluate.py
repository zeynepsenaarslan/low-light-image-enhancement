"""Evaluate a trained RetinexNet on the LOL test set (eval15) at full resolution.

Output = clamp(R_low * I_delta, 0, 1). The paper's optional BM3D denoising on R is omitted.
Metrics: PSNR, SSIM and Delta E (CIEDE2000, lower is better).

Example:
    python evaluate.py --data_root data/LOL --ckpt runs/enhance/best.pt --out results/retinexnet --save_decomposition
"""
import argparse
import csv
import os

import numpy as np
import torch
from PIL import Image

from data import LOLDataset, list_pairs
from metrics import delta_e, psnr, ssim, tensor_to_np
from model import DecomNet, EnhanceNet


def save_img(arr, path):
    Image.fromarray((arr * 255).round().astype(np.uint8)).save(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_root", required=True)
    ap.add_argument("--ckpt", required=True, help="enhance/finetune checkpoint with 'decom' and 'enhance'")
    ap.add_argument("--out", default="results/retinexnet")
    ap.add_argument("--split", default="eval15")
    ap.add_argument("--save_decomposition", action="store_true")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    ck = torch.load(args.ckpt, map_location=device)
    decom, enhance = DecomNet().to(device), EnhanceNet().to(device)
    decom.load_state_dict(ck["decom"])
    enhance.load_state_dict(ck["enhance"])
    decom.eval()
    enhance.eval()

    ds = LOLDataset(list_pairs(os.path.join(args.data_root, args.split)))
    img_dir = os.path.join(args.out, "images")
    os.makedirs(img_dir, exist_ok=True)
    dec_dir = os.path.join(args.out, "decomposition")
    if args.save_decomposition:
        os.makedirs(dec_dir, exist_ok=True)

    rows = []
    with torch.no_grad():
        for low, high, name in ds:
            Rl, Il = decom(low.unsqueeze(0).to(device))
            Id = enhance(Rl, Il)
            pred = tensor_to_np((Rl * Id)[0])
            gt = tensor_to_np(high)
            p, s, de = psnr(pred, gt), ssim(pred, gt), delta_e(pred, gt)
            rows.append((name, p, s, de))
            save_img(pred, os.path.join(img_dir, name))
            if args.save_decomposition:
                stem = os.path.splitext(name)[0]
                save_img(tensor_to_np(Rl[0]), os.path.join(dec_dir, f"{stem}_R.png"))
                save_img(tensor_to_np(Il[0])[..., 0], os.path.join(dec_dir, f"{stem}_I.png"))
                save_img(tensor_to_np(Id[0])[..., 0], os.path.join(dec_dir, f"{stem}_Idelta.png"))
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
