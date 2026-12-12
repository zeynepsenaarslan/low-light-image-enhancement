"""Evaluate a trained U-Net on the LOL test set (eval15) at full resolution.

Metrics: PSNR, SSIM and Delta E (CIEDE2000, lower is better).
Writes per-image metrics (CSV) and enhanced images, which are reused later for error analysis.

If the checkpoint was trained with --gamma, the same adaptive gamma (same fixed target,
read from config.json next to the checkpoint) is applied to the test inputs automatically.

--gamma_only: classical baseline without any network: output = adaptive gamma of the input,
with the target computed from the TRAIN GT (same split as training). Test GT is only used
for the metrics.

Examples:
    python evaluate.py --data_root data/LOL --ckpt runs/unet_l1/best.pt --out results/unet_l1
    python evaluate.py --data_root data/LOL --gamma_only --out results/gamma_only
"""
import argparse
import csv
import json
import os

import numpy as np
import torch
from PIL import Image

from data import LOLDataset, list_pairs, split_from_csv, train_gt_mean, train_val_split
from metrics import delta_e, psnr, ssim, tensor_to_np
from model import UNet


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_root", required=True)
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--out", default="results/unet")
    ap.add_argument("--split", default="eval15")
    ap.add_argument("--base", type=int, default=32)
    ap.add_argument("--gamma_only", action="store_true", help="gamma baseline, no network")
    ap.add_argument("--val_count", type=int, default=35, help="(gamma_only) same split as training")
    ap.add_argument("--seed", type=int, default=42, help="(gamma_only) same split as training")
    ap.add_argument("--split_csv", default=None, help="(gamma_only) explicit split CSV")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = None
    gamma_target = None
    if args.gamma_only:
        pairs = list_pairs(os.path.join(args.data_root, "our485"))
        if args.split_csv:
            train_pairs, _ = split_from_csv(pairs, args.split_csv)
        else:
            train_pairs, _ = train_val_split(pairs, args.val_count, args.seed)
        gamma_target = train_gt_mean(train_pairs)
    else:
        if not args.ckpt:
            raise SystemExit("--ckpt is required (or use --gamma_only)")
        cfg_path = os.path.join(os.path.dirname(args.ckpt), "config.json")
        if os.path.exists(cfg_path):
            with open(cfg_path) as f:
                gamma_target = json.load(f).get("gamma_target")
        model = UNet(base=args.base).to(device)
        model.load_state_dict(torch.load(args.ckpt, map_location=device))
        model.eval()
    if gamma_target is not None:
        print(f"adaptive gamma ON, target brightness (train GT mean) = {gamma_target:.4f}")

    ds = LOLDataset(list_pairs(os.path.join(args.data_root, args.split)), gamma_target=gamma_target)
    img_dir = os.path.join(args.out, "images")
    os.makedirs(img_dir, exist_ok=True)

    rows = []
    with torch.no_grad():
        for i, (low, high, name) in enumerate(ds):
            if model is None:
                pred = tensor_to_np(low)  # gamma-corrected input itself
            else:
                pred = tensor_to_np(model(low.unsqueeze(0).to(device))[0])
            gt = tensor_to_np(high)
            p, s, de = psnr(pred, gt), ssim(pred, gt), delta_e(pred, gt)
            rows.append((name, p, s, de))
            Image.fromarray((pred * 255).round().astype(np.uint8)).save(os.path.join(img_dir, name))
            g = f"  gamma {ds.gammas[i]:.3f}" if ds.gammas else ""
            print(f"{name:>12s}  PSNR {p:6.2f}  SSIM {s:.4f}  dE {de:6.2f}{g}")

    mp, ms, mde = (np.mean([r[k] for r in rows]) for k in (1, 2, 3))
    with open(os.path.join(args.out, "metrics.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["image", "psnr", "ssim", "delta_e"])
        w.writerows(rows)
        w.writerow(["MEAN", mp, ms, mde])
    print(f"\nMEAN  PSNR {mp:.2f}  SSIM {ms:.4f}  dE {mde:.2f}")


if __name__ == "__main__":
    main()
