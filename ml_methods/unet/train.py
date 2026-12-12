"""Train a plain U-Net on LOL with L1 loss.

Example:
    python train.py --data_root data/LOL --epochs 3000 --out runs/unet_l1
    python train.py --data_root data/LOL --epochs 3000 --gamma --out runs/unet_gamma
"""
import argparse
import csv
import json
import os
import random
import time

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from data import LOLDataset, list_pairs, split_from_csv, train_gt_mean, train_val_split
from metrics import psnr, ssim, tensor_to_np
from model import UNet, count_params


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def validate(model, loader, device):
    model.eval()
    ps, ss = [], []
    for low, high, _ in loader:
        pred = model(low.to(device))
        for p, g in zip(pred, high):
            p, g = tensor_to_np(p), tensor_to_np(g)
            ps.append(psnr(p, g))
            ss.append(ssim(p, g))
    model.train()
    return float(np.mean(ps)), float(np.mean(ss))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_root", required=True, help="folder containing our485/ and eval15/")
    ap.add_argument("--out", default="runs/unet_l1")
    ap.add_argument("--epochs", type=int, default=3000)
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--crop", type=int, default=128)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--base", type=int, default=32, help="U-Net base channels")
    ap.add_argument("--val_count", type=int, default=35, help="images held out from our485")
    ap.add_argument("--val_every", type=int, default=50)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--no_augment", action="store_true")
    ap.add_argument("--split_csv", default=None,
                    help="explicit train/validation split CSV (image,split); overrides val_count/seed split")
    ap.add_argument("--gamma", action="store_true",
                    help="adaptive gamma on the low input; target = mean brightness of TRAIN GT")
    args = ap.parse_args()

    set_seed(args.seed)
    os.makedirs(args.out, exist_ok=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device: {device}")

    pairs = list_pairs(os.path.join(args.data_root, "our485"))
    if args.split_csv:
        train_pairs, val_pairs = split_from_csv(pairs, args.split_csv)
    else:
        train_pairs, val_pairs = train_val_split(pairs, args.val_count, args.seed)
    print(f"train: {len(train_pairs)}  val: {len(val_pairs)}")

    # Gamma target comes from the training GT only (fixed number); val/test GT are never used.
    args.gamma_target = train_gt_mean(train_pairs) if args.gamma else None
    if args.gamma:
        print(f"adaptive gamma ON, target brightness (train GT mean) = {args.gamma_target:.4f}")
    with open(os.path.join(args.out, "config.json"), "w") as f:
        json.dump(vars(args), f, indent=2)

    train_ds = LOLDataset(train_pairs, crop_size=args.crop, augment=not args.no_augment,
                          gamma_target=args.gamma_target)
    val_ds = LOLDataset(val_pairs, gamma_target=args.gamma_target)  # full resolution
    if args.gamma:
        print(f"train gamma range: {min(train_ds.gammas):.3f} - {max(train_ds.gammas):.3f}")
    train_dl = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                          num_workers=args.workers, drop_last=True,
                          pin_memory=device == "cuda", persistent_workers=args.workers > 0)
    val_dl = DataLoader(val_ds, batch_size=1, shuffle=False)

    model = UNet(base=args.base).to(device)
    print(f"params: {count_params(model) / 1e6:.2f}M")
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=1e-6)
    criterion = nn.L1Loss()

    log_path = os.path.join(args.out, "log.csv")
    with open(log_path, "w", newline="") as f:
        csv.writer(f).writerow(["epoch", "train_loss", "val_psnr", "val_ssim", "lr", "sec"])

    best_psnr = -1.0
    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        losses = []
        for low, high, _ in train_dl:
            low, high = low.to(device), high.to(device)
            loss = criterion(model(low), high)
            opt.zero_grad()
            loss.backward()
            opt.step()
            losses.append(loss.item())
        sched.step()
        train_loss = float(np.mean(losses))

        vp = vs = float("nan")
        if epoch % args.val_every == 0 or epoch == args.epochs:
            vp, vs = validate(model, val_dl, device)
            if vp > best_psnr:
                best_psnr = vp
                torch.save(model.state_dict(), os.path.join(args.out, "best.pt"))
        torch.save(model.state_dict(), os.path.join(args.out, "last.pt"))

        sec = time.time() - t0
        lr = opt.param_groups[0]["lr"]
        with open(log_path, "a", newline="") as f:
            csv.writer(f).writerow([epoch, train_loss, vp, vs, lr, round(sec, 1)])
        print(f"ep {epoch:4d} | loss {train_loss:.4f} | val PSNR {vp:.2f} SSIM {vs:.4f} | {sec:.1f}s")

    print(f"best val PSNR: {best_psnr:.2f}")


if __name__ == "__main__":
    main()
