"""Train RetinexNet on LOL (two-stage, like the official code).

Stages:
    decom    : train DecomNet only (low and high images share the same DecomNet)
    enhance  : freeze DecomNet (from --decom_ckpt), train EnhanceNet
    finetune : train both end-to-end (enhance + decom loss), lower lr

Example:
    python train.py --data_root data/LOL --stage decom   --out runs/decom
    python train.py --data_root data/LOL --stage enhance --decom_ckpt runs/decom/best.pt --out runs/enhance
"""
import argparse
import csv
import json
import os
import random
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

from data import LOLDataset, list_pairs, train_val_split
from losses import decom_loss, enhance_loss
from metrics import psnr, ssim, tensor_to_np
from model import DecomNet, EnhanceNet, count_params


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def validate_decom(decom, loader, device):
    decom.eval()
    ls = []
    for low, high, _ in loader:
        low, high = low.to(device), high.to(device)
        Rl, Il = decom(low)
        Rh, Ih = decom(high)
        ls.append(decom_loss(Rl, Il, Rh, Ih, low, high).item())
    decom.train()
    return float(np.mean(ls)), float("nan")


@torch.no_grad()
def validate_enhance(decom, enhance, loader, device):
    decom.eval()
    enhance.eval()
    ps, ss = [], []
    for low, high, _ in loader:
        Rl, Il = decom(low.to(device))
        out = (Rl * enhance(Rl, Il)).clamp(0, 1)
        for p, g in zip(out, high):
            p, g = tensor_to_np(p), tensor_to_np(g)
            ps.append(psnr(p, g))
            ss.append(ssim(p, g))
    return float(np.mean(ps)), float(np.mean(ss))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_root", required=True, help="folder containing our485/ and eval15/")
    ap.add_argument("--out", default="runs/retinexnet")
    ap.add_argument("--stage", choices=["decom", "enhance", "finetune"], required=True)
    ap.add_argument("--decom_ckpt", default=None, help="checkpoint with 'decom' (enhance/finetune)")
    ap.add_argument("--enhance_ckpt", default=None, help="checkpoint with 'enhance' (optional, finetune)")
    ap.add_argument("--epochs", type=int, default=300)
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--crop", type=int, default=96)
    ap.add_argument("--lr", type=float, default=None, help="default 1e-3 (1e-4 for finetune)")
    ap.add_argument("--val_count", type=int, default=35)
    ap.add_argument("--val_every", type=int, default=25)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--no_augment", action="store_true")
    args = ap.parse_args()
    if args.lr is None:
        args.lr = 1e-4 if args.stage == "finetune" else 1e-3

    set_seed(args.seed)
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "config.json"), "w") as f:
        json.dump(vars(args), f, indent=2)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device: {device}")

    pairs = list_pairs(os.path.join(args.data_root, "our485"))
    train_pairs, val_pairs = train_val_split(pairs, args.val_count, args.seed)
    print(f"train: {len(train_pairs)}  val: {len(val_pairs)}")

    train_ds = LOLDataset(train_pairs, crop_size=args.crop, augment=not args.no_augment)
    val_ds = LOLDataset(val_pairs)  # full resolution
    train_dl = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                          num_workers=args.workers, drop_last=True,
                          pin_memory=device == "cuda", persistent_workers=args.workers > 0)
    val_dl = DataLoader(val_ds, batch_size=1, shuffle=False)

    decom = DecomNet().to(device)
    enhance = EnhanceNet().to(device)
    if args.stage in ("enhance", "finetune"):
        if not args.decom_ckpt:
            raise SystemExit("--decom_ckpt is required for stage enhance/finetune")
        ck = torch.load(args.decom_ckpt, map_location=device)
        decom.load_state_dict(ck["decom"])
        if args.enhance_ckpt:
            enhance.load_state_dict(torch.load(args.enhance_ckpt, map_location=device)["enhance"])

    if args.stage == "decom":
        params = list(decom.parameters())
        print(f"DecomNet params: {count_params(decom) / 1e6:.3f}M")
    elif args.stage == "enhance":
        for p in decom.parameters():
            p.requires_grad_(False)
        params = list(enhance.parameters())
        print(f"EnhanceNet params: {count_params(enhance) / 1e6:.3f}M (DecomNet frozen)")
    else:
        params = list(decom.parameters()) + list(enhance.parameters())
        print(f"params: {(count_params(decom) + count_params(enhance)) / 1e6:.3f}M")

    opt = torch.optim.Adam(params, lr=args.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=1e-5)

    val_name = "val_decom_loss" if args.stage == "decom" else "val_psnr"
    log_path = os.path.join(args.out, "log.csv")
    with open(log_path, "w", newline="") as f:
        csv.writer(f).writerow(["epoch", "train_loss", val_name, "val_ssim", "lr", "sec"])

    def save(name):
        sd = {"decom": decom.state_dict()}
        if args.stage != "decom":
            sd["enhance"] = enhance.state_dict()
        torch.save(sd, os.path.join(args.out, name))

    best = float("inf") if args.stage == "decom" else -1.0
    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        if args.stage == "enhance":
            decom.eval()
            enhance.train()
        else:
            decom.train()
            enhance.train()
        losses = []
        for low, high, _ in train_dl:
            low, high = low.to(device), high.to(device)
            if args.stage == "decom":
                Rl, Il = decom(low)
                Rh, Ih = decom(high)
                loss = decom_loss(Rl, Il, Rh, Ih, low, high)
            elif args.stage == "enhance":
                with torch.no_grad():
                    Rl, Il = decom(low)
                loss = enhance_loss(Rl, enhance(Rl, Il), high)
            else:
                Rl, Il = decom(low)
                Rh, Ih = decom(high)
                loss = enhance_loss(Rl, enhance(Rl, Il), high) + decom_loss(Rl, Il, Rh, Ih, low, high)
            opt.zero_grad()
            loss.backward()
            opt.step()
            losses.append(loss.item())
        sched.step()
        train_loss = float(np.mean(losses))

        v = vs = float("nan")
        if epoch % args.val_every == 0 or epoch == args.epochs:
            if args.stage == "decom":
                v, vs = validate_decom(decom, val_dl, device)
                better = v < best
            else:
                v, vs = validate_enhance(decom, enhance, val_dl, device)
                better = v > best
                enhance.train()
            if better:
                best = v
                save("best.pt")
        save("last.pt")

        sec = time.time() - t0
        lr = opt.param_groups[0]["lr"]
        with open(log_path, "a", newline="") as f:
            csv.writer(f).writerow([epoch, train_loss, v, vs, lr, round(sec, 1)])
        if args.stage == "decom":
            print(f"ep {epoch:4d} | loss {train_loss:.4f} | val decom loss {v:.4f} | {sec:.1f}s")
        else:
            print(f"ep {epoch:4d} | loss {train_loss:.4f} | val PSNR {v:.2f} SSIM {vs:.4f} | {sec:.1f}s")

    print(f"best val {'decom loss' if args.stage == 'decom' else 'PSNR'}: {best:.4f}")


if __name__ == "__main__":
    main()
